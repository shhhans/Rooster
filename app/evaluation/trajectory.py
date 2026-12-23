"""Causal trajectory replay behind the Layer 2 evaluator.

The evaluator consumes Layer 1's public surfaces verbatim:

- the UMP kernel ``(S, d)`` evolves through the public analytic
  ``advance_ump`` / ``initial_ump_state`` (plan-B' mode, ``MODE_BPRIME``),
- the circadian phase track ``delta_phi(t)`` is read from the public
  ``app.sleep_model.api.compute`` trajectory rows (Forger99 oscillator
  measured against the profile's entrained baseline orbit),
- alertness is the public ``alertness_impairment`` (Eq 1) evaluated with the
  replayed kernel state and the same-row phase offset -- the exact
  combination convention of Layer 1's own per-row annotation.

Replay convention (documented in ADR-0002): the default view assumes planned
sleep occurs in full; the sensitivity view replays realized intervals. The
history mask fills unobserved spans with the profile's
habitual schedule -- the UMP analogue of Layer 1's habit prior -- anchored
on the habit-cycle fixed point one ``tau_la`` (7 d) before the reference
time, with observed sleep overlaid and explicit observed-wake reports
subtracting habit sleep where they contradict it.
"""
import math
from bisect import bisect_right
from datetime import datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

from app.contracts.time import dt, interval, merge
from app.sleep_model.literature import (D_MEAN_HABITUAL_BPRIME, D_SLEEP_ASYMPTOTE_BPRIME, MODE_BPRIME,
                                        SLEEP_DEBT_FLOOR, UMP_PARAMETERS,
                                        advance_ump, alertness_impairment,
                                        initial_ump_state, local_clock_hours,
                                        sleep_inertia_rt_eff)

#: Habit-cycle warm-up length (cycles): the per-cycle contraction of the
#: debt state is e^(-24/tau_la) ~= 0.867, so 400 cycles drive any initial
#: deviation below ~1e-24 -- exact to float precision.
_HABIT_WARMUP_CYCLES = 400

_TAU_LA = UMP_PARAMETERS['tau_la']


@lru_cache(maxsize=16)
def habit_fixed_point(wake_hours: float, sleep_hours: float) -> tuple:
    """UMP kernel state ``(S ms, d)`` at wake onset of the habitual cycle.

    Converged by iterating the public analytic ``advance_ump`` on the
    habitual wake/sleep day lengths (plan-B' mode). The circadian term does
    not feed back into ``(S, d)``, so the fixed point depends only on the
    cycle's wake/sleep totals.
    """
    if not (0 < sleep_hours < 24):
        raise ValueError('habit sleep hours must be in (0, 24)')
    state = initial_ump_state()
    for _ in range(_HABIT_WARMUP_CYCLES):
        state = advance_ump(state, 24.0 - sleep_hours, asleep=False, mode=MODE_BPRIME)
        state = advance_ump(state, sleep_hours, asleep=True, mode=MODE_BPRIME)
    return state


def _local_instant(day, hour, zone):
    """UTC instant of a local wall-clock hour on ``day`` (fold=0 convention)."""
    hour_int = int(hour)
    minute = int(round((hour - hour_int) * 60.0))
    if minute == 60:
        hour_int += 1
        minute = 0
    local = datetime(day.year, day.month, day.day, hour_int % 24, minute,
                     tzinfo=ZoneInfo(zone))
    if hour_int >= 24:
        local += timedelta(days=1)
    return local.astimezone(ZoneInfo('UTC'))


def habit_sleep_spans(profile, zone, span_start, span_end):
    """Habitual sleep spans (UTC) covering ``[span_start, span_end]``.

    Built from the normalized profile's ``_bed``/``_wake`` local hours (the
    Layer 1 normalization's own derived habit clocks). DST transitions are
    resolved with the fold=0 convention; a habit night touching a DST gap
    may shift by the offset difference, which the 7 d warm-up horizon makes
    immaterial for the debt state.
    """
    bed = float(profile['_bed'])
    wake = float(profile['_wake'])
    spans = []
    day = span_start.astimezone(ZoneInfo(zone)).date() - timedelta(days=1)
    last = span_end.astimezone(ZoneInfo(zone)).date() + timedelta(days=1)
    while day <= last:
        bed_local = _local_instant(day, bed, zone)
        wake_day = day + timedelta(days=1 if wake <= bed else 0)
        wake_local = _local_instant(wake_day, wake, zone)
        if wake_local > bed_local:
            # Clip to the requested span so callers never see sleep outside it.
            clipped = (max(bed_local, span_start), min(wake_local, span_end))
            if clipped[1] > clipped[0]:
                spans.append(clipped)
        day += timedelta(days=1)
    return spans


def subtract_spans(spans, cuts):
    """Remove the merged ``cuts`` intervals from the merged ``spans``."""
    remaining = []
    for start, end in merge(spans):
        cursor = start
        for cut_start, cut_end in merge(cuts):
            if cut_end <= cursor:
                continue
            if cut_start >= end:
                break
            if cut_start > cursor:
                remaining.append((cursor, min(cut_start, end)))
            cursor = max(cursor, cut_end)
            if cursor >= end:
                break
        if cursor < end:
            remaining.append((cursor, end))
    return merge(remaining)


def history_sleep_mask(events, observed_sleep, profile, zone, span_start, span_end):
    """Sleep mask over the history span: habit prior + observed overlay.

    Unobserved history follows the habitual schedule (Layer 1's documented
    "unobserved history filled with habit prior" assumption); observed
    sleep replaces it wherever reported, and explicit observed-wake reports
    (``wake_actual`` / the normalization's ``wake_inferred``) subtract habit
    sleep exactly like they correct the habit prior in Layer 1.
    """
    from .constants import OBSERVED_WAKE_KINDS
    habit = habit_sleep_spans(profile, zone, span_start, span_end)
    observed = [(max(a, span_start), min(b, span_end))
                for a, b in (interval(record) for record in observed_sleep)
                if a < span_end and b > span_start]
    observed_wake = [(max(a, span_start), min(b, span_end))
                     for record in events if record.get('kind') in OBSERVED_WAKE_KINDS
                     for a, b in [interval(record)]
                     if a < span_end and b > span_start]
    return subtract_spans(merge(habit + observed), observed_wake)


def replay(sleep_mask, anchor, end, anchor_state=None):
    """March the kernel over ``[anchor, end]`` and return segments with states.

    ``anchor_state`` defaults to the canonical well-rested habit-cycle fixed
    point (16 h wake / 8 h sleep at wake onset) -- the documented replay
    anchor for the profile's habitual schedule.
    """
    if end <= anchor:
        raise ValueError('trajectory span is empty')
    if anchor_state is None:
        anchor_state = habit_fixed_point(16.0, 8.0)
    spans = merge(spans for spans in sleep_mask if spans[0] < end and spans[1] > anchor)
    points = {anchor, end}
    for a, b in spans:
        if anchor < a < end:
            points.add(a)
        if anchor < b < end:
            points.add(b)
    times = sorted(points)

    def covered(instant):
        for a, b in spans:
            if a <= instant < b:
                return True
            if a >= instant:
                break
        return False

    segments = []
    state = tuple(anchor_state)
    for left, right in zip(times, times[1:]):
        asleep = covered(left)
        segments.append((left, right, asleep, state))
        state = advance_ump(state, (right - left).total_seconds() / 3600.0,
                            asleep=asleep, mode=MODE_BPRIME)
    return segments


class Trajectory:
    """Queryable causal trajectory: kernel states, exact debt integrals, RT."""

    def __init__(self, segments):
        self.segments = segments
        self._starts = [segment[0] for segment in segments]

    def state_at(self, instant):
        """Exact kernel state ``(S ms, d)`` at ``instant`` (public advance)."""
        index = bisect_right(self._starts, instant) - 1
        if index < 0:
            raise ValueError('instant precedes the trajectory anchor')
        start, _, asleep, state = self.segments[index]
        return advance_ump(state, (instant - start).total_seconds() / 3600.0,
                           asleep=asleep, mode=MODE_BPRIME)

    def _segment_debt_integral(self, segment, a, b):
        """Exact integral of ``d`` over ``[a, b]`` within one segment.

        Wake: Eq (S5) wake line ``d = 1 - (1 - d_s) e^(-(t-s)/tau_la)``.
        Sleep: Eq (S5) sleep branch toward the plan-B' asymptote, with the
        documented protective floor split replicated exactly from the
        public kernel constants (the floor engages when the branch crosses
        ``SLEEP_DEBT_FLOOR``, after which ``d`` stays at the floor).
        """
        start, end, asleep, state = segment
        a = max(a, start)
        b = min(b, end)
        if b <= a:
            return 0.0
        d_start = state[1]
        if not asleep:
            hours = (b - a).total_seconds() / 3600.0
            return hours - (1.0 - d_start) * _TAU_LA * (
                math.exp(-(a - start).total_seconds() / 3600.0 / _TAU_LA)
                - math.exp(-(b - start).total_seconds() / 3600.0 / _TAU_LA))
        if d_start <= SLEEP_DEBT_FLOOR:
            return SLEEP_DEBT_FLOOR * (b - a).total_seconds() / 3600.0
        crossing = -_TAU_LA * math.log((SLEEP_DEBT_FLOOR - D_SLEEP_ASYMPTOTE_BPRIME)
                                       / (d_start - D_SLEEP_ASYMPTOTE_BPRIME))
        split = start + timedelta(hours=crossing)
        decay = lambda instant: math.exp(  # noqa: E731  (local, clarity)
            -(instant - start).total_seconds() / 3600.0 / _TAU_LA)
        if b <= split:
            return (D_SLEEP_ASYMPTOTE_BPRIME * (b - a).total_seconds() / 3600.0
                    + (d_start - D_SLEEP_ASYMPTOTE_BPRIME) * _TAU_LA * (decay(a) - decay(b)))
        if a >= split:
            return SLEEP_DEBT_FLOOR * (b - a).total_seconds() / 3600.0
        first = (D_SLEEP_ASYMPTOTE_BPRIME * (split - a).total_seconds() / 3600.0
                 + (d_start - D_SLEEP_ASYMPTOTE_BPRIME) * _TAU_LA * (decay(a) - decay(split)))
        return first + SLEEP_DEBT_FLOOR * (b - split).total_seconds() / 3600.0

    def debt_integral(self, a, b):
        """Exact ``integral of d(t) dt`` over ``[a, b]`` (per-segment analytic)."""
        if b <= a:
            return 0.0
        index = bisect_right(self._starts, a) - 1
        if index < 0:
            raise ValueError('window precedes the trajectory anchor')
        total = 0.0
        for segment in self.segments[index:]:
            start = segment[0]
            end = segment[1]
            if start >= b:
                break
            if end > a:
                total += self._segment_debt_integral(segment, a, b)
        return total

    def d_bar(self, instant, window_hours=24.0):
        """Causal slow-debt deviation from the calibrated habitual cycle mean."""
        start = instant - timedelta(hours=window_hours)
        deviation = self.debt_integral(start, instant) / window_hours - D_MEAN_HABITUAL_BPRIME
        return 0.0 if abs(deviation) < 1e-15 else deviation


class PhaseTrack:
    """Piecewise-constant internal-phase offset track from Layer 1 rows.

    The public ``api.compute`` trajectory reports the entrained-baseline
    ``delta_phi`` per row on its minute grid; this track reads the last row
    at or before each query instant (phase-unavailable rows contribute 0.0
    exactly like Layer 1's own annotation convention).
    """

    def __init__(self, trace):
        self.times = [dt(row['time_utc']) for row in trace]
        self.offsets = [row['ump_phase_offset_hours']
                        if row.get('ump_phase_offset_hours') is not None else 0.0
                        for row in trace]
        if not self.times:
            raise ValueError('trajectory rows are required for the phase track')

    def at(self, instant):
        index = bisect_right(self.times, instant) - 1
        if index < 0:
            index = 0
        return self.offsets[index]

    def day_means(self, start, day_count, day_hours=24.0):
        """Duration-weighted mean offset of each internal day from ``start``."""
        means = []
        cursor = start
        rows = list(zip(self.times, self.offsets))
        for _ in range(day_count):
            day_end = cursor + timedelta(hours=day_hours)
            weighted = 0.0
            for index, (row_time, offset) in enumerate(rows):
                if row_time >= day_end:
                    break
                next_time = rows[index + 1][0] if index + 1 < len(rows) else day_end
                overlap_start = max(row_time, cursor)
                overlap_end = min(next_time, day_end)
                if overlap_end > overlap_start:
                    weighted += offset * (overlap_end - overlap_start).total_seconds() / 3600.0
            means.append(weighted / day_hours)
            cursor = day_end
        return means


class SleepInertiaTrack:
    """Piecewise-constant sleep-inertia state ``h(t)`` from Layer 1 rows.

    Reads Layer 1's opt-in ``ump_sleep_inertia_h`` field (present only when
    ``enable_sleep_inertia=True``) on the trace's minute grid, mirroring
    :class:`PhaseTrack`. The vertical penalty is applied by the consumer
    through Layer 1's ``sleep_inertia_rt_eff`` (``P + xi_h * h``); the slow
    debt state and hence ReserveScore never read this track.
    """

    def __init__(self, trace):
        self.times = [dt(row['time_utc']) for row in trace]
        self.h = [float(row['ump_sleep_inertia_h']) for row in trace]
        if not self.times:
            raise ValueError('trajectory rows are required for the sleep-inertia track')
        if any(not math.isfinite(value) or value < 0.0 for value in self.h):
            raise ValueError('invalid sleep-inertia state row')

    def at(self, instant):
        index = bisect_right(self.times, instant) - 1
        if index < 0:
            index = 0
        return self.h[index]


def composite_phase_deviation(phase_track, start, day_count, day_hours=24.0):
    """Internal-phase CPD (Fischer et al. 2016) on Layer 1's ``delta_phi``.

    For internal day ``i`` (a 24 h span of internal time anchored at the
    reference time -- never a wall-clock day, so timezone switches cannot
    create artifacts): ``x_i`` is the daily displacement of the internal
    phase from its entrained reference (the day's mean ``delta_phi``), ``y_i``
    the day-to-day phase jump (``x_i - x_{i-1}``; ``y_0 = 0``), and
    ``CPD_i = hypot(x_i, y_i)``. Means and differences only -- no division
    by small quantities, hence no small-denominator blowup.
    """
    x = phase_track.day_means(start, day_count, day_hours)
    days = []
    previous = 0.0
    cursor = start
    for index, x_i in enumerate(x):
        y_i = x_i - previous
        days.append((cursor, cursor + timedelta(hours=day_hours), x_i, y_i,
                     math.hypot(x_i, y_i)))
        previous = x_i
        cursor += timedelta(hours=day_hours)
    return days


def reserve_score(d_bar_value, d_4h):
    """Display mapping: ``100 * exp(-max(0, d_bar) / D_4h)`` (ADR-0002)."""
    return 100.0 * math.exp(-max(0.0, d_bar_value) / d_4h)


def alertness_at(trajectory, phase_track, instant, home_timezone,
                 sleep_inertia_track=None):
    """Eq (1) mean PVT RT (ms) at ``instant``: replayed kernel state combined
    with the Layer 1 phase track in the home frame (Layer 1's own
    row-annotation combination convention). When ``sleep_inertia_track`` is
    supplied, Layer 1's ``RT_eff = P + xi_h * h`` overlay is applied."""
    state = trajectory.state_at(instant)
    alertness = alertness_impairment(state[0], state[1],
                                     local_clock_hours(instant, home_timezone=home_timezone),
                                     phase_offset_hours=phase_track.at(instant))
    if sleep_inertia_track is not None:
        return sleep_inertia_rt_eff(alertness, sleep_inertia_track.at(instant))
    return alertness
