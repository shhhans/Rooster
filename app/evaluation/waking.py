"""Off-duty waking quality over the non-duty awake set M (Layer 2, ADR-0002).

M is the subset of ``[t0, t0 + horizon)`` outside work-adjacent
non-sleepable spans (Duty / flight / commute) and planned sleep. Four raw primary-source metric groups are reported (off-duty awake
hours; supra-340 ms 0.06%-BAC exceedance hours and AUC; PVT mean/P95/peak
RT and the Basner & Dinges 2011 response speed 1000/RT; life
compatibility), alongside the display wrapper

    W_eff = integral over M of  w_local(t) * clip((340 - RT(t)) /
                                                  (340 - RT_rested), 0, 1) dt

where ``w_local`` weights the pre-fixed local daytime activity window
(wall-clock based, never body CBT -- the UMP kernel's ``kappa * C``
circadian term is already inside RT, so a CBT-based kernel would
double-count it) and ``RT_rested`` is the fixed well-rested Habitual
Schedule waking mean anchor (ADR-0002 display boundary).

RT is sampled at the midpoint of each grid-aligned piece of M: the 15 min
lattice is a documented display-engineering resolution, while the
anti-gaming property is exact -- any sample at or above 340 ms contributes
exactly zero to ``w_eff`` because of the clip.
"""
from datetime import timedelta
from zoneinfo import ZoneInfo

from app.contracts.time import dt, interval, merge, stamp

from .constants import (LOCATION_EVENT_KINDS, PVT_IMPAIRMENT_RT_MS, RT_RESTED_MS,
                        W_LOCAL_DAY_END_HOUR, W_LOCAL_DAY_START_HOUR)
from .report import WakingQuality, WakingQualitySample
from .trajectory import alertness_at, habit_sleep_spans, subtract_spans


def local_timezone_at(events, instant, home_timezone):
    """The crew's local wall-clock timezone at ``instant``.

    Derived from the active location-bearing events (declared photopic
    scenario semantics -- an unknown location is never inferred from a
    flight); the profile's home timezone is the fallback whenever the
    active events do not agree on a single timezone.
    """
    active = [event for event in events
              if event.get('kind') in LOCATION_EVENT_KINDS
              and dt(event['start_utc']) <= instant < dt(event['end_utc'])]
    zones = {event.get('timezone') for event in active if event.get('timezone')}
    if len(zones) == 1:
        return next(iter(zones))
    return home_timezone


def local_daytime_spans(start, end, home_timezone, events, scan_step_minutes=15):
    """Pre-fixed local daytime window spans within ``[start, end)``.

    The window follows the crew's local clock at each instant (declared
    location events with the home timezone as fallback), so a transmeridian
    trip moves the window with the crew instead of pinning it to one wall.
    Split at local daytime boundaries and location-event boundaries, with a
    15-minute scan for timezone offset transitions.
    """
    step = timedelta(minutes=scan_step_minutes)
    pieces = []
    cursor = start
    while cursor < end:
        zone = local_timezone_at(events, cursor, home_timezone)
        local = cursor.astimezone(ZoneInfo(zone))
        hour = local.hour + local.minute / 60.0 + local.second / 3600.0
        boundary = min(cursor + step, end)
        for target_hour in (W_LOCAL_DAY_START_HOUR, W_LOCAL_DAY_END_HOUR):
            target = local.replace(hour=int(target_hour), minute=0, second=0, microsecond=0)
            if target <= local:
                target += timedelta(days=1)
            boundary = min(boundary, target.astimezone(cursor.tzinfo))
        for event in events:
            if event.get('kind') in LOCATION_EVENT_KINDS:
                for key in ('start_utc', 'end_utc'):
                    event_time = dt(event[key])
                    if cursor < event_time < boundary:
                        boundary = event_time
        if W_LOCAL_DAY_START_HOUR <= hour < W_LOCAL_DAY_END_HOUR:
            pieces.append((cursor, boundary))
        cursor = boundary
    return merge(pieces)


def _lattice_pieces(awake_spans, origin, step_hours):
    """Split the awake set into sub-pieces aligned to the evaluation lattice
    anchored at ``origin`` (the reference time). Each piece carries one
    midpoint RT sample of the display resolution."""
    step = timedelta(hours=step_hours)
    pieces = []
    for start, end in awake_spans:
        cursor = start
        while cursor < end:
            # Next lattice boundary strictly after the cursor.
            elapsed = (cursor - origin).total_seconds()
            next_index = int(elapsed // (step.total_seconds())) + 1
            boundary = min(origin + timedelta(seconds=next_index * step.total_seconds()), end)
            if boundary <= cursor:
                boundary = end
            pieces.append((cursor, boundary))
            cursor = boundary
    return pieces


def _overlap_hours(spans_a, spans_b):
    """Total intersecting hours of two merged span lists."""
    total = 0.0
    index_b = 0
    for a_start, a_end in spans_a:
        for index in range(index_b, len(spans_b)):
            b_start, b_end = spans_b[index]
            if b_end <= a_start:
                index_b = index + 1
                continue
            if b_start >= a_end:
                break
            total += (min(a_end, b_end) - max(a_start, b_start)).total_seconds() / 3600.0
    return total


def _symmetric_difference_hours(spans_a, spans_b):
    """Total hours covered by exactly one of two merged span lists."""
    covered_both = _overlap_hours(spans_a, spans_b)
    total_a = sum((b - a).total_seconds() for a, b in spans_a) / 3600.0
    total_b = sum((b - a).total_seconds() for a, b in spans_b) / 3600.0
    return total_a + total_b - 2.0 * covered_both


def waking_quality(trajectory, phase_track, *, start, end, home_timezone, events,
                   sleep_blocks, habit_profile, duty, flexible_commitments,
                   step_hours=15.0 / 60.0, sleep_inertia_track=None):
    """Compute the raw primary-source metrics and the display wrapper over M.

    ``duty`` carries the work-adjacent non-sleepable spans (Duty / flight /
    commute from ``gate.duty_spans``), so commute time is excluded from M and
    never contributes to ``W_eff``. ``sleep_inertia_track`` (optional) carries
    Layer 1's dynamic sleep-inertia ``h(t)``; when supplied every RT sample is
    the effective ``RT_eff = P + xi_h * h``, so post-wake recovery lowers
    ``w_eff`` and raises the supra-340 ms duration/AUC. Slow-debt recovery and
    ReserveScore never read this track.
    """
    sleep_spans = merge(interval(block) for block in sleep_blocks)
    busy = merge(duty + sleep_spans)
    awake = subtract_spans([(start, end)], busy)
    pieces = _lattice_pieces(awake, start, step_hours)
    daytime = local_daytime_spans(start, end, home_timezone, events)

    total_hours = 0.0
    exceedance_hours = 0.0
    auc = 0.0
    weighted_rt = 0.0
    weighted_reciprocal = 0.0
    rt_values = []
    w_eff = 0.0
    samples = []
    for piece_start, piece_end in pieces:
        duration_hours = (piece_end - piece_start).total_seconds() / 3600.0
        midpoint = piece_start + (piece_end - piece_start) / 2
        rt = alertness_at(trajectory, phase_track, midpoint, home_timezone,
                          sleep_inertia_track=sleep_inertia_track)
        total_hours += duration_hours
        weighted_rt += duration_hours * rt
        weighted_reciprocal += duration_hours * 1000.0 / rt
        rt_values.append(rt)
        samples.append(WakingQualitySample(start_utc=stamp(piece_start),
                                           end_utc=stamp(piece_end), rt_ms=rt))
        if rt > PVT_IMPAIRMENT_RT_MS:
            exceedance_hours += duration_hours
            auc += duration_hours * (rt - PVT_IMPAIRMENT_RT_MS)
        daytime_piece_hours = _overlap_hours([(piece_start, piece_end)], daytime)
        if daytime_piece_hours:
            w_eff += daytime_piece_hours * min(1.0, max(
                0.0, (PVT_IMPAIRMENT_RT_MS - rt)
                / (PVT_IMPAIRMENT_RT_MS - RT_RESTED_MS)))

    daytime_hours = sum((b - a).total_seconds() for a, b in daytime) / 3600.0
    covered_daytime = _overlap_hours(awake, daytime)
    flexible_overlap = _overlap_hours(sleep_spans, merge(flexible_commitments))
    habit_spans = habit_sleep_spans(habit_profile, home_timezone, start, end)
    deviation = _symmetric_difference_hours(merge(sleep_spans), merge(habit_spans))

    p95 = None
    if rt_values:
        ordered = sorted(rt_values)
        rank = 0.95 * (len(ordered) - 1)
        low = int(rank)
        high = min(low + 1, len(ordered) - 1)
        p95 = ordered[low] + (ordered[high] - ordered[low]) * (rank - low)

    return WakingQuality(
        non_duty_awake_hours=total_hours,
        supra_exceedance_hours=exceedance_hours,
        supra_auc_ms_hours=auc,
        pvt_mean_rt_ms=weighted_rt / total_hours if total_hours > 0 else None,
        pvt_p95_rt_ms=p95,
        pvt_max_rt_ms=max(rt_values) if rt_values else None,
        mean_reciprocal_rt_per_s=weighted_reciprocal / total_hours if total_hours > 0 else None,
        flexible_commitment_overlap_hours=flexible_overlap,
        habit_deviation_hours=deviation,
        local_daytime_coverage_hours=covered_daytime,
        local_daytime_coverage_fraction=(
            covered_daytime / daytime_hours if daytime_hours > 0 else None),
        w_eff=w_eff,
        awake_rt_samples=samples)
