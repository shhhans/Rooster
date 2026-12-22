"""Window action expanders for the Stage 1 progressive beam search.

The search skeleton is deliberately decoupled from the action space: every
free-window decision expands a list of :class:`WindowActionExpander`
implementations that receive the beam state at the window start and return
placement actions with the real post-sleep physiological state advanced to
the window end. Two expanders ship: main-sleep placement and the joint causal
``Strategic Nap`` (<= 40 min) branch, which runs in the same free window
alongside main sleep and skip without post-hoc insertion.
"""
from datetime import datetime, timedelta
from typing import List, Protocol, Sequence, Tuple

from app.evaluation import INERTIA_BUFFER_HOURS, NAP_MAX_HOURS, SOL_HARD_GATE_MINUTES
from app.sleep_model import api as sleep_api

from .constants import (BOUNDARY_EPSILON_HOURS, EQ3_LONG_SLEEP_SIDE_HOURS,
                        EQ3_SEARCH_HOURS, MAIN_SLEEP_ROLE,
                        NAP_DURATION_GRID_MINUTES, NAP_MAX_DURATION_MINUTES,
                        NAP_MIN_DURATION_MINUTES, NAP_MIN_WINDOW_HOURS,
                        NIGHT_OR_EARLY_DUTY_END_HOUR,
                        NIGHT_OR_EARLY_DUTY_START_HOUR,
                        PRE_DUTY_NAP_MIN_WAKE_HOURS, STRATEGIC_NAP_ROLE)
from .context import PhaseTrack, PlacedSleep, PlannerContext, WindowAction, local_clock_hour


class WindowActionExpander(Protocol):
    """Extension point for one action family inside a free window."""

    name: str

    def expand(self, context: PlannerContext, state_at_window_start: Tuple[float, float],
               window: Tuple[datetime, datetime], phase_track: PhaseTrack,
               prior_blocks: Sequence[PlacedSleep] = ()) -> Sequence[WindowAction]:
        ...


def _main_sleep_placements(context: PlannerContext,
                           state_at_window_start: Tuple[float, float],
                           window: Tuple[datetime, datetime],
                           phase_track: PhaseTrack):
    """Yield deterministic Stage 1 main-sleep placements in one free window."""
    window_start, window_end = window
    window_hours = (window_end - window_start).total_seconds() / 3600.0
    if window_hours <= NAP_MAX_HOURS + BOUNDARY_EPSILON_HOURS:
        return
    step = timedelta(minutes=context.scan_step_minutes)
    offset = timedelta(0)
    while window_start + offset < window_end:
        onset = window_start + offset
        remaining = (window_end - onset).total_seconds() / 3600.0
        if remaining < NAP_MAX_HOURS + BOUNDARY_EPSILON_HOURS:
            break
        elapsed_hours = offset.total_seconds() / 3600.0
        state_onset = context.advance_awake(state_at_window_start, elapsed_hours)
        onset_clock = local_clock_hour(onset, context.home_timezone)
        phase = phase_track.offset_at(onset)
        sol_minutes = sleep_api.sleep_latency_minutes(
            state_onset, clock_hours=onset_clock, phase_offset_hours=phase)
        if sol_minutes <= SOL_HARD_GATE_MINUTES:
            natural = sleep_api.spontaneous_sleep_duration_hours(
                state_onset, onset_clock_hours=onset_clock,
                phase_offset_hours=phase, max_hours=EQ3_SEARCH_HOURS)
            long_sleep_side = (natural is None
                               or natural > EQ3_LONG_SLEEP_SIDE_HOURS)
            if long_sleep_side:
                planned = context.main_sleep_bounds(
                    onset, window_end, sol_minutes, natural)
                if planned is not None and planned > 0.0:
                    wake = onset + timedelta(hours=planned)
                    yield onset, wake, planned, state_onset
        offset += step


def _has_main_sleep_placement(context: PlannerContext,
                              state_at_window_start: Tuple[float, float],
                              window: Tuple[datetime, datetime],
                              phase_track: PhaseTrack) -> bool:
    return next(
        _main_sleep_placements(context, state_at_window_start, window,
                               phase_track),
        None) is not None


class MainSleepActionExpander:
    """Deterministic main-sleep placement scan within one free window.

    Scans onsets on the shared step grid, prunes with ``SOL <= 30 min`` and
    the Eq 3 long-sleep side (``spontaneous > 6 h`` or open-ended), computes
    the largest gate-feasible planned duration (Eq 17 cap, Eq 18 minimum,
    NSF sleep efficiency, NASA main-sleep track bound), and advances the
    real UMP state through sleep and the remainder of the window.
    """

    name = 'main_sleep'
    accepts_prior_blocks = True

    def expand(self, context: PlannerContext, state_at_window_start: Tuple[float, float],
               window: Tuple[datetime, datetime], phase_track: PhaseTrack,
               prior_blocks: Sequence[PlacedSleep] = ()) -> List[WindowAction]:
        window_start, window_end = window
        actions: List[WindowAction] = []
        seen = set()
        for onset, wake, planned, state_onset in _main_sleep_placements(
                context, state_at_window_start, window, phase_track):
            residual = (window_end - wake).total_seconds() / 3600.0
            post_sleep = context.advance_asleep(state_onset, planned)
            end_state = context.advance_awake(post_sleep, residual)
            if wake not in seen:
                seen.add(wake)
                actions.append(WindowAction(
                    kind=self.name,
                    blocks=(PlacedSleep(start=onset, end=wake,
                                        role=MAIN_SLEEP_ROLE),),
                    end_state=end_state))
        return actions


class StrategicNapActionExpander:
    """Joint causal ``Strategic Nap`` (<= 40 min) branch inside a free window.

    Only controlled high-value trigger points are branched:

    - **pre-Duty prophylactic nap**: the window ends at an early/overnight
      Duty (home-local start in [21:00, 24:00) or [00:00, 09:00)), and the
      onset is reached after elevated continuous wakefulness
      (``>= PRE_DUTY_NAP_MIN_WAKE_HOURS``);
    - **tight inter-Duty gap**: a horizon-interior gap between two Duties
      where no main-sleep placement is feasible and the gap is long enough
      for a 30-40 min nap plus the mandatory 15 min post-wake inertia
      buffer.

    Every emitted nap satisfies the Layer 2 strategic-nap track rules
    (``<= 40 min``, SOL hard gate, Eq 18, 15 min inertia buffer) and, as a
    planner-side stricter admission constraint required by Issue #59, the
    NSF 85% efficiency bound (Layer 2's strategic-nap track itself does not
    gate on Eq 17 / efficiency). Each nap advances the real post-nap
    ``(S, d)`` state through the remainder of the window so downstream
    windows plan main sleep causally. At most one nap is allowed between
    consecutive main-sleep blocks.
    """

    name = STRATEGIC_NAP_ROLE
    accepts_prior_blocks = True

    @staticmethod
    def _nap_since_last_main(prior_blocks: Sequence[PlacedSleep]) -> int:
        count = 0
        for block in sorted(prior_blocks, key=lambda item: (item.start, item.end),
                            reverse=True):
            if block.role == STRATEGIC_NAP_ROLE:
                count += 1
            elif block.role == MAIN_SLEEP_ROLE:
                break
        return count

    def _durations_hours(self) -> List[float]:
        durations: List[float] = []
        minutes = NAP_MIN_DURATION_MINUTES
        while minutes <= NAP_MAX_DURATION_MINUTES + 1e-9:
            durations.append(minutes / 60.0)
            minutes += NAP_DURATION_GRID_MINUTES
        return durations

    def _candidate_onsets(self, window_start: datetime, latest_onset: datetime,
                          step_minutes: float) -> List[datetime]:
        if latest_onset < window_start:
            return []
        step = timedelta(minutes=step_minutes)
        onsets: List[datetime] = []
        seen = set()
        onset = window_start
        while onset <= latest_onset:
            if onset not in seen:
                seen.add(onset)
                onsets.append(onset)
            onset += step
        if latest_onset not in seen:
            onsets.append(latest_onset)
        return onsets

    def _is_early_or_overnight_duty(self, context: PlannerContext,
                                    instant: datetime) -> bool:
        if not context.duty_starts_at(instant):
            return False
        hour = local_clock_hour(instant, context.home_timezone)
        return (hour >= NIGHT_OR_EARLY_DUTY_START_HOUR
                or hour < NIGHT_OR_EARLY_DUTY_END_HOUR)

    def expand(self, context: PlannerContext, state_at_window_start: Tuple[float, float],
               window: Tuple[datetime, datetime], phase_track: PhaseTrack,
               prior_blocks: Sequence[PlacedSleep] = ()) -> List[WindowAction]:
        if self._nap_since_last_main(prior_blocks) >= 1:
            return []
        window_start, window_end = window
        window_hours = (window_end - window_start).total_seconds() / 3600.0
        if window_hours <= 0.0:
            return []
        pre_duty = self._is_early_or_overnight_duty(context, window_end)
        tight_gap = (
            context.is_inter_duty_gap(window)
            and window_hours >= NAP_MIN_WINDOW_HOURS - BOUNDARY_EPSILON_HOURS
            and not _has_main_sleep_placement(
                context, state_at_window_start, window, phase_track)
        )
        if not pre_duty and not tight_gap:
            return []
        requires_elevated_wake = pre_duty and not tight_gap
        wake_since = context.continuous_wake_since(prior_blocks)
        # Trigger windows end at a hard Duty boundary; every nap must leave
        # the mandatory post-wake inertia buffer before that boundary.
        end_limit = window_end - timedelta(hours=INERTIA_BUFFER_HOURS)
        actions: List[WindowAction] = []
        seen = set()
        for duration_hours in self._durations_hours():
            duration = timedelta(hours=duration_hours)
            latest_onset = end_limit - duration
            if latest_onset < window_start:
                continue
            for onset in self._candidate_onsets(
                    window_start, latest_onset, context.scan_step_minutes):
                end = onset + duration
                if requires_elevated_wake:
                    awake_hours = (onset - wake_since).total_seconds() / 3600.0
                    if awake_hours < PRE_DUTY_NAP_MIN_WAKE_HOURS:
                        continue
                elapsed_hours = (onset - window_start).total_seconds() / 3600.0
                state_onset = context.advance_awake(state_at_window_start, elapsed_hours)
                if not context.is_strategic_nap_feasible(
                        state_onset, onset, end, phase_track):
                    continue
                key = (onset, end)
                if key in seen:
                    continue
                seen.add(key)
                post_nap = context.advance_asleep(state_onset, duration_hours)
                residual = (window_end - end).total_seconds() / 3600.0
                end_state = context.advance_awake(post_nap, residual)
                actions.append(WindowAction(
                    kind=self.name,
                    blocks=(PlacedSleep(start=onset, end=end,
                                        role=STRATEGIC_NAP_ROLE),),
                    end_state=end_state))
        return actions
