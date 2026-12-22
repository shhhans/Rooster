"""Window action expanders for the Stage 1 progressive beam search.

The search skeleton is deliberately decoupled from the action space: every
free-window decision expands a list of :class:`WindowActionExpander`
implementations that receive the beam state at the window start and return
placement actions with the real post-sleep physiological state advanced to
the window end. Slice 1 ships the main-sleep expander only; #59 can mount a
joint causal ``Strategic Nap`` expander (<= 40 min) in the same window
alongside main-sleep and skip branches without rewriting the beam skeleton.
"""
from datetime import datetime, timedelta
from typing import List, Protocol, Sequence, Tuple

from app.evaluation import NAP_MAX_HOURS, SOL_HARD_GATE_MINUTES
from app.sleep_model import api as sleep_api

from .constants import (BOUNDARY_EPSILON_HOURS, EQ3_LONG_SLEEP_SIDE_HOURS,
                        EQ3_SEARCH_HOURS)
from .context import PhaseTrack, PlacedSleep, PlannerContext, WindowAction, local_clock_hour


class WindowActionExpander(Protocol):
    """Extension point for one action family inside a free window."""

    name: str

    def expand(self, context: PlannerContext, state_at_window_start: Tuple[float, float],
               window: Tuple[datetime, datetime], phase_track: PhaseTrack) -> Sequence[WindowAction]:
        ...


class MainSleepActionExpander:
    """Deterministic main-sleep placement scan within one free window.

    Scans onsets on the shared step grid, prunes with ``SOL <= 30 min`` and
    the Eq 3 long-sleep side (``spontaneous > 6 h`` or open-ended), computes
    the largest gate-feasible planned duration (Eq 17 cap, Eq 18 minimum,
    NSF sleep efficiency, NASA main-sleep track bound), and advances the
    real UMP state through sleep and the remainder of the window.
    """

    name = 'main_sleep'

    def expand(self, context: PlannerContext, state_at_window_start: Tuple[float, float],
               window: Tuple[datetime, datetime], phase_track: PhaseTrack) -> List[WindowAction]:
        window_start, window_end = window
        window_hours = (window_end - window_start).total_seconds() / 3600.0
        if window_hours <= NAP_MAX_HOURS + BOUNDARY_EPSILON_HOURS:
            return []
        step = timedelta(minutes=context.scan_step_minutes)
        actions: List[WindowAction] = []
        seen = set()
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
                        residual = (window_end - wake).total_seconds() / 3600.0
                        post_sleep = context.advance_asleep(state_onset, planned)
                        end_state = context.advance_awake(post_sleep, residual)
                        if wake not in seen:
                            seen.add(wake)
                            actions.append(WindowAction(
                                kind=self.name,
                                blocks=(PlacedSleep(start=onset, end=wake, role='main'),),
                                end_state=end_state))
            offset += step
        return actions
