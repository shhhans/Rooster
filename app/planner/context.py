"""Planning context: free windows, baseline phase sampling and local proxies.

Stage 1 uses the public Layer 1 APIs (``advance_ump``, Eq 2 SOL, Eq 3
duration) and a single baseline ``api.compute`` trace for the initial
physiological state and phase-offset sampling. The baseline trace is a
planning approximation only; Stage 3 re-evaluates every surviving candidate
through the authoritative Layer 2 ``evaluate_sleep_plan`` facade.
"""
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

from app.evaluation import (DUTY_EVENT_KINDS, EQ17_ROUNDING_TOLERANCE_HOURS,
                            EQ18_MIN_PLAN_HOURS, EQ18_SOL_MINUTES, NAP_MAX_HOURS,
                            SLEEP_EFFICIENCY_MIN, SOL_HARD_GATE_MINUTES)
from app.sleep_model import api as sleep_api

from .constants import (BOUNDARY_EPSILON_HOURS, EQ3_LONG_SLEEP_SIDE_HOURS,
                        EQ3_SEARCH_HOURS, MAIN_SLEEP_GRID_MINUTES)

UTC = timezone.utc


def parse_instant(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('timezone-aware instant required')
    return parsed.astimezone(UTC)


def stamp_instant(value: datetime) -> str:
    return parse_instant(value).isoformat().replace('+00:00', 'Z')


def parse_interval(event: Dict[str, Any]) -> Tuple[datetime, datetime]:
    start = parse_instant(event['start_utc'])
    end = parse_instant(event['end_utc'])
    if end <= start:
        raise ValueError('invalid interval: ' + str(event.get('id')))
    return start, end


def merge_intervals(pieces: Iterable[Tuple[datetime, datetime]]) -> List[Tuple[datetime, datetime]]:
    merged: List[Tuple[datetime, datetime]] = []
    for start, end in sorted(pieces):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def overlap_hours(a: Sequence[Tuple[datetime, datetime]],
                  b: Sequence[Tuple[datetime, datetime]]) -> float:
    total = 0.0
    index_b = 0
    for a_start, a_end in a:
        for index in range(index_b, len(b)):
            b_start, b_end = b[index]
            if b_end <= a_start:
                index_b = index + 1
                continue
            if b_start >= a_end:
                break
            total += (min(a_end, b_end) - max(a_start, b_start)).total_seconds() / 3600.0
    return total


def local_clock_hour(instant: datetime, zone: str) -> float:
    local = instant.astimezone(ZoneInfo(zone))
    return (local.hour + local.minute / 60.0 + local.second / 3600.0
            + local.microsecond / 3.6e9)


def _habit_clock(value: Any) -> float:
    if isinstance(value, (int, float)):
        result = float(value)
    else:
        hour, minute = str(value).split(':')
        result = int(hour) + int(minute) / 60.0
    return result % 24.0


@dataclass(frozen=True)
class PlacedSleep:
    """Internal placed sleep interval. ``role`` leaves room for #59 naps."""

    start: datetime
    end: datetime
    role: str = 'main'


@dataclass(frozen=True)
class WindowAction:
    """One action emitted by a window action expander."""

    kind: str
    block: Optional[PlacedSleep]
    end_state: Tuple[float, float]


class PlannerContext:
    """Shared read-only context plus Layer 1 screening helpers."""

    def __init__(self, timeline_snapshot: Dict[str, Any], *, reference_time_utc: str,
                 horizon_hours: float, physiology_config: Any = None,
                 scan_step_minutes: float = 30.0):
        if not isinstance(timeline_snapshot, dict):
            raise TypeError('timeline_snapshot must be a snapshot dict')
        if 'now_utc' not in timeline_snapshot:
            raise ValueError('timeline_snapshot missing required field: now_utc')
        self.snapshot = timeline_snapshot
        self.reference_time = parse_instant(reference_time_utc)
        self.horizon_hours = float(horizon_hours)
        if self.horizon_hours <= 0:
            raise ValueError('horizon_hours must be positive')
        self.end_time = self.reference_time + timedelta(hours=self.horizon_hours)
        self.scan_step_minutes = float(scan_step_minutes)
        if self.scan_step_minutes <= 0:
            raise ValueError('scan_step_minutes must be positive')
        profile = timeline_snapshot.get('profile', {}) or {}
        self.profile = profile
        self.home_timezone = profile.get('home_timezone', 'UTC')
        self.physiology_config = physiology_config
        self._build_free_windows()
        self._build_baseline_trace()
        self._habit_spans = self._build_habit_spans()

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def _build_free_windows(self) -> None:
        events = self.snapshot.get('events', []) or []
        blocked: List[Tuple[datetime, datetime]] = []
        for event in events:
            kind = event.get('kind')
            is_fixed_commitment = (kind == 'commitment'
                                   and event.get('locked', True) is not False)
            if kind not in DUTY_EVENT_KINDS and not is_fixed_commitment:
                continue
            start, end = parse_interval(event)
            start = max(start, self.reference_time)
            end = min(end, self.end_time)
            if end > start:
                blocked.append((start, end))
        blocked = merge_intervals(blocked)
        windows: List[Tuple[datetime, datetime]] = []
        cursor = self.reference_time
        for start, end in blocked:
            if start > cursor:
                windows.append((cursor, start))
            cursor = max(cursor, end)
        if cursor < self.end_time:
            windows.append((cursor, self.end_time))
        self.free_windows: Tuple[Tuple[datetime, datetime], ...] = tuple(windows)

    def window_containing(self, block: PlacedSleep) -> Optional[Tuple[datetime, datetime]]:
        for start, end in self.free_windows:
            if start <= block.start and block.end <= end:
                return start, end
        return None

    # ------------------------------------------------------------------
    # Baseline Layer 1 state / phase approximation
    # ------------------------------------------------------------------
    def _build_baseline_trace(self) -> None:
        core = sleep_api.compute(
            self.snapshot, [], start_utc=stamp_instant(self.reference_time),
            end_utc=stamp_instant(self.end_time), mode='forecast',
            config=self.physiology_config)
        trace = core['trace']
        if not trace:
            raise ValueError('Layer 1 baseline trace is empty')
        first = trace[0]
        self.initial_state: Tuple[float, float] = (
            float(first['ump_S_ms']), float(first['ump_debt']))
        self.phase_offsets: Tuple[float, ...] = tuple(
            float(row.get('ump_phase_offset_hours', 0.0)) for row in trace)
        self._trace_step_seconds = 60.0

    def phase_offset_at(self, instant: datetime) -> float:
        elapsed = (instant - self.reference_time).total_seconds()
        index = int(round(elapsed / self._trace_step_seconds))
        if index < 0:
            return self.phase_offsets[0]
        if index >= len(self.phase_offsets):
            return self.phase_offsets[-1]
        return self.phase_offsets[index]

    def _build_habit_spans(self) -> Tuple[Tuple[datetime, datetime], ...]:
        try:
            bed = _habit_clock(self.profile.get('habit_bed_local', '23:00'))
            wake = _habit_clock(self.profile.get('habit_wake_local', '07:00'))
        except (TypeError, ValueError):
            bed, wake = 23.0, 7.0
        zone = ZoneInfo(self.home_timezone)
        start_day = (self.reference_time.astimezone(zone).date() - timedelta(days=1))
        end_day = (self.end_time.astimezone(zone).date() + timedelta(days=1))
        day: date = start_day
        pieces: List[Tuple[datetime, datetime]] = []
        while day <= end_day:
            bed_hour = int(bed)
            bed_minute = int(round((bed - bed_hour) * 60.0))
            wake_hour = int(wake)
            wake_minute = int(round((wake - wake_hour) * 60.0))
            bed_local = datetime.combine(day, time(hour=bed_hour, minute=bed_minute),
                                         tzinfo=zone)
            wake_day = day + timedelta(days=1) if wake <= bed else day
            wake_local = datetime.combine(wake_day, time(hour=wake_hour,
                                                         minute=wake_minute), tzinfo=zone)
            pieces.append((bed_local.astimezone(UTC), wake_local.astimezone(UTC)))
            day += timedelta(days=1)
        return tuple(merge_intervals(pieces))

    # ------------------------------------------------------------------
    # Layer 1 screening primitives
    # ------------------------------------------------------------------
    def advance_awake(self, state: Tuple[float, float], hours: float) -> Tuple[float, float]:
        if hours <= 0.0:
            return state
        return sleep_api.advance_ump(state, hours, asleep=False)

    def advance_asleep(self, state: Tuple[float, float], hours: float) -> Tuple[float, float]:
        if hours <= 0.0:
            return state
        return sleep_api.advance_ump(state, hours, asleep=True)

    def _block_physiology(self, state: Tuple[float, float], start: datetime,
                          end: datetime) -> Dict[str, Any]:
        clock = local_clock_hour(start, self.home_timezone)
        phase = self.phase_offset_at(start)
        sol_minutes = sleep_api.sleep_latency_minutes(
            state, clock_hours=clock, phase_offset_hours=phase)
        natural = sleep_api.spontaneous_sleep_duration_hours(
            state, onset_clock_hours=clock, phase_offset_hours=phase,
            max_hours=EQ3_SEARCH_HOURS)
        return {'clock': clock, 'phase': phase, 'sol_minutes': sol_minutes,
                'natural_hours': natural}

    def main_sleep_bounds(self, onset: datetime, window_end: datetime,
                          sol_minutes: float,
                          natural_hours: Optional[float]) -> Optional[float]:
        """Largest gate-feasible main-sleep duration in hours, or None.

        The duration is laid on the 15 min local-refinement grid below the
        natural Eq 3 cap (leaving deterministic boundary-adjustment slack),
        while respecting Eq 17, Eq 18, NSF sleep efficiency and the main-sleep
        track bound.
        """
        remaining = (window_end - onset).total_seconds() / 3600.0
        cap = remaining if natural_hours is None else min(remaining, natural_hours)
        cap = min(cap, remaining, natural_hours + EQ17_ROUNDING_TOLERANCE_HOURS
                  - BOUNDARY_EPSILON_HOURS) if natural_hours is not None else cap
        sol_hours = sol_minutes / 60.0
        lower = max(
            NAP_MAX_HOURS + BOUNDARY_EPSILON_HOURS,
            sol_hours / (1.0 - SLEEP_EFFICIENCY_MIN) + BOUNDARY_EPSILON_HOURS,
        )
        if sol_minutes >= EQ18_SOL_MINUTES:
            lower = max(lower, EQ18_MIN_PLAN_HOURS + BOUNDARY_EPSILON_HOURS)
        quantum_hours = MAIN_SLEEP_GRID_MINUTES / 60.0
        # Leave one refinement grid step of deterministic headroom below the
        # cap so Stage 2 boundary adjustments can extend the block without
        # crossing Eq 17.
        seed_cap = max(0.0, cap - quantum_hours)
        planned = math.floor((seed_cap + 1e-9) / quantum_hours) * quantum_hours
        if planned < lower or planned <= 0.0:
            return None
        return planned

    def is_block_gate_feasible(self, state: Tuple[float, float], start: datetime,
                               end: datetime) -> bool:
        """Cheap Layer 1 mirror of the Layer 2 main-sleep validity rules."""
        planned_hours = (end - start).total_seconds() / 3600.0
        if planned_hours <= NAP_MAX_HOURS:
            return False
        info = self._block_physiology(state, start, end)
        sol_minutes = info['sol_minutes']
        natural = info['natural_hours']
        if sol_minutes > SOL_HARD_GATE_MINUTES:
            return False
        if sol_minutes >= EQ18_SOL_MINUTES and planned_hours < EQ18_MIN_PLAN_HOURS:
            return False
        if natural is not None and not natural > EQ3_LONG_SLEEP_SIDE_HOURS:
            return False
        if natural is not None and planned_hours > natural + EQ17_ROUNDING_TOLERANCE_HOURS:
            return False
        available = max(0.0, planned_hours - sol_minutes / 60.0)
        realized = min(available, natural) if natural is not None else available
        efficiency = realized / planned_hours if planned_hours > 0 else 0.0
        return efficiency >= SLEEP_EFFICIENCY_MIN

    def plan_is_feasible(self, blocks: Sequence[PlacedSleep]) -> bool:
        ordered = sorted(blocks, key=lambda block: block.start)
        state = self.initial_state
        cursor = self.reference_time
        for block in ordered:
            if block.start < cursor or block.start < self.reference_time \
                    or block.end > self.end_time or block.end <= block.start:
                return False
            if self.window_containing(block) is None:
                return False
            state = self.advance_awake(state, (block.start - cursor).total_seconds() / 3600.0)
            if not self.is_block_gate_feasible(state, block.start, block.end):
                return False
            state = self.advance_asleep(
                state, (block.end - block.start).total_seconds() / 3600.0)
            cursor = block.end
        return True

    # ------------------------------------------------------------------
    # Deterministic local proxy for Stage 1 pruning / Stage 2 moves
    # ------------------------------------------------------------------
    def _habit_deviation_hours(self, blocks: Sequence[PlacedSleep],
                               until: datetime) -> float:
        if until <= self.reference_time:
            return 0.0
        block_spans = merge_intervals(
            (max(block.start, self.reference_time), min(block.end, until))
            for block in blocks if block.end > self.reference_time and block.start < until)
        habit_spans = []
        for start, end in self._habit_spans:
            clipped = (max(start, self.reference_time), min(end, until))
            if clipped[1] > clipped[0]:
                habit_spans.append(clipped)
        habit_spans = merge_intervals(habit_spans)
        total_blocks = sum((b - a).total_seconds() for a, b in block_spans) / 3600.0
        total_habit = sum((b - a).total_seconds() for a, b in habit_spans) / 3600.0
        shared = overlap_hours(block_spans, habit_spans)
        return max(0.0, total_blocks + total_habit - 2.0 * shared)

    def simulate_state_at(self, blocks: Sequence[PlacedSleep],
                          until: datetime) -> Tuple[float, float]:
        ordered = sorted((block for block in blocks if block.start < until),
                         key=lambda block: block.start)
        state = self.initial_state
        cursor = self.reference_time
        for block in ordered:
            if block.start > cursor:
                state = self.advance_awake(
                    state, (block.start - cursor).total_seconds() / 3600.0)
                cursor = block.start
            sleep_end = min(block.end, until)
            if sleep_end > cursor:
                state = self.advance_asleep(
                    state, (sleep_end - cursor).total_seconds() / 3600.0)
                cursor = sleep_end
            if cursor >= until:
                return state
        if cursor < until:
            state = self.advance_awake(state, (until - cursor).total_seconds() / 3600.0)
        return state

    def proxy_scores(self, blocks: Sequence[PlacedSleep], *, state: Tuple[float, float],
                     until: datetime) -> Tuple[float, float, float]:
        """Higher-is-better prefix/final proxy: recovery, alertness, habit fit."""
        return (-float(state[1]), -float(state[0]) / 1000.0,
                -self._habit_deviation_hours(blocks, until))

    def plan_proxy(self, blocks: Sequence[PlacedSleep]) -> Tuple[Tuple[float, float, float],
                                                                Tuple[float, float]]:
        final_state = self.simulate_state_at(blocks, self.end_time)
        return self.proxy_scores(blocks, state=final_state, until=self.end_time), final_state
