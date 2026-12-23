"""Planning context: free windows, candidate phase tracks and local proxies.

Stage 1/2 evaluate candidate onsets with the public Layer 1 APIs
(``advance_ump``, Eq 2 SOL, Eq 3 duration). The circadian phase offset
``delta_phi`` is read from the real Layer 1 trajectory of the candidate's
already-placed sleep blocks (via the public ``api.compute`` facade), not from
an all-awake reference trace, so sleep-gated darkness during earlier planned
sleeps is reflected before each onset. Stage 3 re-evaluates every surviving
candidate through the authoritative Layer 2 ``evaluate_sleep_plan`` facade.
"""
from bisect import bisect_left
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

from app.evaluation import (DUTY_EVENT_KINDS, EQ17_ROUNDING_TOLERANCE_HOURS,
                            EQ18_MIN_PLAN_HOURS, EQ18_SOL_MINUTES,
                            INERTIA_BUFFER_HOURS, NAP_MAX_HOURS,
                            SLEEP_EFFICIENCY_MIN, SOL_HARD_GATE_MINUTES)
from app.sleep_model import api as sleep_api

from .constants import (BOUNDARY_EPSILON_HOURS, EQ3_LONG_SLEEP_SIDE_HOURS,
                        EQ3_SEARCH_HOURS, MAIN_SLEEP_GRID_MINUTES,
                        MAIN_SLEEP_ROLE, STRATEGIC_NAP_ROLE)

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
    """One action emitted by a window action expander.

    ``blocks`` is empty for a skip action, one element for a main-sleep
    placement, and may carry multiple ordered blocks for future composite
    actions (for example #59 joint **Strategic Nap** + main sleep). The
    expander advances the physiological state through every supplied block in
    order before returning ``end_state`` at the window end.
    """

    kind: str
    blocks: Tuple[PlacedSleep, ...]
    end_state: Tuple[float, float]


class PhaseTrack:
    """Layer 1 ``delta_phi`` time series addressed by real row timestamps."""

    def __init__(self, times: Sequence[datetime], offsets: Sequence[float]):
        if len(times) != len(offsets) or not times:
            raise ValueError('phase track requires aligned non-empty samples')
        self.times = tuple(times)
        self.offsets = tuple(float(value) for value in offsets)

    @classmethod
    def from_trace(cls, trace: Sequence[Dict[str, Any]]) -> 'PhaseTrack':
        times: List[datetime] = []
        offsets: List[float] = []
        for row in trace:
            instant = parse_instant(row['time_utc'])
            value = row.get('ump_phase_offset_hours')
            if value is None:
                value = 0.0
            if times and instant <= times[-1]:
                if instant == times[-1]:
                    offsets[-1] = float(value)
                continue
            times.append(instant)
            offsets.append(float(value))
        if not times:
            raise ValueError('phase track trace is empty')
        return cls(times, offsets)

    def offset_at(self, instant: datetime) -> float:
        """Interpolate ``delta_phi`` at ``instant`` on the real row timestamps."""
        instant = parse_instant(instant)
        if instant <= self.times[0]:
            return self.offsets[0]
        if instant >= self.times[-1]:
            return self.offsets[-1]
        index = bisect_left(self.times, instant)
        if self.times[index] == instant:
            return self.offsets[index]
        left_time = self.times[index - 1]
        right_time = self.times[index]
        left_value = self.offsets[index - 1]
        right_value = self.offsets[index]
        fraction = ((instant - left_time).total_seconds()
                    / (right_time - left_time).total_seconds())
        # Shortest wrapped arc between adjacent samples (delta_phi is mod 24 h).
        delta = ((right_value - left_value + 12.0) % 24.0) - 12.0
        value = left_value + delta * fraction
        return ((value + 12.0) % 24.0) - 12.0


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
        self._phase_cache: Dict[Tuple[Tuple[datetime, datetime, str], ...],
                                Tuple[datetime, PhaseTrack]] = {}
        self.duty_spans: Tuple[Tuple[datetime, datetime], ...] = ()
        self.fixed_commitment_spans: Tuple[Tuple[datetime, datetime], ...] = ()
        self._build_free_windows()
        self.initial_awake_since = self._build_initial_awake_since()
        self._build_reference_trace()
        self._habit_spans = self._build_habit_spans()

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def _build_free_windows(self) -> None:
        events = self.snapshot.get('events', []) or []
        blocked: List[Tuple[datetime, datetime]] = []
        duties: List[Tuple[datetime, datetime]] = []
        fixed_commitments: List[Tuple[datetime, datetime]] = []
        for event in events:
            kind = event.get('kind')
            is_duty = kind in DUTY_EVENT_KINDS
            is_fixed_commitment = (kind == 'commitment'
                                   and bool(event.get('locked', True)))
            if not is_duty and not is_fixed_commitment:
                continue
            start, end = parse_interval(event)
            if is_duty:
                duties.append((start, end))
            elif is_fixed_commitment:
                fixed_commitments.append((start, end))
            start = max(start, self.reference_time)
            end = min(end, self.end_time)
            if end > start:
                blocked.append((start, end))
        self.duty_spans = tuple(duties)
        self.fixed_commitment_spans = tuple(fixed_commitments)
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

    def _build_initial_awake_since(self) -> datetime:
        """Latest observed wake / sleep end at or before the reference time.

        Falls back to the reference time when the snapshot carries no prior
        observed wake boundary, so continuous wakefulness is never overstated
        without evidence.
        """
        latest: Optional[datetime] = None
        for event in self.snapshot.get('events', []) or []:
            kind = event.get('kind')
            if kind == 'sleep_actual':
                try:
                    _, end = parse_interval(event)
                except (KeyError, TypeError, ValueError):
                    continue
                if end <= self.reference_time and (latest is None or end > latest):
                    latest = end
            elif kind in ('wake_actual', 'wake_inferred'):
                try:
                    start = parse_instant(event['start_utc'])
                except (KeyError, TypeError, ValueError):
                    continue
                if start <= self.reference_time and (latest is None or start > latest):
                    latest = start
        return self.reference_time if latest is None else latest

    def hard_constraint_spans(self) -> Tuple[Tuple[datetime, datetime], ...]:
        """All Duty and fixed-Commitment intervals in the snapshot."""
        return tuple(sorted(self.duty_spans + self.fixed_commitment_spans))

    def inertia_buffer_clear(self, wake: datetime) -> bool:
        """True when no Duty / fixed Commitment overlaps the post-wake buffer."""
        buffer_end = wake + timedelta(hours=INERTIA_BUFFER_HOURS)
        for hard_start, hard_end in self.hard_constraint_spans():
            if wake < hard_end and hard_start < buffer_end:
                return False
        return True

    def duty_starts_at(self, instant: datetime) -> bool:
        return any(start == instant for start, _ in self.duty_spans)

    def is_inter_duty_gap(self, window: Tuple[datetime, datetime]) -> bool:
        """True for a horizon-interior free window bounded by Duties."""
        start, end = window
        if start <= self.reference_time or end >= self.end_time:
            return False
        left_duty = any(duty_end == start for _, duty_end in self.duty_spans)
        right_duty = any(duty_start == end for duty_start, _ in self.duty_spans)
        return left_duty and right_duty

    def continuous_wake_since(self, blocks: Sequence[PlacedSleep]) -> datetime:
        """Start of the current continuous wake interval for ``blocks``."""
        if blocks:
            return max(block.end for block in blocks)
        return self.initial_awake_since

    def window_containing(self, block: PlacedSleep) -> Optional[Tuple[datetime, datetime]]:
        for start, end in self.free_windows:
            if start <= block.start and block.end <= end:
                return start, end
        return None

    # ------------------------------------------------------------------
    # Layer 1 state / candidate-specific phase trajectories
    # ------------------------------------------------------------------
    def _build_reference_trace(self) -> None:
        core = sleep_api.compute(
            self.snapshot, [], start_utc=stamp_instant(self.reference_time),
            end_utc=stamp_instant(self.end_time), mode='forecast',
            config=self.physiology_config)
        trace = core['trace']
        if not trace:
            raise ValueError('Layer 1 awake reference trace is empty')
        first = trace[0]
        self.initial_state: Tuple[float, float] = (
            float(first['ump_S_ms']), float(first['ump_debt']))
        self._reference_track = PhaseTrack.from_trace(trace)
        self._phase_cache[()] = (self.end_time, self._reference_track)

    @staticmethod
    def _phase_key(blocks: Sequence[PlacedSleep]) -> Tuple[Tuple[datetime, datetime, str], ...]:
        return tuple((block.start, block.end, block.role)
                     for block in sorted(blocks, key=lambda item: (item.start, item.end)))

    @staticmethod
    def _sleep_dicts(blocks: Sequence[PlacedSleep]) -> List[Dict[str, Any]]:
        ordered = sorted(blocks, key=lambda item: (item.start, item.end))
        return [{
            'id': f'candidate-{index + 1}',
            'start_utc': stamp_instant(block.start),
            'end_utc': stamp_instant(block.end),
            'role': block.role,
        } for index, block in enumerate(ordered)]

    def phase_track_for(self, blocks: Sequence[PlacedSleep],
                        end_time: datetime) -> PhaseTrack:
        """Return the real Layer 1 ``delta_phi`` trajectory for ``blocks``.

        The Layer 1 circadian trajectory is simulated from the reference time
        through the supplied planned sleep blocks; rows are addressed by their
        actual timestamps (no fixed 60 s indexing assumption).
        """
        end_time = parse_instant(end_time)
        key = self._phase_key(blocks)
        cached = self._phase_cache.get(key)
        if cached is not None and cached[0] >= end_time:
            return cached[1]
        if not key:
            # The all-awake reference trace already spans the full horizon.
            return self._reference_track
        requested_end = max(end_time, self.reference_time + timedelta(minutes=1))
        core = sleep_api.compute(
            self.snapshot, self._sleep_dicts(blocks),
            start_utc=stamp_instant(self.reference_time),
            end_utc=stamp_instant(requested_end), mode='forecast',
            config=self.physiology_config)
        track = PhaseTrack.from_trace(core['trace'])
        self._phase_cache[key] = (requested_end, track)
        return track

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
                          phase_track: PhaseTrack) -> Dict[str, Any]:
        clock = local_clock_hour(start, self.home_timezone)
        phase = phase_track.offset_at(start)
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

    def is_strategic_nap_feasible(self, state: Tuple[float, float], start: datetime,
                                  end: datetime, phase_track: PhaseTrack) -> bool:
        """Planner-side Strategic Nap admission screen.

        Must satisfy the Layer 2 strategic-nap track rules: the ``<= 40 min``
        controlled-rest bound, the SOL hard gate, Eq 18 (a nap is shorter
        than 1 h, so its operative SOL bound is ``< 15 min``) and the
        mandatory 15 min post-wake inertia buffer before any Duty / fixed
        Commitment. On top of the Layer 2 track, Issue #59 requires every
        generated Strategic Nap to reach the NSF 85% efficiency bound (SOL
        deducted once), which Layer 2 deliberately does not gate on its
        strategic-nap track; this stricter admission constraint belongs to
        the planner only.
        """
        planned_hours = (end - start).total_seconds() / 3600.0
        if planned_hours <= 0.0:
            return False
        if planned_hours > NAP_MAX_HOURS + BOUNDARY_EPSILON_HOURS:
            return False
        if not self.inertia_buffer_clear(end):
            return False
        info = self._block_physiology(state, start, phase_track)
        sol_minutes = info['sol_minutes']
        natural = info['natural_hours']
        if sol_minutes > SOL_HARD_GATE_MINUTES:
            return False
        if sol_minutes >= EQ18_SOL_MINUTES and planned_hours < EQ18_MIN_PLAN_HOURS:
            return False
        available = max(0.0, planned_hours - sol_minutes / 60.0)
        realized = min(available, natural) if natural is not None else available
        efficiency = realized / planned_hours
        return efficiency >= SLEEP_EFFICIENCY_MIN

    def is_block_gate_feasible(self, state: Tuple[float, float], start: datetime,
                               end: datetime, phase_track: PhaseTrack,
                               role: str = MAIN_SLEEP_ROLE) -> bool:
        """Cheap Layer 1 mirror of the Layer 2 block validity rules."""
        if role == STRATEGIC_NAP_ROLE:
            return self.is_strategic_nap_feasible(state, start, end, phase_track)
        if role != MAIN_SLEEP_ROLE:
            return False
        planned_hours = (end - start).total_seconds() / 3600.0
        if planned_hours <= NAP_MAX_HOURS:
            return False
        info = self._block_physiology(state, start, phase_track)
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
        """Full main-sleep / nap gate screen using the plan's real phase track."""
        ordered = sorted(blocks, key=lambda block: block.start)
        if not ordered:
            return True
        nap_since_main = 0
        for block in ordered:
            if block.role == STRATEGIC_NAP_ROLE:
                nap_since_main += 1
                if nap_since_main > 1:
                    return False
            elif block.role == MAIN_SLEEP_ROLE:
                nap_since_main = 0
            else:
                return False
        for index, block in enumerate(ordered):
            if block.start < self.reference_time or block.end > self.end_time \
                    or block.end <= block.start:
                return False
            if self.window_containing(block) is None:
                return False
            if index and block.start < ordered[index - 1].end:
                return False
        track = self.phase_track_for(ordered, ordered[-1].end)
        state = self.initial_state
        cursor = self.reference_time
        for block in ordered:
            state = self.advance_awake(state, (block.start - cursor).total_seconds() / 3600.0)
            if not self.is_block_gate_feasible(state, block.start, block.end,
                                                track, role=block.role):
                return False
            state = self.advance_asleep(
                state, (block.end - block.start).total_seconds() / 3600.0)
            cursor = block.end
        return True

    def block_is_feasible_after(self, prior_blocks: Sequence[PlacedSleep],
                                block: PlacedSleep, phase_track: PhaseTrack) -> bool:
        """Check one block after unchanged prior blocks with its real phase track."""
        state = self.simulate_state_at(prior_blocks, block.start)
        return self.is_block_gate_feasible(state, block.start, block.end,
                                            phase_track, role=block.role)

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
