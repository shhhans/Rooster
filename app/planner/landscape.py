"""Step B stage 1: frozen SchedulingLandscape contracts and dual-view reprojection.

This module is deliberately side-by-side with the locked Layer 2 metrics and
the Step 2 event-search prototype:

- The frozen contract types (:class:`Band`, :class:`Attendance`,
  :class:`PhaseAt`, :class:`ChangeLimit`, :class:`SchedulingLandscape`) are
  compiled read-only value objects with strict runtime validation.
- :func:`reproject_dual_views` computes two independent views over an already
  evaluated candidate pool: the raw 3D objective frontier over the physically
  gate-passing set ``F`` and the intent 3D frontier over ``F`` intersected
  with the attendance conditions ``C``.  The raw view never reads preference
  bands; changing a landscape changes only the intent view's first dimension.
- Stage 1 enables ``bands`` and ``attendance`` only.  ``phase`` and ``change``
  are defined as contract types but are explicitly rejected by
  :func:`validate_landscape` and by the reprojection engine, never ignored.

No Layer 1/2 physics equations, validity gates, or ``app.planner.event_search``
internals are modified by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from typing import Any, Literal, Mapping, Sequence

from app.contracts.time import dt
from app.evaluation.constants import PVT_IMPAIRMENT_RT_MS, RT_RESTED_MS

__all__ = [
    'Band',
    'Attendance',
    'PhaseAt',
    'ChangeLimit',
    'SchedulingLandscape',
    'GeometryEvent',
    'LandscapeGeometry',
    'WakingSample',
    'CandidateObservation',
    'AttendanceEvaluation',
    'RelaxationSuggestion',
    'DualViewEntry',
    'DualViewReprojection',
    'MAX_BANDS',
    'validate_landscape',
    'geometry_from_kernel',
    'observation_from_event_candidate',
    'observations_from_event_search_pool',
    'observation_from_report',
    'reproject_dual_views',
    'reproject_event_search_pool',
]

MAX_BANDS = 16
_US_PER_MINUTE = 60_000_000
_US_PER_HOUR = 3_600_000_000
_DENSITY_PCTS = (0, 50, 100, 200)


# ---------------------------------------------------------------------------
# Strict runtime validation helpers
# ---------------------------------------------------------------------------
def _require_int(name: str, value: Any, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'{name} must be an integer')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
    return value


def _require_finite(name: str, value: Any, *, minimum: float | None = None,
                    maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f'{name} must be finite')
    if minimum is not None and number < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
    if maximum is not None and number > maximum:
        raise ValueError(f'{name} must be <= {maximum}')
    return number


def _require_nonempty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a non-empty string')
    return value


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f'{name} must be a boolean')
    return value


def _validate_interval_tuple(name: str, value: Any,
                             *, allow_empty: bool = True) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, tuple):
        raise ValueError(f'{name} must be a tuple of (start_us, end_us) pairs')
    if not allow_empty and not value:
        raise ValueError(f'{name} must not be empty')
    for index, item in enumerate(value):
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError(f'{name}[{index}] must be a (start_us, end_us) tuple')
        start, end = item
        _require_int(f'{name}[{index}].start_us', start)
        _require_int(f'{name}[{index}].end_us', end)
        if start < 0:
            raise ValueError(f'{name}[{index}].start_us must be >= 0')
        if end <= start:
            raise ValueError(f'{name}[{index}] must satisfy start_us < end_us')
    return value


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return tuple(merged)


def _clip_spans(spans: Sequence[tuple[int, int]], horizon_us: int
                ) -> tuple[tuple[int, int], ...]:
    clipped: list[tuple[int, int]] = []
    for start, end in spans:
        lo = max(0, int(start))
        hi = min(int(horizon_us), int(end))
        if hi > lo:
            clipped.append((lo, hi))
    return _merge_intervals(clipped)


def _overlap_us(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def _overlap_us_with_spans(span: tuple[int, int],
                           spans: Sequence[tuple[int, int]]) -> int:
    start, end = span
    total = 0
    for b_start, b_end in spans:
        if b_end <= start:
            continue
        if b_start >= end:
            break
        total += _overlap_us(start, end, b_start, b_end)
    return total


def _covered_by_spans(span: tuple[int, int],
                      spans: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Return the parts of ``span`` covered by sorted merged ``spans``."""
    start, end = span
    pieces: list[tuple[int, int]] = []
    for b_start, b_end in spans:
        if b_end <= start:
            continue
        if b_start >= end:
            break
        lo = max(start, b_start)
        hi = min(end, b_end)
        if hi > lo:
            pieces.append((lo, hi))
    return tuple(pieces)


def _subtract_spans_from_span(span: tuple[int, int],
                              cuts: Sequence[tuple[int, int]]
                              ) -> tuple[tuple[int, int], ...]:
    start, end = span
    remaining: list[tuple[int, int]] = []
    cursor = start
    for cut_start, cut_end in cuts:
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
    return tuple(remaining)


# ---------------------------------------------------------------------------
# Frozen contract types
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Band:
    """Half-open per-band density override over the planning horizon."""

    start_us: int
    end_us: int
    density_pct: Literal[0, 50, 100, 200]
    evidence_id: str

    def __post_init__(self) -> None:
        _require_int('Band.start_us', self.start_us, minimum=0)
        _require_int('Band.end_us', self.end_us)
        if self.end_us <= self.start_us:
            raise ValueError('Band requires start_us < end_us')
        if isinstance(self.density_pct, bool) or not isinstance(self.density_pct, int):
            raise ValueError('Band.density_pct must be one of 0, 50, 100, 200')
        if self.density_pct not in _DENSITY_PCTS:
            raise ValueError('Band.density_pct must be one of 0, 50, 100, 200')
        _require_nonempty_str('Band.evidence_id', self.evidence_id)


@dataclass(frozen=True)
class Attendance:
    """Maximum missed minutes allowed for one optional/flexible event."""

    event_id: str
    max_missed_min: int
    evidence_id: str

    def __post_init__(self) -> None:
        _require_nonempty_str('Attendance.event_id', self.event_id)
        _require_int('Attendance.max_missed_min', self.max_missed_min, minimum=0)
        _require_nonempty_str('Attendance.evidence_id', self.evidence_id)


@dataclass(frozen=True)
class PhaseAt:
    """Reserved contract type for a circadian phase checkpoint (stage 1: off)."""

    at_us: int
    low_min: int
    high_min: int
    evidence_id: str

    def __post_init__(self) -> None:
        _require_int('PhaseAt.at_us', self.at_us, minimum=0)
        _require_int('PhaseAt.low_min', self.low_min)
        _require_int('PhaseAt.high_min', self.high_min)
        if self.low_min > self.high_min:
            raise ValueError('PhaseAt requires low_min <= high_min')
        if self.high_min - self.low_min >= 1440:
            raise ValueError('PhaseAt width must be < 1440 minutes')
        _require_nonempty_str('PhaseAt.evidence_id', self.evidence_id)


@dataclass(frozen=True)
class ChangeLimit:
    """Reserved contract type for explicit change budget (stage 1: off)."""

    accepted_plan_id: str
    max_changed_min: int
    evidence_id: str

    def __post_init__(self) -> None:
        _require_nonempty_str('ChangeLimit.accepted_plan_id', self.accepted_plan_id)
        _require_int('ChangeLimit.max_changed_min', self.max_changed_min, minimum=0)
        _require_nonempty_str('ChangeLimit.evidence_id', self.evidence_id)


@dataclass(frozen=True)
class SchedulingLandscape:
    """Compiled read-only landscape contract (version 1)."""

    version: Literal[1]
    snapshot_id: str
    bands: tuple[Band, ...] = ()
    attendance: tuple[Attendance, ...] = ()
    phase: tuple[PhaseAt, ...] = ()
    change: ChangeLimit | None = None

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int) \
                or self.version != 1:
            raise ValueError('SchedulingLandscape.version must be the integer 1')
        _require_nonempty_str('SchedulingLandscape.snapshot_id', self.snapshot_id)
        if not isinstance(self.bands, tuple):
            raise ValueError('SchedulingLandscape.bands must be a tuple')
        if not isinstance(self.attendance, tuple):
            raise ValueError('SchedulingLandscape.attendance must be a tuple')
        if not isinstance(self.phase, tuple):
            raise ValueError('SchedulingLandscape.phase must be a tuple')
        if self.change is not None and not isinstance(self.change, ChangeLimit):
            raise ValueError('SchedulingLandscape.change must be a ChangeLimit or None')
        if len(self.bands) > MAX_BANDS:
            raise ValueError(f'SchedulingLandscape supports at most {MAX_BANDS} bands')
        for index, band in enumerate(self.bands):
            if not isinstance(band, Band):
                raise ValueError(f'SchedulingLandscape.bands[{index}] must be a Band')
        ordered_bands = sorted(self.bands, key=lambda band: (band.start_us, band.end_us))
        for previous, current in zip(ordered_bands, ordered_bands[1:]):
            if previous.end_us > current.start_us:
                raise ValueError(
                    f'overlapping bands are forbidden: '
                    f'[{previous.start_us}, {previous.end_us}) overlaps '
                    f'[{current.start_us}, {current.end_us})')
        object.__setattr__(self, 'bands', tuple(ordered_bands))
        seen_attendance: set[str] = set()
        for index, condition in enumerate(self.attendance):
            if not isinstance(condition, Attendance):
                raise ValueError(
                    f'SchedulingLandscape.attendance[{index}] must be an Attendance')
            if condition.event_id in seen_attendance:
                raise ValueError(
                    f'duplicate attendance condition for event {condition.event_id!r}')
            seen_attendance.add(condition.event_id)
        for index, checkpoint in enumerate(self.phase):
            if not isinstance(checkpoint, PhaseAt):
                raise ValueError(f'SchedulingLandscape.phase[{index}] must be a PhaseAt')


# ---------------------------------------------------------------------------
# Evaluation geometry (relative microseconds from the reference time)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GeometryEvent:
    """One snapshot event projected into horizon-relative microseconds."""

    event_id: str
    kind: str
    locked: bool
    start_us: int
    end_us: int

    def __post_init__(self) -> None:
        _require_nonempty_str('GeometryEvent.event_id', self.event_id)
        _require_nonempty_str('GeometryEvent.kind', self.kind)
        _require_bool('GeometryEvent.locked', self.locked)
        _require_int('GeometryEvent.start_us', self.start_us)
        _require_int('GeometryEvent.end_us', self.end_us)
        if self.end_us <= self.start_us:
            raise ValueError('GeometryEvent requires start_us < end_us')

    @property
    def duration_us(self) -> int:
        return self.end_us - self.start_us


@dataclass(frozen=True)
class LandscapeGeometry:
    """Read-only planning geometry needed to validate and reproject a landscape."""

    horizon_us: int
    daytime_spans_us: tuple[tuple[int, int], ...] = ()
    duty_spans_us: tuple[tuple[int, int], ...] = ()
    fixed_spans_us: tuple[tuple[int, int], ...] = ()
    events: tuple[GeometryEvent, ...] = ()
    snapshot_id: str = ''

    def __post_init__(self) -> None:
        _require_int('LandscapeGeometry.horizon_us', self.horizon_us, minimum=1)
        if not isinstance(self.snapshot_id, str):
            raise ValueError('LandscapeGeometry.snapshot_id must be a string')
        for name, spans in (
                ('daytime_spans_us', self.daytime_spans_us),
                ('duty_spans_us', self.duty_spans_us),
                ('fixed_spans_us', self.fixed_spans_us)):
            _validate_interval_tuple(name, spans)
            for index, (start, end) in enumerate(spans):
                if end > self.horizon_us:
                    raise ValueError(
                        f'{name}[{index}] exceeds horizon_us {self.horizon_us}')
            object.__setattr__(self, name, _merge_intervals(spans))
        if not isinstance(self.events, tuple):
            raise ValueError('LandscapeGeometry.events must be a tuple')
        seen: set[str] = set()
        for index, event in enumerate(self.events):
            if not isinstance(event, GeometryEvent):
                raise ValueError(f'LandscapeGeometry.events[{index}] must be a GeometryEvent')
            if event.event_id in seen:
                raise ValueError(f'duplicate GeometryEvent id {event.event_id!r}')
            seen.add(event.event_id)


def _to_us(instant: datetime, origin: datetime) -> int:
    delta = instant - origin
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def geometry_from_kernel(kernel: Any) -> LandscapeGeometry:
    """Build the read-only geometry from a constructed :class:`FastKernel`."""
    horizon_us = int(kernel.horizon_us)
    events: list[GeometryEvent] = []
    for raw in getattr(kernel, 'events', ()):
        event_id = raw.get('id')
        kind = raw.get('kind')
        if not isinstance(event_id, str) or not event_id:
            event_id = f'event-{len(events)}'
        if not isinstance(kind, str) or not kind:
            kind = 'unknown'
        start_us = _to_us(dt(raw['start_utc']), kernel.t0)
        end_us = _to_us(dt(raw['end_utc']), kernel.t0)
        if end_us <= start_us:
            raise ValueError(f'event {event_id!r} has non-positive duration')
        locked = bool(raw.get('locked', True))
        events.append(GeometryEvent(
            event_id=event_id, kind=kind, locked=locked,
            start_us=start_us, end_us=end_us))
    snapshot_id = ''
    normalized = getattr(kernel, 'norm_snapshot', {}) or {}
    if isinstance(normalized, Mapping) and isinstance(normalized.get('snapshot_id'), str):
        snapshot_id = normalized['snapshot_id']
    return LandscapeGeometry(
        horizon_us=horizon_us,
        daytime_spans_us=_clip_spans(
            ((int(a), int(b)) for a, b in kernel.daytime_us), horizon_us),
        duty_spans_us=_clip_spans(
            ((int(a), int(b)) for a, b in kernel.duty_us), horizon_us),
        fixed_spans_us=_clip_spans(
            ((int(a), int(b)) for a, b in kernel.fixed_us), horizon_us),
        events=tuple(events),
        snapshot_id=snapshot_id,
    )


# ---------------------------------------------------------------------------
# Landscape validation
# ---------------------------------------------------------------------------
def validate_landscape(landscape: SchedulingLandscape,
                       geometry: LandscapeGeometry) -> SchedulingLandscape:
    """Strictly validate a landscape against compiled geometry.

    Stage 1 explicitly rejects ``phase`` / ``change`` when enabled.  Bands are
    checked against ``horizon_us``.  Attendance conditions must reference a
    known flexible Commitment and may not exceed the exact event duration.
    """
    if not isinstance(landscape, SchedulingLandscape):
        raise TypeError('landscape must be a SchedulingLandscape')
    if not isinstance(geometry, LandscapeGeometry):
        raise TypeError('geometry must be a LandscapeGeometry')
    if landscape.phase:
        raise NotImplementedError(
            'SchedulingLandscape phase conditions are not supported in stage 1')
    if landscape.change is not None:
        raise NotImplementedError(
            'SchedulingLandscape change limits are not supported in stage 1')
    if geometry.snapshot_id and landscape.snapshot_id != geometry.snapshot_id:
        raise ValueError(
            f'landscape snapshot_id {landscape.snapshot_id!r} does not match '
            f'geometry snapshot_id {geometry.snapshot_id!r}')
    for band in landscape.bands:
        if band.end_us > geometry.horizon_us:
            raise ValueError(
                f'Band [{band.start_us}, {band.end_us}) exceeds horizon_us '
                f'{geometry.horizon_us}')
    events_by_id = {event.event_id: event for event in geometry.events}
    for condition in landscape.attendance:
        event = events_by_id.get(condition.event_id)
        if event is None:
            raise ValueError(
                f'Attendance references unknown event {condition.event_id!r}')
        if event.kind != 'commitment' or event.locked is not False:
            raise ValueError(
                f'Attendance may only reference a known optional/flexible '
                f'event; {condition.event_id!r} is fixed/locked ({event.kind})')
        max_missed_us = condition.max_missed_min * _US_PER_MINUTE
        if max_missed_us > event.duration_us:
            raise ValueError(
                f'Attendance.max_missed_min {condition.max_missed_min} exceeds '
                f'event {condition.event_id!r} duration '
                f'{event.duration_us / _US_PER_MINUTE:g} min')
    return landscape


# ---------------------------------------------------------------------------
# Candidate observations and adapters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WakingSample:
    """One retained off-duty awake sample interval with its effective RT."""

    start_us: int
    end_us: int
    rt_ms: float

    def __post_init__(self) -> None:
        _require_int('WakingSample.start_us', self.start_us, minimum=0)
        _require_int('WakingSample.end_us', self.end_us)
        if self.end_us <= self.start_us:
            raise ValueError('WakingSample requires start_us < end_us')
        _require_finite('WakingSample.rt_ms', self.rt_ms, minimum=0.0)
        object.__setattr__(self, 'rt_ms', float(self.rt_ms))

    @property
    def preference_weight(self) -> float:
        """``q_i``: the same clipped RT quality weight used by ``W_eff``."""
        value = (PVT_IMPAIRMENT_RT_MS - self.rt_ms) / (
            PVT_IMPAIRMENT_RT_MS - RT_RESTED_MS)
        return min(1.0, max(0.0, value))


@dataclass(frozen=True)
class CandidateObservation:
    """Raw outcome record and retained awake samples of one evaluated plan."""

    candidate_id: str
    plan: tuple[tuple[int, int], ...]
    gate_passed: bool
    w_eff: float
    exceedance_hours: float
    reserve_score_end: float
    samples: tuple[WakingSample, ...] = ()
    source: str = ''

    def __post_init__(self) -> None:
        _require_nonempty_str('CandidateObservation.candidate_id', self.candidate_id)
        _validate_interval_tuple('CandidateObservation.plan', self.plan)
        previous_end: int | None = None
        for index, (start, end) in enumerate(self.plan):
            if previous_end is not None and start < previous_end:
                raise ValueError('CandidateObservation.plan blocks must not overlap')
            previous_end = end
        _require_bool('CandidateObservation.gate_passed', self.gate_passed)
        _require_finite('CandidateObservation.w_eff', self.w_eff, minimum=0.0)
        _require_finite('CandidateObservation.exceedance_hours',
                        self.exceedance_hours, minimum=0.0)
        _require_finite('CandidateObservation.reserve_score_end',
                        self.reserve_score_end, minimum=0.0, maximum=100.0)
        if not isinstance(self.samples, tuple):
            raise ValueError('CandidateObservation.samples must be a tuple')
        if not isinstance(self.source, str):
            raise ValueError('CandidateObservation.source must be a string')
        previous_sample_end: int | None = None
        for index, sample in enumerate(self.samples):
            if not isinstance(sample, WakingSample):
                raise ValueError(
                    f'CandidateObservation.samples[{index}] must be a WakingSample')
            if previous_sample_end is not None and sample.start_us < previous_sample_end:
                raise ValueError(
                    'CandidateObservation.samples must be sorted and non-overlapping')
            previous_sample_end = sample.end_us
        object.__setattr__(self, 'w_eff', float(self.w_eff))
        object.__setattr__(self, 'exceedance_hours', float(self.exceedance_hours))
        object.__setattr__(self, 'reserve_score_end', float(self.reserve_score_end))

    @property
    def raw_objective(self) -> tuple[float, float, float]:
        return (self.w_eff, -self.exceedance_hours, self.reserve_score_end)


def _samples_from_arrays(starts: Sequence[Any], ends: Sequence[Any],
                         rts: Sequence[Any]) -> tuple[WakingSample, ...]:
    if not (len(starts) == len(ends) == len(rts)):
        raise ValueError('fast evaluation sample arrays have mismatched lengths')
    return tuple(WakingSample(
        start_us=int(start), end_us=int(end), rt_ms=float(rt))
        for start, end, rt in zip(starts, ends, rts))


def observation_from_event_candidate(
    kernel: Any,
    candidate: Any,
    *,
    candidate_id: str | None = None,
) -> CandidateObservation:
    """Adapt one gate-passing event-search candidate using a FastKernel."""
    blocks = [dict(block) for block in candidate.blocks]
    evaluation = kernel.evaluate(blocks)
    if not evaluation.gate_passed:
        raise ValueError('event candidate does not pass the fast gate on re-evaluation')
    metrics = candidate.metrics
    plan = tuple((int(start), int(end)) for start, end in candidate.signature)
    if candidate_id is None:
        candidate_id = 'plan:' + ';'.join(f'{a}-{b}' for a, b in plan)
    return CandidateObservation(
        candidate_id=candidate_id,
        plan=plan,
        gate_passed=True,
        w_eff=float(metrics.w_eff),
        exceedance_hours=float(metrics.exceedance_hours),
        reserve_score_end=float(metrics.reserve_score_end),
        samples=_samples_from_arrays(
            evaluation.sample_starts_us, evaluation.sample_ends_us,
            evaluation.sample_rt_ms),
        source=str(getattr(candidate, 'source', '')),
    )


def observations_from_event_search_pool(
    kernel: Any,
    pool: Any,
    *,
    candidate_limit: int | None = None,
) -> tuple[CandidateObservation, ...]:
    """Adapt every candidate in an event-search valid pool deterministically."""
    candidates = list(pool)
    if candidate_limit is not None:
        if isinstance(candidate_limit, bool) or not isinstance(candidate_limit, int) \
                or candidate_limit < 0:
            raise ValueError('candidate_limit must be a nonnegative integer')
        candidates = candidates[:candidate_limit]
    observations = []
    for candidate in candidates:
        observations.append(observation_from_event_candidate(
            kernel, candidate,
            candidate_id='plan:' + ';'.join(
                f'{int(a)}-{int(b)}' for a, b in candidate.signature)))
    return tuple(sorted(observations, key=lambda item: (
        item.plan, item.candidate_id)))


def observation_from_report(
    report: Any,
    *,
    candidate_id: str,
    blocks: Sequence[Mapping[str, Any]],
    reference_time_utc: str | datetime,
) -> CandidateObservation:
    """Adapt an authoritative Layer 2 ``SleepPlanReport`` / plan view."""
    t0 = reference_time_utc if isinstance(reference_time_utc, datetime) \
        else dt(reference_time_utc)
    plan_spans: list[tuple[int, int]] = []
    for block in blocks:
        start_us = _to_us(dt(block['start_utc']), t0)
        end_us = _to_us(dt(block['end_utc']), t0)
        plan_spans.append((start_us, end_us))
    plan = tuple(sorted(plan_spans))
    quality = report.waking_quality
    samples = tuple(
        WakingSample(
            start_us=_to_us(dt(sample.start_utc), t0),
            end_us=_to_us(dt(sample.end_utc), t0),
            rt_ms=float(sample.rt_ms))
        for sample in quality.awake_rt_samples)
    samples = tuple(sorted(samples, key=lambda sample: (sample.start_us, sample.end_us)))
    reserve_scores = report.recovery_curve.reserve_score
    if not reserve_scores:
        raise ValueError('Layer 2 report has an empty ReserveScore curve')
    return CandidateObservation(
        candidate_id=candidate_id,
        plan=plan,
        gate_passed=bool(report.validity_gate.passed is True),
        w_eff=float(quality.w_eff),
        exceedance_hours=float(quality.supra_exceedance_hours),
        reserve_score_end=float(reserve_scores[-1]),
        samples=samples,
        source='layer2-report',
    )


# ---------------------------------------------------------------------------
# Reprojection outputs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AttendanceEvaluation:
    event_id: str
    missed_us: int
    max_missed_us: int
    excess_us: int
    satisfied: bool

    @property
    def missed_minutes(self) -> float:
        return self.missed_us / _US_PER_MINUTE

    @property
    def excess_minutes(self) -> float:
        return self.excess_us / _US_PER_MINUTE


@dataclass(frozen=True)
class RelaxationSuggestion:
    candidate_id: str
    plan: tuple[tuple[int, int], ...]
    excess_us: tuple[int, ...]
    excess_minutes: tuple[float, ...]
    required_max_missed_min: tuple[int, ...]


@dataclass(frozen=True)
class DualViewEntry:
    candidate_id: str
    plan: tuple[tuple[int, int], ...]
    gate_passed: bool
    raw_objective: tuple[float, float, float] | None
    intent_objective: tuple[float, float, float] | None
    attendance: tuple[AttendanceEvaluation, ...]
    satisfies_attendance: bool
    intent_eligible: bool
    in_raw_frontier: bool
    in_intent_frontier: bool


@dataclass(frozen=True)
class DualViewReprojection:
    raw_frontier_ids: tuple[str, ...]
    intent_frontier_ids: tuple[str, ...]
    raw_frontier: tuple[CandidateObservation, ...]
    intent_frontier: tuple[CandidateObservation, ...]
    entries: tuple[DualViewEntry, ...]
    physically_valid_ids: tuple[str, ...]
    intent_eligible_ids: tuple[str, ...]
    condition_count: int
    first_dimension_disabled: bool
    zero_opportunity_window: bool
    warnings: tuple[str, ...]
    relaxation_suggestions: tuple[RelaxationSuggestion, ...]
    intent_failure_reason: str | None


# ---------------------------------------------------------------------------
# Dual-view reprojection engine
# ---------------------------------------------------------------------------
def _effective_density_hours_for_sample(
    sample: WakingSample,
    bands: Sequence[Band],
    daytime_spans: Sequence[tuple[int, int]],
) -> float:
    """Integral of effective density over one retained sample interval."""
    start, end = sample.start_us, sample.end_us
    covered: list[tuple[int, int]] = []
    total_us_weighted = 0.0
    for band in bands:
        if band.end_us <= start:
            continue
        if band.start_us >= end:
            break
        intersect = (max(start, band.start_us), min(end, band.end_us))
        if intersect[1] > intersect[0] and band.density_pct != 0:
            total_us_weighted += (
                (intersect[1] - intersect[0]) * (band.density_pct / 100.0))
        covered.append(intersect)
    remaining = _subtract_spans_from_span((start, end), covered)
    for piece in remaining:
        default_us = _overlap_us_with_spans(piece, daytime_spans)
        if default_us:
            total_us_weighted += float(default_us)
    return total_us_weighted / _US_PER_HOUR


def _preference_weighted_hours(
    observation: CandidateObservation,
    bands: Sequence[Band],
    daytime_spans: Sequence[tuple[int, int]],
) -> float:
    if not bands:
        # Empty landscape: preserve the kernel's W_eff bit-for-bit.
        return observation.w_eff
    total = 0.0
    for sample in observation.samples:
        density_hours = _effective_density_hours_for_sample(
            sample, bands, daytime_spans)
        total += sample.preference_weight * density_hours
    return total


def _total_opportunity_hours(
    horizon_us: int,
    bands: Sequence[Band],
    daytime_spans: Sequence[tuple[int, int]],
) -> float:
    """Plan-independent integrated effective density over the full horizon."""
    if not bands:
        return sum((end - start)
                   for start, end in daytime_spans) / _US_PER_HOUR
    total_us_weighted = 0.0
    cursor = 0
    covered: list[tuple[int, int]] = []
    for band in bands:
        if band.start_us > cursor:
            uncovered = (cursor, min(band.start_us, horizon_us))
            total_us_weighted += float(_overlap_us_with_spans(
                uncovered, daytime_spans))
        total_us_weighted += (
            (band.end_us - band.start_us) * (band.density_pct / 100.0))
        covered.append((band.start_us, band.end_us))
        cursor = max(cursor, band.end_us)
    if cursor < horizon_us:
        total_us_weighted += float(_overlap_us_with_spans(
            (cursor, horizon_us), daytime_spans))
    return total_us_weighted / _US_PER_HOUR


def _dominates_enabled(a: Sequence[float], b: Sequence[float],
                       enabled_indices: Sequence[int]) -> bool:
    return (all(a[index] >= b[index] for index in enabled_indices)
            and any(a[index] > b[index] for index in enabled_indices))


def _frontier_indices(objectives: Sequence[Sequence[float]],
                      enabled_indices: Sequence[int]) -> list[int]:
    frontier: list[int] = []
    for index, vector in enumerate(objectives):
        dominated = False
        for other_index, other in enumerate(objectives):
            if other_index == index:
                continue
            if _dominates_enabled(other, vector, enabled_indices):
                dominated = True
                break
        if not dominated:
            frontier.append(index)
    return frontier


def _attend_missed_us(
    plan: Sequence[tuple[int, int]],
    event: GeometryEvent,
    duty_spans: Sequence[tuple[int, int]],
    fixed_spans: Sequence[tuple[int, int]],
) -> int:
    event_span = (max(0, event.start_us), event.end_us)
    if event_span[1] <= event_span[0]:
        return 0
    missed_parts: list[tuple[int, int]] = []
    missed_parts.extend(_covered_by_spans(event_span, plan))
    missed_parts.extend(_covered_by_spans(event_span, duty_spans))
    missed_parts.extend(_covered_by_spans(event_span, fixed_spans))
    return sum(end - start for start, end in _merge_intervals(missed_parts))


def _evaluate_attendance(
    landscape: SchedulingLandscape,
    geometry: LandscapeGeometry,
    plan: Sequence[tuple[int, int]],
) -> tuple[AttendanceEvaluation, ...]:
    events_by_id = {event.event_id: event for event in geometry.events}
    evaluations = []
    for condition in landscape.attendance:
        event = events_by_id[condition.event_id]
        missed_us = _attend_missed_us(
            plan, event, geometry.duty_spans_us, geometry.fixed_spans_us)
        max_missed_us = condition.max_missed_min * _US_PER_MINUTE
        excess_us = max(0, missed_us - max_missed_us)
        evaluations.append(AttendanceEvaluation(
            event_id=condition.event_id,
            missed_us=missed_us,
            max_missed_us=max_missed_us,
            excess_us=excess_us,
            satisfied=excess_us == 0,
        ))
    return tuple(evaluations)


def _relaxation_suggestions(
    eligible: Sequence[tuple[int, CandidateObservation]],
    attendance_by_index: Mapping[int, tuple[AttendanceEvaluation, ...]],
) -> tuple[RelaxationSuggestion, ...]:
    if not eligible:
        return ()
    vectors = [
        tuple(evaluation.excess_us for evaluation in attendance_by_index[index])
        for index, _ in eligible
    ]
    non_dominated: list[int] = []
    for local_index, vector in enumerate(vectors):
        dominated = False
        for other_index, other in enumerate(vectors):
            if other_index == local_index:
                continue
            if (all(other[d] <= vector[d] for d in range(len(vector)))
                    and any(other[d] < vector[d] for d in range(len(vector)))):
                dominated = True
                break
        if not dominated:
            non_dominated.append(local_index)
    suggestions = []
    for local_index in non_dominated:
        index, observation = eligible[local_index]
        evaluations = attendance_by_index[index]
        excess_us = tuple(evaluation.excess_us for evaluation in evaluations)
        suggestions.append(RelaxationSuggestion(
            candidate_id=observation.candidate_id,
            plan=observation.plan,
            excess_us=excess_us,
            excess_minutes=tuple(
                evaluation.excess_minutes for evaluation in evaluations),
            required_max_missed_min=tuple(
                int(math.ceil(evaluation.missed_us / _US_PER_MINUTE))
                for evaluation in evaluations),
        ))
    suggestions.sort(key=lambda item: (item.plan, item.candidate_id))
    return tuple(suggestions)


def reproject_dual_views(
    candidates: Sequence[CandidateObservation],
    landscape: SchedulingLandscape,
    geometry: LandscapeGeometry,
) -> DualViewReprojection:
    """Compute independent raw and intent 3D frontiers over one evaluated pool."""
    validate_landscape(landscape, geometry)
    if not isinstance(geometry, LandscapeGeometry):
        raise TypeError('geometry must be a LandscapeGeometry')
    observations = tuple(candidates)
    seen_ids: set[str] = set()
    for observation in observations:
        if not isinstance(observation, CandidateObservation):
            raise TypeError('candidates must be CandidateObservation records')
        if observation.candidate_id in seen_ids:
            raise ValueError(
                f'duplicate candidate_id {observation.candidate_id!r}')
        seen_ids.add(observation.candidate_id)
        for index, (start, end) in enumerate(observation.plan):
            if start < 0 or end > geometry.horizon_us:
                raise ValueError(
                    f'candidate {observation.candidate_id!r} plan[{index}] '
                    f'lies outside the planning horizon')
        for index, sample in enumerate(observation.samples):
            if sample.start_us < 0 or sample.end_us > geometry.horizon_us:
                raise ValueError(
                    f'candidate {observation.candidate_id!r} sample[{index}] '
                    f'lies outside the planning horizon')

    zero_opportunity = _total_opportunity_hours(
        geometry.horizon_us, landscape.bands, geometry.daytime_spans_us) <= 0.0

    attendance_by_index: dict[int, tuple[AttendanceEvaluation, ...]] = {}
    raw_objectives: dict[int, tuple[float, float, float]] = {}
    intent_objectives: dict[int, tuple[float, float, float]] = {}
    physically_valid: list[int] = []
    intent_eligible: list[int] = []
    for index, observation in enumerate(observations):
        attendance = _evaluate_attendance(landscape, geometry, observation.plan)
        attendance_by_index[index] = attendance
        if not observation.gate_passed:
            continue
        physically_valid.append(index)
        raw_objectives[index] = observation.raw_objective
        weighted = _preference_weighted_hours(
            observation, landscape.bands, geometry.daytime_spans_us)
        intent_objectives[index] = (
            weighted, -observation.exceedance_hours, observation.reserve_score_end)
        if all(evaluation.satisfied for evaluation in attendance):
            intent_eligible.append(index)

    raw_frontier_indices = _frontier_indices(
        [raw_objectives[index] for index in physically_valid], (0, 1, 2))
    raw_frontier_members = {
        physically_valid[local] for local in raw_frontier_indices}

    warnings: list[str] = []
    first_dimension_disabled = zero_opportunity
    if zero_opportunity:
        warnings.append(
            'preference-weighted waking hours dimension disabled: '
            'zero opportunity window across the planning horizon')
    elif intent_eligible and all(
            intent_objectives[index][0] <= 0.0 for index in intent_eligible):
        first_dimension_disabled = True
        warnings.append(
            'preference-weighted waking hours dimension disabled: '
            'all intent-eligible candidates have zero weighted waking hours')

    if intent_eligible:
        enabled_indices = (1, 2) if first_dimension_disabled else (0, 1, 2)
        intent_frontier_indices = _frontier_indices(
            [intent_objectives[index] for index in intent_eligible],
            enabled_indices)
        intent_frontier_members = {
            intent_eligible[local] for local in intent_frontier_indices}
    else:
        intent_frontier_members = set()

    if not physically_valid:
        failure_reason = 'no_physically_valid_candidates'
    elif not intent_eligible:
        failure_reason = 'no_attendance_satisfying_physically_valid_candidates'
    else:
        failure_reason = None

    eligible_pairs = [(index, observations[index])
                      for index in physically_valid]
    relaxation = ()
    if not intent_eligible:
        relaxation = _relaxation_suggestions(
            eligible_pairs, attendance_by_index)

    entries = []
    for index, observation in enumerate(observations):
        gate = observation.gate_passed
        entries.append(DualViewEntry(
            candidate_id=observation.candidate_id,
            plan=observation.plan,
            gate_passed=gate,
            raw_objective=raw_objectives.get(index),
            intent_objective=intent_objectives.get(index),
            attendance=attendance_by_index[index],
            satisfies_attendance=all(
                evaluation.satisfied for evaluation in attendance_by_index[index]),
            intent_eligible=index in intent_eligible,
            in_raw_frontier=index in raw_frontier_members,
            in_intent_frontier=index in intent_frontier_members,
        ))

    def ordered_frontier(members: set[int]) -> tuple[CandidateObservation, ...]:
        return tuple(observations[index] for index in sorted(
            members,
            key=lambda item: (observations[item].plan,
                              observations[item].candidate_id)))

    raw_frontier = ordered_frontier(raw_frontier_members)
    intent_frontier = ordered_frontier(intent_frontier_members)
    return DualViewReprojection(
        raw_frontier_ids=tuple(item.candidate_id for item in raw_frontier),
        intent_frontier_ids=tuple(item.candidate_id for item in intent_frontier),
        raw_frontier=raw_frontier,
        intent_frontier=intent_frontier,
        entries=tuple(entries),
        physically_valid_ids=tuple(
            observations[index].candidate_id for index in physically_valid),
        intent_eligible_ids=tuple(
            observations[index].candidate_id for index in intent_eligible),
        condition_count=len(landscape.attendance),
        first_dimension_disabled=first_dimension_disabled,
        zero_opportunity_window=zero_opportunity,
        warnings=tuple(warnings),
        relaxation_suggestions=relaxation,
        intent_failure_reason=failure_reason,
    )


def reproject_event_search_pool(
    kernel: Any,
    pool: Any,
    landscape: SchedulingLandscape,
    *,
    candidate_limit: int | None = None,
) -> DualViewReprojection:
    """Convenience entry point for an event-search valid pool + FastKernel."""
    geometry = geometry_from_kernel(kernel)
    observations = observations_from_event_search_pool(
        kernel, pool, candidate_limit=candidate_limit)
    return reproject_dual_views(observations, landscape, geometry)
