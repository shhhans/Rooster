"""Experimental deterministic multi-start event search on the exact 6D kernel.

This is the Step 2 prototype on top of :mod:`app.planner.fast_kernel`: every
candidate sleep plan is evaluated directly by the pure-numeric 6D minute
kernel (``FastKernel.evaluate``), so the search sees the same ``W_eff``,
``>340 ms`` exceedance, endpoint ``ReserveScore``, ``CPD`` and Strict Validity
Gate as ``evaluate_sleep_plan(..., enable_sleep_inertia=True)``.

The search is deliberately simple and fully deterministic (zero RNG, no
random seed and no wall-clock cutoff):

- deterministic multi-start initialization builds local-hour aligned plans
  from the scenario's free spans and profile; optional externally supplied
  plans (for example the baseline plan) can be added as extra starts;
- deterministic neighborhood operators cover all four event families:
  ``shift``, ``resize``, ``insert_delete`` and ``split_merge``;
- every gate-passing candidate enters a strict 4D Pareto archive over the
  oriented vector ``(W_eff, -supra_exceedance_hours, reserve_score_end,
  -cpd_mean_hours)`` (all maximized, matching ``rooster_eval`` directions);
- budget is a fixed maximum number of kernel evaluations per scenario and the
  result records evaluations, gate-passing candidates and elapsed time.

Optional gap-closure switches (all default off, preserving the original
prototype exactly) add free-window anchored seeds in the adjacent duty's
local timezone, large-step boundary re-anchor/window-fill neighbors,
Eq 17 spontaneous-duration feasibility projection, and a per-parent proposal
cap so the fixed budget can perform more deterministic refinement rounds.

This module is experimental and not wired into the production planner or
``rooster_eval`` arms.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
import math
import time
from typing import Callable, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

from app.contracts.time import dt, stamp
from app.evaluation.constants import NAP_MAX_HOURS

from .fast_kernel import FastKernel
from .landscape import (
    SchedulingLandscape,
    geometry_from_kernel,
    intent_objective_for_evaluation,
    validate_landscape,
)
from .pareto import (EVENT_SEARCH_LEGACY_4D_POLICY, RawMetrics, dominates,
                     min_max_normalize, project_raw_metrics, raw_metrics_to_dict,
                     utopia_distance)

__all__ = [
    'EventCandidate',
    'EventSearchConfig',
    'EventSearchMetrics',
    'EventSearchResult',
    'ParetoArchive',
    'run_event_search',
]

_US_PER_MINUTE = 60_000_000
_US_PER_HOUR = 3_600_000_000
_MIN_BLOCK_US = 15 * _US_PER_MINUTE
#: Extended recovery main-sleep cap as a multiple of the profile sleep need.
_RECOVERY_SLEEP_FACTOR = 1.75
_OBJECTIVE_DIMENSIONS = 4

#: Deterministic local-hour seed templates: ``(local start hour, duration h)``.
_SEED_TEMPLATES = (
    (19.0, 8.0),
    (20.0, 8.0),
    (21.0, 8.0),
    (23.0, 8.0),
)


@dataclass(frozen=True)
class EventSearchMetrics(RawMetrics):
    """Full fast-kernel metrics plus the legacy 4D archive orientation.

    The legacy ``objective`` tuple ``(w_eff, -exceedance_hours,
    reserve_score_end, -cpd_mean_hours)`` is kept unchanged for existing
    archive/search contracts. The remaining ``RawMetrics`` fields retain the
    individual severe-fatigue exceedance/AUC, endpoint reserve/d_bar, habit
    deviation, flexible commitment overlap and per-day CPD components so the
    pipeline can project them under either policy and re-evaluate the valid
    pool authoritatively.
    """

    @property
    def objective(self) -> tuple[float, float, float, float]:
        """Legacy 4D event-search orientation (higher is better)."""
        return project_raw_metrics(self, EVENT_SEARCH_LEGACY_4D_POLICY)

    def to_dict(self) -> dict:
        payload = {
            'w_eff': self.w_eff,
            'supra_exceedance_hours': self.exceedance_hours,
            'reserve_score_end': self.reserve_score_end,
            'cpd_mean_hours': self.cpd_mean_hours,
        }
        extended = raw_metrics_to_dict(self)
        for key, value in extended.items():
            if key not in payload:
                payload[key] = value
        return payload


@dataclass(frozen=True)
class EventCandidate:
    """One gate-passing candidate plan and its deterministic identity."""

    plan: tuple[tuple[int, int], ...]
    blocks: tuple[dict, ...]
    metrics: EventSearchMetrics
    source: str
    #: Landscape intent first dimension when a landscape guided the search.
    intent_waking_hours: float | None = None

    @property
    def signature(self) -> tuple[tuple[int, int], ...]:
        return self.plan

    @property
    def objective(self) -> tuple[float, float, float, float]:
        return self.metrics.objective

    @property
    def intent_objective(self) -> tuple[float, float, float]:
        weighted = (self.metrics.w_eff if self.intent_waking_hours is None
                    else self.intent_waking_hours)
        return (float(weighted), -float(self.metrics.exceedance_hours),
                float(self.metrics.reserve_score_end))


@dataclass(frozen=True)
class EventSearchConfig:
    """Budget and deterministic operator parameters for one scenario."""

    max_evaluations: int = 240
    shift_minutes: tuple[float, ...] = (-15.0, 15.0, -30.0, 30.0, -60.0, 60.0)
    resize_minutes: tuple[float, ...] = (-30.0, -15.0, 15.0, 30.0, -60.0, 60.0)
    split_gap_minutes: tuple[float, ...] = (30.0, 60.0)
    merge_gap_minutes: float = 120.0
    parents_per_round: int = 2
    max_blocks: int = 8
    nap_minutes: tuple[float, ...] = (30.0, 40.0)
    #: Single-track sleep buffer is 0 min; kept configurable for legacy callers.
    post_nap_buffer_minutes: float = 0.0
    #: Experimental gap-closure switches (all default off for backward
    #: compatibility). ``window_anchored_seeds`` adds deterministic seeds that
    #: anchor main sleep at free-window boundaries using the adjacent duty's
    #: local timezone; ``window_reanchor_moves`` adds large-step boundary /
    #: window-fill neighbors; ``max_proposals_per_parent`` (0 = unlimited)
    #: bounds each expanded parent's proposal list so the fixed budget can
    #: perform more search rounds instead of one very wide expansion.
    window_anchored_seeds: bool = False
    window_reanchor_moves: bool = False
    max_proposals_per_parent: int = 0
    #: Deterministic feasibility projection: when a candidate fails only the
    #: Eq 17 planned-vs-spontaneous duration rule, clip each offending block to
    #: its reported spontaneous duration and re-evaluate it in budget.
    clip_to_spontaneous: bool = False
    #: Stage B2 reserved deterministic budgets (all default 0 = legacy path).
    #: ``cold_reserved_evaluations == 0`` derives the cold share from the
    #: remaining total after the hot/repair reservations. Unused reservations
    #: reflow in the fixed order ``cold -> hot_neighborhood -> repair``.
    cold_reserved_evaluations: int = 0
    hot_neighborhood_reserved_evaluations: int = 0
    repair_reserved_evaluations: int = 0
    max_warm_seeds: int = 8
    max_invalid_repair_proposals: int = 64

    def __post_init__(self):
        if self.max_proposals_per_parent < 0:
            raise ValueError('max_proposals_per_parent must be nonnegative')
        for name in ('cold_reserved_evaluations',
                     'hot_neighborhood_reserved_evaluations',
                     'repair_reserved_evaluations',
                     'max_warm_seeds',
                     'max_invalid_repair_proposals'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if (self.cold_reserved_evaluations
                + self.hot_neighborhood_reserved_evaluations
                + self.repair_reserved_evaluations > self.max_evaluations):
            raise ValueError('reserved evaluations must not exceed max_evaluations')
        if self.max_evaluations < 1:
            raise ValueError('max_evaluations must be at least 1')
        if self.parents_per_round < 1:
            raise ValueError('parents_per_round must be at least 1')
        if self.max_blocks < 1:
            raise ValueError('max_blocks must be at least 1')
        if self.merge_gap_minutes < 0:
            raise ValueError('merge_gap_minutes must be nonnegative')
        if self.post_nap_buffer_minutes < 0:
            raise ValueError('post_nap_buffer_minutes must be nonnegative')


@dataclass(frozen=True)
class _EvaluationRecord:
    signature: tuple[tuple[int, int], ...]
    gate_passed: bool
    failure_codes: tuple[str, ...]
    metrics: EventSearchMetrics | None
    blocks: tuple[dict, ...]
    source: str
    intent_objective: tuple[float, float, float] | None = None

    @property
    def objective(self) -> tuple[float, float, float, float] | None:
        return None if self.metrics is None else self.metrics.objective


@dataclass(frozen=True)
class EventSearchResult:
    """Deterministic search output plus accounting for one scenario."""

    frontier: tuple[EventCandidate, ...]
    balanced: EventCandidate | None
    policy_picks: dict[str, EventCandidate | None]
    evaluations: int
    gate_passing_evaluations: int
    failed_evaluations: int
    elapsed_seconds: float
    seed_count: int
    operator_evaluations: dict[str, int]
    operator_valid: dict[str, int]
    max_evaluations: int
    #: Every gate-passing candidate (signature, source, full fast-kernel metrics)
    #: in canonical signature order, independent of the legacy 4D frontier.
    valid_pool: tuple[EventCandidate, ...] = ()
    #: Count of deterministic free windows scanned by the search.
    free_window_count: int = 0
    #: Stage B2 warm-start audit fields (empty/default for legacy searches).
    warm_start_results: tuple = ()
    budget_accounting: tuple = ()
    invalid_warm_proposals: int = 0
    landscape_guided: bool = False


class ParetoArchive:
    """Strict non-dominated archive over gate-passing candidates.

    By default the archive uses the legacy 4D oriented objective.  When
    ``objective_fn`` is supplied (landscape-guided search) it compares the
    caller's objective vectors instead, leaving raw candidate metrics intact.
    """

    def __init__(self, *, objective_fn: Callable[[EventCandidate],
                                                  Sequence[float]] | None = None,
                 dimensions: int = _OBJECTIVE_DIMENSIONS):
        self._frontier: dict[tuple[tuple[int, int], ...], EventCandidate] = {}
        self._objective_fn = objective_fn
        self._dimensions = int(dimensions)

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def objective_of(self, candidate: EventCandidate) -> tuple[float, ...]:
        if self._objective_fn is not None:
            return tuple(float(value) for value in self._objective_fn(candidate))
        return tuple(candidate.objective)

    def add(self, candidate: EventCandidate) -> bool:
        objective = self.objective_of(candidate)
        if any(dominates(self.objective_of(other), objective)
               for other in self._frontier.values()):
            return False
        dominated = [signature
                     for signature, other in self._frontier.items()
                     if dominates(objective, self.objective_of(other))]
        for signature in dominated:
            del self._frontier[signature]
        self._frontier[candidate.signature] = candidate
        return True

    def frontier(self) -> tuple[EventCandidate, ...]:
        return tuple(sorted(self._frontier.values(),
                            key=lambda candidate: candidate.signature))

    def __len__(self) -> int:
        return len(self._frontier)


def _relative_us(instant: datetime, origin: datetime) -> int:
    delta = instant - origin
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def _merge_spans(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _subtract_spans(spans: Iterable[tuple[int, int]],
                    cuts: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged_cuts = _merge_spans(cuts)
    remaining: list[tuple[int, int]] = []
    for start, end in _merge_spans(spans):
        cursor = start
        for cut_start, cut_end in merged_cuts:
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
    return _merge_spans(remaining)


def _free_spans(kernel: FastKernel) -> list[tuple[int, int]]:
    # Work-adjacent Duty / flight / commute and locked fixed Commitments are
    # non-sleepable hard spans.
    busy = list(kernel.duty_us) + list(kernel.fixed_us)
    return _subtract_spans([(0, kernel.horizon_us)], busy)


def _block_role(start_us: int, end_us: int) -> str:
    return ('strategic_nap'
            if (end_us - start_us) / _US_PER_HOUR <= NAP_MAX_HOURS
            else 'main')


def _blocks_from_plan(plan: Sequence[tuple[int, int]], t0: datetime,
                      timezone_name: str) -> tuple[dict, ...]:
    blocks = []
    for index, (start_us, end_us) in enumerate(sorted(plan)):
        blocks.append({
            'id': f'event-search-{index + 1}',
            'start_utc': stamp(t0 + timedelta(microseconds=int(start_us))),
            'end_utc': stamp(t0 + timedelta(microseconds=int(end_us))),
            'role': _block_role(start_us, end_us),
            'timezone': timezone_name,
        })
    return tuple(blocks)


def _plan_from_blocks(blocks: Sequence[Mapping], t0: datetime) -> tuple[tuple[int, int], ...]:
    plan = []
    for block in blocks:
        start = _relative_us(dt(block['start_utc']), t0)
        end = _relative_us(dt(block['end_utc']), t0)
        plan.append((start, end))
    return tuple(sorted(plan))


def _metrics_from_evaluation(evaluation) -> EventSearchMetrics:
    return EventSearchMetrics(
        w_eff=float(evaluation.w_eff),
        exceedance_hours=float(evaluation.supra_exceedance_hours),
        reserve_score_end=float(evaluation.reserve_score[-1]),
        cpd_mean_hours=float(evaluation.mean_cpd_hours),
        habit_deviation_hours=float(evaluation.habit_deviation_hours),
        flexible_commitment_overlap_hours=float(
            evaluation.flexible_commitment_overlap_hours),
        supra_auc_ms_hours=float(evaluation.supra_auc_ms_hours),
        d_bar_end=float(evaluation.d_bar_end),
        non_duty_awake_hours=float(evaluation.non_duty_awake_hours),
        max_cpd_hours=float(evaluation.max_cpd_hours),
        cpd_x_hours=tuple(float(value) for value in evaluation.cpd_x_hours),
        cpd_y_hours=tuple(float(value) for value in evaluation.cpd_y_hours),
        cpd_day_values_hours=tuple(float(value) for value in evaluation.cpd_hours),
    )


def _record_from_evaluation(plan: tuple[tuple[int, int], ...],
                            blocks: tuple[dict, ...],
                            source: str,
                            evaluation=None,
                            *, error: str | None = None
                            ) -> _EvaluationRecord:
    if error is not None or evaluation is None:
        return _EvaluationRecord(
            signature=plan, gate_passed=False,
            failure_codes=(f'invalid_plan: {error}',), metrics=None,
            blocks=blocks, source=source)
    if evaluation.gate_passed:
        return _EvaluationRecord(
            signature=plan, gate_passed=True,
            failure_codes=(), metrics=_metrics_from_evaluation(evaluation),
            blocks=blocks, source=source)
    codes = tuple(sorted({
        code for block_codes in evaluation.block_failure_codes
        for code in block_codes
    }))
    return _EvaluationRecord(
        signature=plan, gate_passed=False, failure_codes=codes,
        metrics=None, blocks=blocks, source=source)


def _is_valid_plan(plan: Sequence[tuple[int, int]],
                   free_spans: Sequence[tuple[int, int]],
                   horizon_us: int, max_blocks: int) -> bool:
    if not plan or len(plan) > max_blocks:
        return False
    previous_end = None
    free_index = 0
    for start, end in plan:
        if end - start < _MIN_BLOCK_US:
            return False
        if start < 0 or end > horizon_us:
            return False
        if previous_end is not None and start < previous_end:
            return False
        while free_index < len(free_spans) and free_spans[free_index][1] <= start:
            free_index += 1
        if free_index >= len(free_spans):
            return False
        free_start, free_end = free_spans[free_index]
        if start < free_start or end > free_end:
            return False
        previous_end = end
    return True


def _seed_local_hour(free_spans: Sequence[tuple[int, int]], t0: datetime,
                     zone: ZoneInfo, start_hour: float, duration_hours: float
                     ) -> tuple[tuple[int, int], ...]:
    """Place ``duration_hours`` blocks at a fixed local clock hour per day."""
    duration_us = int(round(duration_hours * _US_PER_HOUR))
    total_minutes = int(round(start_hour * 60.0)) % (24 * 60)
    hour, minute = divmod(total_minutes, 60)
    blocks: list[tuple[int, int]] = []
    for free_start, free_end in free_spans:
        first_local = (t0 + timedelta(microseconds=free_start)).astimezone(zone).date()
        last_local = (t0 + timedelta(microseconds=free_end)).astimezone(zone).date()
        day = first_local - timedelta(days=1)
        last_day = last_local + timedelta(days=1)
        while day <= last_day:
            local = datetime(day.year, day.month, day.day, hour, minute, tzinfo=zone)
            if start_hour >= 24.0:
                local += timedelta(hours=start_hour - 24.0)
            start_us = _relative_us(local, t0)
            end_us = start_us + duration_us
            if (start_us >= free_start and end_us <= free_end
                    and not any(max(start_us, a) < min(end_us, b) for a, b in blocks)):
                blocks.append((start_us, end_us))
            day += timedelta(days=1)
    return tuple(sorted(blocks))


def _sleep_parameters(kernel: FastKernel) -> tuple[float, float]:
    """Return ``(preferred_start_hour, sleep_need_hours)`` with safe defaults."""
    preferred_hour = kernel.profile.get('preferred_sleep_start_hour')
    sleep_need = kernel.profile.get('sleep_need_hours')
    if (not isinstance(preferred_hour, (int, float))
            or isinstance(preferred_hour, bool)):
        preferred_hour = 23.0
    if (not isinstance(sleep_need, (int, float))
            or isinstance(sleep_need, bool)
            or float(sleep_need) <= 0.0):
        sleep_need = 8.0
    return float(preferred_hour), float(sleep_need)


def _free_span_zones(kernel: FastKernel,
                     free_spans: Sequence[tuple[int, int]]) -> list[ZoneInfo]:
    """Best-effort local timezone for each free span from adjacent fixed events.

    A free span bounded by an arriving flight/commute adopts the adjacent
    event's destination/current timezone (falling back to departure/home). This
    keeps daily sleep anchors aligned with the local night at the current
    location instead of always using the home timezone.
    """
    fallback = ZoneInfo(kernel.home_timezone)
    events: list[tuple[int, int, str | None, str | None, str | None]] = []
    for event in kernel.events:
        if 'start_utc' not in event or 'end_utc' not in event:
            continue
        try:
            start = _relative_us(dt(event['start_utc']), kernel.t0)
            end = _relative_us(dt(event['end_utc']), kernel.t0)
        except (KeyError, TypeError, ValueError):
            continue
        events.append((start, end, event.get('timezone'),
                       event.get('origin_timezone'),
                       event.get('destination_timezone')))

    def as_zone(name) -> ZoneInfo | None:
        if not isinstance(name, str) or not name:
            return None
        try:
            return ZoneInfo(name)
        except Exception:
            return None

    zones: list[ZoneInfo] = []
    for free_start, free_end in free_spans:
        resolved = None
        for start, end, timezone_name, origin, destination in events:
            if end == free_start:
                resolved = (as_zone(destination) or as_zone(timezone_name)
                            or as_zone(origin))
                if resolved is not None:
                    break
        if resolved is None:
            for start, end, timezone_name, origin, destination in events:
                if start == free_end:
                    resolved = (as_zone(origin) or as_zone(timezone_name)
                                or as_zone(destination))
                    if resolved is not None:
                        break
        zones.append(resolved or fallback)
    return zones


def _local_hour_blocks_between(free_start: int, free_end: int, t0: datetime,
                               zone: ZoneInfo, start_hour: float,
                               duration_us: int,
                               occupied: Sequence[tuple[int, int]] = ()
                               ) -> list[tuple[int, int]]:
    """Place ``duration_us`` blocks at a local clock hour inside one segment."""
    if free_end - free_start < _MIN_BLOCK_US or duration_us < _MIN_BLOCK_US:
        return []
    total_minutes = int(round(start_hour * 60.0)) % (24 * 60)
    hour, minute = divmod(total_minutes, 60)
    first_local = (t0 + timedelta(microseconds=int(free_start))).astimezone(zone).date()
    last_local = (t0 + timedelta(microseconds=int(free_end))).astimezone(zone).date()
    day = first_local - timedelta(days=1)
    last_day = last_local + timedelta(days=1)
    blocks: list[tuple[int, int]] = []
    while day <= last_day:
        local = datetime(day.year, day.month, day.day, hour, minute, tzinfo=zone)
        if start_hour >= 24.0:
            local += timedelta(hours=start_hour - 24.0)
        block_start = _relative_us(local, t0)
        block_end = block_start + duration_us
        if (block_start >= free_start and block_end <= free_end
                and not any(max(block_start, a) < min(block_end, b)
                            for a, b in list(occupied) + blocks)):
            blocks.append((block_start, block_end))
        day += timedelta(days=1)
    return blocks


def _window_anchored_seeds(kernel: FastKernel) -> list[tuple[str,
                                                               tuple[tuple[int, int], ...]]]:
    """Deterministic free-window anchored seeds (general, no scenario specifics).

    For every free span two boundary anchor families are generated: sleep
    starting right at the free-window start (immediate post-duty/arrival
    recovery) and sleep ending right at the free-window end (pre-duty sleep).
    Each family is evaluated with the profile sleep need and an extended
    ``1.75 x sleep_need`` recovery duration; leftover time in a long span is
    filled with preferred-local-hour blocks in the span's adjacent timezone.
    """
    free_spans = _free_spans(kernel)
    if not free_spans:
        return []
    zones = _free_span_zones(kernel, free_spans)
    preferred_hour, sleep_need = _sleep_parameters(kernel)
    need_us = int(round(sleep_need * _US_PER_HOUR))
    recovery_us = int(round(_RECOVERY_SLEEP_FACTOR * sleep_need * _US_PER_HOUR))
    min_anchor_us = int(round(2.0 * _US_PER_HOUR))
    seeds: list[tuple[str, tuple[tuple[int, int], ...]]] = []
    for anchor in ('start', 'end'):
        offsets = (0.0, 1.0, 2.0) if anchor == 'start' else (0.0,)
        for offset_hours in offsets:
            offset_us = int(round(offset_hours * _US_PER_HOUR))
            for duration_label, duration_us in (('need', need_us),
                                                ('recovery', recovery_us)):
                blocks: list[tuple[int, int]] = []
                for index, (free_start, free_end) in enumerate(free_spans):
                    if free_end - free_start < min_anchor_us:
                        continue
                    zone = zones[index]
                    if anchor == 'start':
                        anchor_start = free_start + offset_us
                        if free_end - anchor_start < min_anchor_us:
                            continue
                        main = (anchor_start,
                                min(anchor_start + duration_us, free_end))
                        if main[1] - main[0] < _MIN_BLOCK_US:
                            continue
                        blocks.append(main)
                        blocks.extend(_local_hour_blocks_between(
                            main[1], free_end, kernel.t0, zone, preferred_hour,
                            need_us, blocks))
                    else:
                        main = (max(free_start, free_end - duration_us), free_end)
                        if main[1] - main[0] < _MIN_BLOCK_US:
                            continue
                        blocks.append(main)
                        blocks.extend(_local_hour_blocks_between(
                            free_start, main[0], kernel.t0, zone, preferred_hour,
                            need_us, blocks))
                seeds.append((
                    f'seed-window-{anchor}-{offset_hours:g}h-{duration_label}',
                    tuple(sorted(blocks))))
    # Combined boundary seeds: immediate recovery at the free-window start
    # plus a pre-duty block ending at the free-window end, with local
    # preferred-hour blocks filling the middle when it fits.
    for offset_hours in (0.0, 1.0, 2.0):
        offset_us = int(round(offset_hours * _US_PER_HOUR))
        blocks: list[tuple[int, int]] = []
        for index, (free_start, free_end) in enumerate(free_spans):
            if free_end - free_start < min_anchor_us:
                continue
            zone = zones[index]
            anchor_start = free_start + offset_us
            if free_end - anchor_start < min_anchor_us:
                continue
            main_end = min(anchor_start + recovery_us, free_end)
            main = (anchor_start, main_end)
            if main[1] - main[0] >= _MIN_BLOCK_US:
                blocks.append(main)
            end_start = max(free_start, free_end - need_us)
            second = None
            if end_start - main_end >= _MIN_BLOCK_US and free_end - end_start >= _MIN_BLOCK_US:
                second = (end_start, free_end)
            fill_end = second[0] if second is not None else free_end
            blocks.extend(_local_hour_blocks_between(
                main_end, fill_end, kernel.t0, zone, preferred_hour,
                need_us, blocks))
            if second is not None:
                blocks.append(second)
        seeds.append((f'seed-window-both-{offset_hours:g}h',
                      tuple(sorted(blocks))))
    return seeds


def _initial_seeds(kernel: FastKernel,
                   extra_seeds: Sequence[Sequence[Mapping]] = (),
                   config: EventSearchConfig | None = None
                   ) -> list[tuple[str, tuple[tuple[int, int], ...]]]:
    free_spans = _free_spans(kernel)
    zone = ZoneInfo(kernel.home_timezone)
    templates = list(_SEED_TEMPLATES)
    preferred_hour = kernel.profile.get('preferred_sleep_start_hour')
    sleep_need = kernel.profile.get('sleep_need_hours')
    if (isinstance(preferred_hour, (int, float))
            and not isinstance(preferred_hour, bool)
            and isinstance(sleep_need, (int, float))
            and not isinstance(sleep_need, bool)):
        template = (float(preferred_hour), float(sleep_need))
        if template not in templates:
            templates.append(template)
    seeds: list[tuple[str, tuple[tuple[int, int], ...]]] = []
    for start_hour, duration_hours in templates:
        plan = _seed_local_hour(free_spans, kernel.t0, zone, start_hour, duration_hours)
        seeds.append((f'seed-local-{start_hour:g}h-{duration_hours:g}h', plan))
    if config is not None and config.window_anchored_seeds:
        seeds.extend(_window_anchored_seeds(kernel))
    for index, blocks in enumerate(extra_seeds):
        seeds.append((f'seed-provided-{index + 1}', _plan_from_blocks(blocks, kernel.t0)))
    return seeds


def _add_window_move_neighbors(plan: tuple[tuple[int, int], ...],
                               free_spans: Sequence[tuple[int, int]],
                               kernel: FastKernel, config: EventSearchConfig,
                               add) -> None:
    """Large-step window boundary / fill moves (deterministic, no RNG)."""
    preferred_hour, sleep_need = _sleep_parameters(kernel)
    need_us = int(round(sleep_need * _US_PER_HOUR))
    recovery_us = int(round(_RECOVERY_SLEEP_FACTOR * sleep_need * _US_PER_HOUR))
    zones = _free_span_zones(kernel, free_spans)
    records = []
    for index, (start, end) in enumerate(plan):
        span_index = None
        for candidate_index, (fs, fe) in enumerate(free_spans):
            if fs <= start and end <= fe:
                span_index = candidate_index
                break
        if span_index is None:
            continue
        fs, fe = free_spans[span_index]
        duration = end - start
        others = list(plan[:index]) + list(plan[index + 1:])
        records.append({
            'start': start, 'end': end, 'fs': fs, 'fe': fe,
            'zone': zones[span_index], 'duration': duration,
            'others': others,
            'prev_bound': max(fs, plan[index - 1][1]) if index > 0 else fs,
            'next_bound': min(fe, plan[index + 1][0])
            if index + 1 < len(plan) else fe,
        })
    # Large-step re-anchoring across the free span is evaluated first so a
    # bounded per-parent proposal list still reaches every block.
    large_shift_us = [int(round(minutes * _US_PER_MINUTE))
                      for minutes in (-240.0, -120.0, 120.0, 240.0)]
    for delta in large_shift_us:
        for record in records:
            start, end = record['start'], record['end']
            add('shift', record['others']
                + [(start + delta, end + delta)])
    # Ordered passes: each pass covers every block before deeper variants,
    # so a truncated per-parent proposal budget still sees all blocks.
    for duration_key in ('current', 'need', 'recovery'):
        for record in records:
            fs, fe, others = record['fs'], record['fe'], record['others']
            if duration_key == 'current':
                candidate_durations = (record['duration'],)
            elif duration_key == 'need':
                candidate_durations = (need_us,)
            else:
                candidate_durations = (recovery_us,)
            for candidate_duration in candidate_durations:
                if candidate_duration < _MIN_BLOCK_US:
                    continue
                at_start_end = min(fs + candidate_duration, fe)
                if at_start_end - fs >= _MIN_BLOCK_US:
                    add('shift', others + [(fs, at_start_end)])
                at_end_start = max(fs, fe - candidate_duration)
                if fe - at_end_start >= _MIN_BLOCK_US:
                    add('shift', others + [(at_end_start, fe)])
    for record in records:
        start, end, duration = record['start'], record['end'], record['duration']
        fs, fe, others = record['fs'], record['fe'], record['others']
        for target in ((record['prev_bound'],
                        min(record['prev_bound'] + duration, fe)),
                       (max(fs, record['next_bound'] - duration),
                        record['next_bound'])):
            if target[1] - target[0] >= _MIN_BLOCK_US:
                add('shift', others + [target])
    for candidate_duration, keep in ((need_us, 2), (recovery_us, 1)):
        for record in records:
            fs, fe, others = record['fs'], record['fe'], record['others']
            midpoint = (record['start'] + record['end']) // 2
            placements = _local_hour_blocks_between(
                fs, fe, kernel.t0, record['zone'], preferred_hour,
                candidate_duration)
            valid = [placement for placement in placements
                     if not any(max(placement[0], a) < min(placement[1], b)
                                for a, b in others)]
            valid.sort(key=lambda placement: (
                abs((placement[0] + placement[1]) // 2 - midpoint), placement))
            for placement in valid[:keep]:
                add('shift', others + [placement])
    for cap in (need_us, recovery_us):
        for record in records:
            start, end = record['start'], record['end']
            fs, fe, others = record['fs'], record['fe'], record['others']
            prev_bound, next_bound = record['prev_bound'], record['next_bound']
            extended_end = min(next_bound, start + cap)
            if extended_end - start >= _MIN_BLOCK_US and extended_end > end:
                add('resize', others + [(start, extended_end)])
            extended_start = max(prev_bound, end - cap)
            if end - extended_start >= _MIN_BLOCK_US and extended_start < start:
                add('resize', others + [(extended_start, end)])


def _operator_neighbors(plan: tuple[tuple[int, int], ...],
                        free_spans: Sequence[tuple[int, int]],
                        kernel: FastKernel, config: EventSearchConfig) -> list[tuple[str, tuple[tuple[int, int], ...]]]:
    """Deterministic neighbors in four operator families, in fixed order."""
    horizon_us = kernel.horizon_us
    by_operator: dict[str, list[tuple[tuple[int, int], ...]]] = {
        'shift': [], 'resize': [], 'insert_delete': [], 'split_merge': [],
    }
    seen: set[tuple[tuple[int, int], ...]] = set()

    def add(operator: str, candidate: list[tuple[int, int]]):
        candidate_plan = tuple(sorted(candidate))
        if candidate_plan == plan or candidate_plan in seen:
            return
        if not _is_valid_plan(candidate_plan, free_spans, horizon_us, config.max_blocks):
            return
        seen.add(candidate_plan)
        by_operator[operator].append(candidate_plan)

    if config.window_reanchor_moves:
        _add_window_move_neighbors(plan, free_spans, kernel, config, add)

    # shift: translate one block as a whole; delta-major order spreads moves
    # across every block before stepping to the next delta.
    for delta_minutes in config.shift_minutes:
        delta = int(round(delta_minutes * _US_PER_MINUTE))
        for index, (start, end) in enumerate(plan):
            add('shift', list(plan[:index]) + [(start + delta, end + delta)]
                + list(plan[index + 1:]))

    # resize: move one block boundary (duration change).
    for delta_minutes in config.resize_minutes:
        delta = int(round(delta_minutes * _US_PER_MINUTE))
        for index, (start, end) in enumerate(plan):
            add('resize', list(plan[:index]) + [(start, end + delta)]
                + list(plan[index + 1:]))
            add('resize', list(plan[:index]) + [(start + delta, end)]
                + list(plan[index + 1:]))

    # split_merge.
    for index, (start, end) in enumerate(plan):
        duration = end - start
        for gap_minutes in config.split_gap_minutes:
            gap = int(round(gap_minutes * _US_PER_MINUTE))
            if duration - gap < 2 * _MIN_BLOCK_US:
                continue
            first_duration = (duration - gap) // 2
            first = (start, start + first_duration)
            second = (start + first_duration + gap, end)
            candidate = list(plan[:index]) + [first, second] + list(plan[index + 1:])
            if len(candidate) <= config.max_blocks:
                add('split_merge', candidate)
    merge_gap = int(round(config.merge_gap_minutes * _US_PER_MINUTE))
    for index in range(len(plan) - 1):
        start, end = plan[index]
        next_start, next_end = plan[index + 1]
        if next_start - end <= merge_gap:
            candidate = (list(plan[:index]) + [(start, next_end)]
                         + list(plan[index + 2:]))
            add('split_merge', candidate)

    # insert_delete: insert deterministic gaps/blocks, then delete one block.
    gaps = _subtract_spans(free_spans, plan)
    busy_starts = {int(start) for start, _end in
                   list(kernel.duty_us) + list(kernel.fixed_us)}
    buffer_us = int(round(config.post_nap_buffer_minutes * _US_PER_MINUTE))
    preferred_hour = kernel.profile.get('preferred_sleep_start_hour')
    sleep_need = kernel.profile.get('sleep_need_hours')
    if not isinstance(preferred_hour, (int, float)) or isinstance(preferred_hour, bool):
        preferred_hour = None
    if not isinstance(sleep_need, (int, float)) or isinstance(sleep_need, bool):
        sleep_need = 8.0
    zone = ZoneInfo(kernel.home_timezone)
    for gap_start, gap_end in gaps:
        gap_length = gap_end - gap_start
        # Controlled-rest naps at gap start and just before the next fixed
        # duty/commitment (single-track sleep buffer is 0 min).
        for nap_minutes in config.nap_minutes:
            nap_us = int(round(nap_minutes * _US_PER_MINUTE))
            if nap_us > gap_length:
                continue
            add('insert_delete', list(plan) + [(gap_start, gap_start + nap_us)])
            next_busy = int(gap_end) in busy_starts
            latest_end = gap_end - (buffer_us if next_busy else 0)
            if latest_end - nap_us >= gap_start:
                add('insert_delete',
                    list(plan) + [(latest_end - nap_us, latest_end)])
        # Main sleep insertion, anchored at the local preferred sleep hour
        # when it fits, otherwise at the gap start; clipped to the gap end.
        desired_us = int(round(float(sleep_need) * _US_PER_HOUR))
        if gap_length < 2 * _US_PER_HOUR:
            continue
        if preferred_hour is not None:
            gap_start_local = (kernel.t0 + timedelta(microseconds=gap_start)).astimezone(zone)
            local = datetime(gap_start_local.year, gap_start_local.month,
                             gap_start_local.day, int(preferred_hour) % 24, 0,
                             tzinfo=zone)
            if local < gap_start_local:
                local += timedelta(days=1)
            anchored = _relative_us(local, kernel.t0)
            if gap_start <= anchored and anchored + _MIN_BLOCK_US <= gap_end:
                end = min(anchored + desired_us, gap_end)
                add('insert_delete', list(plan) + [(anchored, end)])
        if gap_start + _MIN_BLOCK_US <= gap_end:
            end = min(gap_start + desired_us, gap_end)
            add('insert_delete', list(plan) + [(gap_start, end)])
        if config.window_reanchor_moves:
            end_start = max(gap_start, gap_end - desired_us)
            if gap_end - end_start >= _MIN_BLOCK_US:
                add('insert_delete', list(plan) + [(end_start, gap_end)])
    for index in range(len(plan)):
        candidate = list(plan[:index]) + list(plan[index + 1:])
        if candidate:
            add('insert_delete', candidate)

    order = ('shift', 'resize', 'insert_delete', 'split_merge')
    neighbors: list[tuple[str, tuple[tuple[int, int], ...]]] = []
    max_length = max((len(by_operator[name]) for name in order), default=0)
    for position in range(max_length):
        for operator in order:
            group = by_operator[operator]
            if position < len(group):
                neighbors.append((operator, group[position]))
    return neighbors


def _interleave(per_parent: Sequence[Sequence[tuple[str, tuple[tuple[int, int], ...]]]]
                ) -> list[tuple[str, tuple[tuple[int, int], ...]]]:
    result = []
    max_length = max((len(items) for items in per_parent), default=0)
    for position in range(max_length):
        for items in per_parent:
            if position < len(items):
                result.append(items[position])
    return result


def _select_parents(pool: Mapping[tuple[tuple[int, int], ...], _EvaluationRecord],
                    expanded: set[tuple[tuple[int, int], ...]],
                    limit: int, *,
                    objective_of: Callable[[_EvaluationRecord],
                                           Sequence[float]] | None = None,
                    dimensions: int = _OBJECTIVE_DIMENSIONS
                    ) -> list[_EvaluationRecord]:
    candidates = sorted(
        (record for signature, record in pool.items()
         if signature not in expanded and record.gate_passed),
        key=lambda record: record.signature)
    if not candidates:
        return []
    objectives = [
        tuple(float(value) for value in
              (objective_of(record) if objective_of is not None
               else record.objective))
        for record in candidates
    ]
    normalized = min_max_normalize(objectives)
    chosen: list[_EvaluationRecord] = []

    def choose(index: int):
        record = candidates[index]
        if record not in chosen:
            chosen.append(record)

    for dimension in range(dimensions):
        remaining = tuple(other for other in range(dimensions)
                          if other != dimension)
        best = min(range(len(candidates)),
                   key=lambda index: (
                       -objectives[index][dimension],
                       tuple(-objectives[index][other] for other in remaining),
                       candidates[index].signature))
        choose(best)
        if len(chosen) >= limit:
            return chosen
    knee = min(range(len(candidates)),
               key=lambda index: (utopia_distance(normalized[index]),
                                  tuple(-value for value in objectives[index]),
                                  candidates[index].signature))
    choose(knee)
    for index in range(len(candidates)):
        if len(chosen) >= limit:
            break
        choose(index)
    return chosen[:limit]


_POLICY_KEYS = ('balanced', 'waking_first', 'exceedance_first',
                'recovery_first', 'cpd_first')


def _select_policy_picks(frontier: Sequence[EventCandidate],
                         *,
                         objective_of: Callable[[EventCandidate],
                                                Sequence[float]] | None = None,
                         ) -> dict[str, EventCandidate | None]:
    """Deterministic named picks over the oriented 4D frontier.

    Mirrors ``app.planner.pareto.select_policy_picks``: ``balanced``
    minimizes the Euclidean distance to ``(1, 1, 1, 1)`` in min-max normalized
    space; dimension extremes break ties by the remaining oriented dimensions
    in fixed order and then the canonical plan signature.
    """
    picks: dict[str, EventCandidate | None] = {key: None for key in _POLICY_KEYS}
    if not frontier:
        return picks
    ordered = sorted(frontier, key=lambda candidate: candidate.signature)
    objectives = [
        tuple(float(value) for value in
              (objective_of(candidate) if objective_of is not None
               else candidate.objective))
        for candidate in ordered
    ]
    normalized = min_max_normalize(objectives)
    distances = [utopia_distance(row) for row in normalized]
    balanced = min(range(len(ordered)),
                   key=lambda index: (distances[index],)
                   + tuple(-value for value in objectives[index])
                   + (ordered[index].signature,))
    picks['balanced'] = ordered[balanced]
    for key, dimension in (('waking_first', 0), ('exceedance_first', 1),
                           ('recovery_first', 2), ('cpd_first', 3)):
        remaining = tuple(other for other in range(_OBJECTIVE_DIMENSIONS)
                          if other != dimension)
        best = min(range(len(ordered)),
                   key=lambda index: (
                       -objectives[index][dimension],
                       tuple(-objectives[index][other] for other in remaining),
                       ordered[index].signature))
        picks[key] = ordered[best]
    return picks


def _select_intent_policy_picks(
    frontier: Sequence[EventCandidate],
    objective_of: Callable[[EventCandidate], Sequence[float]],
) -> dict[str, EventCandidate | None]:
    """Deterministic picks over the 3D landscape intent frontier."""
    picks: dict[str, EventCandidate | None] = {key: None for key in _POLICY_KEYS}
    if not frontier:
        return picks
    ordered = sorted(frontier, key=lambda candidate: candidate.signature)
    objectives = [tuple(float(value) for value in objective_of(candidate))
                  for candidate in ordered]
    normalized = min_max_normalize(objectives)
    distances = [utopia_distance(row) for row in normalized]
    balanced = min(range(len(ordered)),
                   key=lambda index: (distances[index],)
                   + tuple(-value for value in objectives[index])
                   + (ordered[index].signature,))
    picks['balanced'] = ordered[balanced]
    for key, dimension in (('waking_first', 0), ('exceedance_first', 1),
                           ('recovery_first', 2)):
        remaining = tuple(other for other in range(3) if other != dimension)
        best = min(range(len(ordered)),
                   key=lambda index: (
                       -objectives[index][dimension],
                       tuple(-objectives[index][other] for other in remaining),
                       ordered[index].signature))
        picks[key] = ordered[best]
    # The legacy CPD pick is retained for key compatibility on raw metrics.
    picks['cpd_first'] = min(
        range(len(ordered)),
        key=lambda index: (
            ordered[index].metrics.cpd_mean_hours,
            -objectives[index][0],
            ordered[index].signature))
    picks['cpd_first'] = ordered[picks['cpd_first']]  # type: ignore[assignment]
    return picks


def run_event_search(
    kernel: FastKernel,
    *,
    initial_blocks: Sequence[Sequence[Mapping]] = (),
    config: EventSearchConfig | None = None,
    warm_seeds: Sequence[object] = (),
    landscape: SchedulingLandscape | None = None,
) -> EventSearchResult:
    """Run one deterministic, evaluation-budgeted event search on ``kernel``.

    With ``landscape=None`` the legacy 4D archive/parent selection is bit-for-
    bit unchanged.  When a valid ``SchedulingLandscape`` is supplied, parent
    selection and the archive are guided by the intent-view 3D objective
    ``(intent_weighted_waking_hours, -exceedance_hours, reserve_score_end)``
    while every candidate keeps its raw 3-objective metrics and untouched
    physical gate.
    """
    if landscape is not None and not isinstance(landscape, SchedulingLandscape):
        raise TypeError('landscape must be a SchedulingLandscape or None')
    if warm_seeds:
        from .warm_start import run_warm_start_search
        return run_warm_start_search(
            kernel, initial_blocks=initial_blocks, config=config,
            warm_seeds=warm_seeds, landscape=landscape)
    config = config or EventSearchConfig()
    started = time.perf_counter()
    free_spans = _free_spans(kernel)
    timezone_name = kernel.profile.get('home_timezone', 'UTC')
    landscape_geometry = None
    if landscape is not None:
        landscape_geometry = geometry_from_kernel(kernel)
        validate_landscape(landscape, landscape_geometry)
    intent_by_plan: dict[tuple[tuple[int, int], ...], tuple[float, float, float]] = {}
    archive = (ParetoArchive(
        objective_fn=lambda candidate: intent_by_plan[candidate.plan],
        dimensions=3) if landscape is not None else ParetoArchive())
    evaluated: dict[tuple[tuple[int, int], ...], _EvaluationRecord] = {}
    valid_pool: dict[tuple[tuple[int, int], ...], _EvaluationRecord] = {}
    operator_evaluations = {'shift': 0, 'resize': 0,
                             'insert_delete': 0, 'split_merge': 0}
    operator_valid = {'shift': 0, 'resize': 0,
                       'insert_delete': 0, 'split_merge': 0}

    def evaluate(plan: tuple[tuple[int, int], ...], source: str,
                 *, allow_repair: bool = True
                 ) -> _EvaluationRecord | None:
        if plan in evaluated:
            return evaluated[plan]
        if len(evaluated) >= config.max_evaluations:
            return None
        plan = tuple(sorted(plan))
        blocks = _blocks_from_plan(plan, kernel.t0, timezone_name)
        repaired_plan: tuple[tuple[int, int], ...] | None = None
        intent_objective = None
        try:
            evaluation = kernel.evaluate(blocks)
        except ValueError as exc:
            record = _EvaluationRecord(
                signature=plan, gate_passed=False,
                failure_codes=(f'invalid_plan: {exc}',), metrics=None,
                blocks=blocks, source=source)
        else:
            metrics = None
            codes: tuple[str, ...] = ()
            if evaluation.gate_passed:
                metrics = EventSearchMetrics(
                    w_eff=float(evaluation.w_eff),
                    exceedance_hours=float(evaluation.supra_exceedance_hours),
                    reserve_score_end=float(evaluation.reserve_score[-1]),
                    cpd_mean_hours=float(evaluation.mean_cpd_hours),
                    habit_deviation_hours=float(evaluation.habit_deviation_hours),
                    flexible_commitment_overlap_hours=float(
                        evaluation.flexible_commitment_overlap_hours),
                    supra_auc_ms_hours=float(evaluation.supra_auc_ms_hours),
                    d_bar_end=float(evaluation.d_bar_end),
                    non_duty_awake_hours=float(evaluation.non_duty_awake_hours),
                    max_cpd_hours=float(evaluation.max_cpd_hours),
                    cpd_x_hours=tuple(float(value)
                                      for value in evaluation.cpd_x_hours),
                    cpd_y_hours=tuple(float(value)
                                      for value in evaluation.cpd_y_hours),
                    cpd_day_values_hours=tuple(float(value)
                                               for value in evaluation.cpd_hours),
                )
                if landscape is not None and landscape_geometry is not None:
                    intent_objective = intent_objective_for_evaluation(
                        evaluation, landscape, landscape_geometry)
                    intent_by_plan[plan] = intent_objective
            else:
                codes = tuple(sorted({
                    code for block_codes in evaluation.block_failure_codes
                    for code in block_codes
                }))
                if (config.clip_to_spontaneous and allow_repair
                        and codes == ('eq17_planned_exceeds_spontaneous',)):
                    clipped: list[tuple[int, int]] = []
                    for (block_start, block_end), block_codes, natural_hours in zip(
                            plan, evaluation.block_failure_codes,
                            evaluation.block_spontaneous_hours):
                        if ('eq17_planned_exceeds_spontaneous' in block_codes
                                and natural_hours is not None
                                and math.isfinite(float(natural_hours))):
                            max_duration_us = int(math.floor(
                                float(natural_hours) * _US_PER_HOUR))
                            clipped_end = min(block_end, block_start + max_duration_us)
                            if clipped_end - block_start >= _MIN_BLOCK_US:
                                clipped.append((block_start, clipped_end))
                        else:
                            clipped.append((block_start, block_end))
                    if clipped:
                        candidate = tuple(sorted(clipped))
                        if candidate != plan and _is_valid_plan(
                                candidate, free_spans, kernel.horizon_us,
                                config.max_blocks):
                            repaired_plan = candidate
            record = _EvaluationRecord(
                signature=plan, gate_passed=bool(evaluation.gate_passed),
                failure_codes=codes, metrics=metrics, blocks=blocks,
                source=source, intent_objective=intent_objective)
        evaluated[plan] = record
        if record.gate_passed and record.metrics is not None:
            archive.add(EventCandidate(
                plan=plan, blocks=record.blocks, metrics=record.metrics,
                source=source,
                intent_waking_hours=(None if record.intent_objective is None
                                     else record.intent_objective[0])))
            valid_pool[plan] = record
            if source in operator_valid:
                operator_valid[source] += 1
        if source in operator_evaluations:
            operator_evaluations[source] += 1
        if (repaired_plan is not None and repaired_plan not in evaluated
                and len(evaluated) < config.max_evaluations):
            evaluate(repaired_plan, f'{source}+clip', allow_repair=False)
        return record

    seeds = _initial_seeds(kernel, initial_blocks, config=config)
    seed_evaluated = 0
    for name, plan in seeds:
        if plan in evaluated:
            continue
        if plan and _is_valid_plan(plan, free_spans, kernel.horizon_us,
                                   config.max_blocks):
            if evaluate(plan, name) is not None:
                seed_evaluated += 1
        if len(evaluated) >= config.max_evaluations:
            break

    expanded: set[tuple[tuple[int, int], ...]] = set()
    while len(evaluated) < config.max_evaluations:
        if landscape is not None:
            parents = _select_parents(
                valid_pool, expanded, config.parents_per_round,
                objective_of=lambda record: record.intent_objective,
                dimensions=3)
        else:
            parents = _select_parents(
                valid_pool, expanded, config.parents_per_round)
        if not parents:
            break
        per_parent = []
        for parent in parents:
            expanded.add(parent.signature)
            neighbors = _operator_neighbors(parent.signature, free_spans,
                                            kernel, config)
            if config.max_proposals_per_parent > 0:
                neighbors = neighbors[:config.max_proposals_per_parent]
            per_parent.append(neighbors)
        proposals = _interleave(per_parent)
        progressed = False
        for operator, plan in proposals:
            if len(evaluated) >= config.max_evaluations:
                break
            if plan in evaluated:
                continue
            progressed = True
            evaluate(plan, operator)
        if not progressed:
            continue

    frontier = archive.frontier()
    if landscape is not None:
        policy_picks = _select_intent_policy_picks(
            frontier, lambda candidate: intent_by_plan[candidate.plan])
    else:
        policy_picks = _select_policy_picks(frontier)
    valid_candidates = tuple(sorted(
        (EventCandidate(plan=record.signature, blocks=record.blocks,
                        metrics=record.metrics, source=record.source,
                        intent_waking_hours=(
                            None if record.intent_objective is None
                            else record.intent_objective[0]))
         for record in valid_pool.values()
         if record.gate_passed and record.metrics is not None),
        key=lambda candidate: candidate.signature))
    return EventSearchResult(
        frontier=frontier,
        balanced=policy_picks['balanced'],
        policy_picks=policy_picks,
        evaluations=len(evaluated),
        gate_passing_evaluations=sum(1 for record in evaluated.values()
                                     if record.gate_passed),
        failed_evaluations=sum(1 for record in evaluated.values()
                               if not record.gate_passed),
        elapsed_seconds=time.perf_counter() - started,
        seed_count=seed_evaluated,
        operator_evaluations=operator_evaluations,
        operator_valid=operator_valid,
        max_evaluations=config.max_evaluations,
        valid_pool=valid_candidates,
        free_window_count=len(free_spans),
        landscape_guided=landscape is not None,
    )
