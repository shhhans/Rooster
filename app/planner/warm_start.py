"""Step B stage 2: deterministic warm-start seeds, bounded repair and continuous polish.

This module sits beside the frozen :mod:`app.planner.landscape` v1 contracts and
the experimental :mod:`app.planner.event_search` search.  It provides:

- :class:`WarmStartSeed`: an immutable warm-start contract that explicitly
  separates provenance (``user_accepted`` / ``model_draft``), snapshot version,
  absolute UTC sleep blocks, locked block indices and the explicit edit
  authority (default: no edits at all);
- :func:`relocate_warm_start_seed`: absolute-time relocation onto a fresh
  snapshot view (executed portions clipped, relative times rebuilt from the new
  reference time, never reusing old relative minutes or old gate results);
- :func:`diagnose_warm_start_seed` and :func:`repair_warm_start_seed`: a
  structural diagnosis (conflict events, out-of-bounds, locked conflicts)
  followed by a finite, deterministic, authority-bounded repair queue whose
  every node is re-evaluated on the complete trajectory and whose failed
  nodes are recorded only as generators, never as recommendations;
- :func:`run_warm_start_search`: the deterministic budget ledger shared by the
  cold search, hot neighbourhood and repair reserve pools;
- :func:`continuous_cooperative_refine`: fixed-topology finite-difference
  cooperative refinement with physical/guardrail cliff backtracking and Eq 17
  clipping.

Only the six explicit outcomes are returned by repair:
``accepted_as_is``, ``repaired_within_authority``, ``requires_confirmation``,
``proven_infeasible``, ``budget_exhausted`` and ``stale_snapshot``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
import math
import time
from typing import Any, Literal, Mapping, Sequence

from app.contracts.time import dt, stamp
from app.evaluation.constants import (
    EQ18_MIN_PLAN_HOURS,
    NAP_MAX_HOURS,
)

from .event_search import (
    _MIN_BLOCK_US,
    _US_PER_HOUR,
    _US_PER_MINUTE,
    EventCandidate,
    EventSearchConfig,
    EventSearchResult,
    _blocks_from_plan,
    _free_spans,
    _initial_seeds,
    _interleave,
    _is_valid_plan,
    _metrics_from_evaluation,
    _operator_neighbors,
    _record_from_evaluation,
    _select_intent_policy_picks,
    _select_parents,
    _select_policy_picks,
    ParetoArchive,
    _EvaluationRecord,
)
from .fast_kernel import FastKernel

__all__ = [
    'WarmStartBlock',
    'WarmStartSeed',
    'WarmStartRelocation',
    'BlockDiagnostic',
    'StructuralDiagnostic',
    'RepairAttempt',
    'SegmentDiff',
    'WarmStartRepairResult',
    'WARM_START_STATUSES',
    'BUDGET_REFLOW_ORDER',
    'warm_blocks_from_dicts',
    'validate_warm_start_seed',
    'diagnose_warm_start_seed',
    'authorized_transition_violations',
    'relocate_warm_start_seed',
    'repair_warm_start_seed',
    'run_warm_start_search',
    'enumerate_authorized_hot_neighbors',
    'CooperativeRefinementConfig',
    'RefinementStep',
    'CooperativeRefinementResult',
    'preference_weighted_waking_hours',
    'continuous_cooperative_refine',
]

WARM_START_STATUSES = (
    'accepted_as_is',
    'repaired_within_authority',
    'requires_confirmation',
    'proven_infeasible',
    'budget_exhausted',
    'stale_snapshot',
)
BUDGET_REFLOW_ORDER = ('cold', 'hot_neighborhood', 'repair')
_SOURCES = ('user_accepted', 'model_draft')
_AUTHORITY_FLAGS = ('allow_shift', 'allow_resize', 'allow_split',
                    'allow_delete', 'allow_role_change')
_DIAG_US = 1_000_000


# ---------------------------------------------------------------------------
# Strict validation helpers
# ---------------------------------------------------------------------------
def _require_nonempty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a non-empty string')
    return value


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f'{name} must be a boolean')
    return value


def _require_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'{name} must be an integer')
    return value


def _require_finite(name: str, value: Any, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f'{name} must be finite')
    if minimum is not None and number < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
    return number


def _relative_us(instant: datetime, origin: datetime) -> int:
    delta = instant - origin
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def _snapshot_id_of(kernel: Any) -> str:
    normalized = getattr(kernel, 'norm_snapshot', {}) or {}
    if isinstance(normalized, Mapping):
        value = normalized.get('snapshot_id')
        if isinstance(value, str) and value.strip():
            return value
    return ''


# ---------------------------------------------------------------------------
# Frozen warm-start contracts
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WarmStartBlock:
    """One absolute UTC sleep block of a warm-start seed."""

    start_utc: str
    end_utc: str
    role: Literal['main', 'nap'] = 'main'
    #: Stable logical block identity (survives reordering / prepended naps).
    block_id: str | None = None

    def __post_init__(self) -> None:
        start = dt(self.start_utc)
        end = dt(self.end_utc)
        if end <= start:
            raise ValueError('WarmStartBlock requires start_utc < end_utc')
        if self.role in ('strategic_nap', 'nap'):
            role = 'nap'
        elif self.role in ('main', 'main_sleep'):
            role = 'main'
        else:
            raise ValueError("WarmStartBlock.role must be 'main' or 'nap'")
        if self.block_id is not None:
            _require_nonempty_str('WarmStartBlock.block_id', self.block_id)
        object.__setattr__(self, 'start_utc', stamp(start))
        object.__setattr__(self, 'end_utc', stamp(end))
        object.__setattr__(self, 'role', role)

    @property
    def duration_us(self) -> int:
        return _relative_us(dt(self.end_utc), dt(self.start_utc))


@dataclass(frozen=True)
class WarmStartSeed:
    """Frozen warm-start seed with explicit provenance, snapshot and authority.

    Default authority is conservative: no translation, resize, split, delete
    or main-sleep identity change is permitted unless explicitly granted.
    ``pinned_block_indices`` always remain immutable regardless of flags.
    """

    seed_id: str
    source: Literal['user_accepted', 'model_draft']
    snapshot_id: str
    blocks: tuple[WarmStartBlock, ...]
    pinned_block_indices: tuple[int, ...] = ()
    allow_shift: bool = False
    allow_resize: bool = False
    allow_split: bool = False
    allow_delete: bool = False
    allow_role_change: bool = False
    min_continuous_main_minutes: float | None = None
    #: Stable block identities of pinned blocks (complements legacy indices).
    pinned_block_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty_str('WarmStartSeed.seed_id', self.seed_id)
        if self.source not in _SOURCES:
            raise ValueError(
                "WarmStartSeed.source must be 'user_accepted' or 'model_draft'")
        _require_nonempty_str('WarmStartSeed.snapshot_id', self.snapshot_id)
        if not isinstance(self.blocks, tuple):
            raise ValueError('WarmStartSeed.blocks must be a tuple')
        seen_block_ids: set[str] = set()
        for index, block in enumerate(self.blocks):
            if not isinstance(block, WarmStartBlock):
                raise ValueError(
                    f'WarmStartSeed.blocks[{index}] must be a WarmStartBlock')
            if index and (dt(block.start_utc)
                          < dt(self.blocks[index - 1].end_utc)):
                raise ValueError(
                    'WarmStartSeed.blocks must be sorted and non-overlapping')
            if block.block_id is not None:
                if block.block_id in seen_block_ids:
                    raise ValueError(
                        f'duplicate WarmStartBlock.block_id {block.block_id!r}')
                seen_block_ids.add(block.block_id)
        if not isinstance(self.pinned_block_indices, tuple):
            raise ValueError('WarmStartSeed.pinned_block_indices must be a tuple')
        seen: set[int] = set()
        for value in self.pinned_block_indices:
            index = _require_int('WarmStartSeed.pinned_block_indices', value)
            if index < 0 or index >= len(self.blocks):
                raise ValueError(
                    f'pinned block index {index} is outside seed block range')
            if index in seen:
                raise ValueError(f'duplicate pinned block index {index}')
            seen.add(index)
        if not isinstance(self.pinned_block_ids, tuple):
            raise ValueError('WarmStartSeed.pinned_block_ids must be a tuple')
        block_id_to_index: dict[str, int] = {}
        for index, block in enumerate(self.blocks):
            if block.block_id is not None:
                block_id_to_index[block.block_id] = index
        seen_ids: set[str] = set()
        for value in self.pinned_block_ids:
            block_id = _require_nonempty_str(
                'WarmStartSeed.pinned_block_ids', value)
            if block_id in seen_ids:
                raise ValueError(
                    f'duplicate pinned block id {block_id!r}')
            if block_id not in block_id_to_index:
                raise ValueError(
                    f'pinned block id {block_id!r} is not present in seed blocks')
            seen_ids.add(block_id)
        derived_indices = tuple(sorted({
            block_id_to_index[block_id] for block_id in self.pinned_block_ids}))
        if self.pinned_block_ids and not self.pinned_block_indices:
            object.__setattr__(self, 'pinned_block_indices', derived_indices)
            seen = set(derived_indices)
        elif self.pinned_block_ids and self.pinned_block_indices:
            if tuple(sorted(seen)) != derived_indices:
                raise ValueError(
                    'pinned_block_indices and pinned_block_ids disagree')
        elif self.pinned_block_indices and not self.pinned_block_ids:
            pinned_blocks = [self.blocks[index] for index in sorted(seen)]
            if all(block.block_id is not None for block in pinned_blocks):
                object.__setattr__(
                    self, 'pinned_block_ids', tuple(
                        block.block_id for block in pinned_blocks
                        if block.block_id is not None))
        for name in _AUTHORITY_FLAGS:
            _require_bool(f'WarmStartSeed.{name}', getattr(self, name))
        if self.min_continuous_main_minutes is not None:
            value = _require_finite(
                'WarmStartSeed.min_continuous_main_minutes',
                self.min_continuous_main_minutes, minimum=0.0)
            if value <= 0.0:
                raise ValueError(
                    'WarmStartSeed.min_continuous_main_minutes must be > 0')
            object.__setattr__(self, 'min_continuous_main_minutes', value)

    @property
    def authority(self) -> dict[str, bool]:
        return {name: bool(getattr(self, name)) for name in _AUTHORITY_FLAGS}


def warm_blocks_from_dicts(blocks: Sequence[Mapping[str, Any]]) -> tuple[WarmStartBlock, ...]:
    """Adapt event-search style block dicts to frozen absolute UTC blocks."""
    result = []
    for index, block in enumerate(blocks):
        role = block.get('role')
        if role in ('nap', 'strategic_nap'):
            canonical = 'nap'
        elif role in ('main', 'main_sleep'):
            canonical = 'main'
        else:
            start = dt(block['start_utc'])
            end = dt(block['end_utc'])
            canonical = ('nap' if (end - start).total_seconds() / 3600.0
                         <= NAP_MAX_HOURS else 'main')
        result.append(WarmStartBlock(
            start_utc=stamp(block['start_utc']),
            end_utc=stamp(block['end_utc']),
            role=canonical,
            block_id=block.get('block_id')))
    return tuple(sorted(result, key=lambda item: (item.start_utc, item.end_utc)))


def validate_warm_start_seed(seed: Any) -> WarmStartSeed:
    if not isinstance(seed, WarmStartSeed):
        raise TypeError('seed must be a WarmStartSeed')
    return seed


# ---------------------------------------------------------------------------
# Relocation across snapshots / delays
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WarmStartRelocation:
    seed: WarmStartSeed
    source_snapshot_id: str
    target_snapshot_id: str
    relative_plan: tuple[tuple[int, int], ...]
    executed_us: int
    clipped_block_indices: tuple[int, ...]
    dropped_block_indices: tuple[int, ...]
    clipped_pinned_block_indices: tuple[int, ...]


def relocate_warm_start_seed(
    seed: WarmStartSeed,
    kernel: FastKernel,
    *,
    target_snapshot_id: str | None = None,
) -> WarmStartRelocation:
    """Relocate absolute UTC seed blocks onto ``kernel``'s fresh snapshot view.

    Blocks are clipped to the new reference time (executed parts removed) and
    the new horizon, then converted to relative microseconds using the new
    ``kernel.t0``.  No old relative coordinates, gate outcome or final state is
    read or reused; the caller re-evaluates the returned seed on the fresh
    kernel whose snapshot history is replayed by ``FastKernel.evaluate``.
    """
    seed = validate_warm_start_seed(seed)
    if not isinstance(kernel, FastKernel):
        raise TypeError('kernel must be a FastKernel')
    target_id = (_require_nonempty_str(
        'target_snapshot_id', target_snapshot_id)
        if target_snapshot_id is not None else _snapshot_id_of(kernel))
    if not target_id:
        raise ValueError('target kernel snapshot has no snapshot_id')
    start_boundary = kernel.t0
    end_boundary = kernel.end
    new_blocks: list[WarmStartBlock] = []
    clipped: list[int] = []
    dropped: list[int] = []
    clipped_pinned: list[int] = []
    executed_us = 0
    pinned = set(seed.pinned_block_indices)
    for index, block in enumerate(seed.blocks):
        start = dt(block.start_utc)
        end = dt(block.end_utc)
        if end <= start_boundary:
            executed_us += _relative_us(end, start)
            dropped.append(index)
            continue
        clip_start = max(start, start_boundary)
        clip_end = min(end, end_boundary)
        if clip_end <= clip_start:
            dropped.append(index)
            continue
        if clip_start > start:
            executed_us += _relative_us(clip_start, start)
            clipped.append(index)
            if index in pinned:
                clipped_pinned.append(index)
        new_blocks.append(WarmStartBlock(
            start_utc=stamp(clip_start), end_utc=stamp(clip_end),
            role=block.role, block_id=block.block_id))
    pinned_new = []
    for old_index in seed.pinned_block_indices:
        if old_index in dropped:
            continue
        # All preceding kept blocks retain relative order; new index equals
        # old index minus dropped preceding blocks.
        shift = sum(1 for value in dropped if value < old_index)
        pinned_new.append(old_index - shift)
    pinned_new_ids = tuple(
        new_blocks[index].block_id for index in pinned_new
        if new_blocks[index].block_id is not None)
    if len(pinned_new_ids) != len(pinned_new):
        pinned_new_ids = ()
    relocated = WarmStartSeed(
        seed_id=seed.seed_id,
        source=seed.source,
        snapshot_id=target_id,
        blocks=tuple(new_blocks),
        pinned_block_indices=tuple(pinned_new),
        allow_shift=seed.allow_shift,
        allow_resize=seed.allow_resize,
        allow_split=seed.allow_split,
        allow_delete=seed.allow_delete,
        allow_role_change=seed.allow_role_change,
        min_continuous_main_minutes=seed.min_continuous_main_minutes,
        pinned_block_ids=pinned_new_ids,
    )
    relative_plan = tuple(sorted(
        (_relative_us(dt(block.start_utc), start_boundary),
         _relative_us(dt(block.end_utc), start_boundary))
        for block in relocated.blocks))
    return WarmStartRelocation(
        seed=relocated,
        source_snapshot_id=seed.snapshot_id,
        target_snapshot_id=target_id,
        relative_plan=relative_plan,
        executed_us=executed_us,
        clipped_block_indices=tuple(clipped),
        dropped_block_indices=tuple(dropped),
        clipped_pinned_block_indices=tuple(clipped_pinned),
    )


# ---------------------------------------------------------------------------
# Structural diagnosis
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BlockDiagnostic:
    index: int
    start_us: int
    end_us: int
    role: str
    pinned: bool
    out_of_bounds: bool
    too_short: bool
    conflict_events: tuple[str, ...]
    overlaps_blocks: tuple[int, ...]


@dataclass(frozen=True)
class StructuralDiagnostic:
    snapshot_matches: bool
    blocks: tuple[BlockDiagnostic, ...]
    conflicts: tuple[str, ...]
    out_of_bounds: tuple[int, ...]
    locked_conflicts: tuple[int, ...]
    overlaps: tuple[tuple[int, int], ...]
    too_short: tuple[int, ...]
    valid_structure: bool


def _event_spans_for_conflicts(kernel: FastKernel
                               ) -> list[tuple[int, int, str, str]]:
    spans: list[tuple[int, int, str, str]] = []
    for raw in getattr(kernel, 'events', ()) or ():
        try:
            start = _relative_us(dt(raw['start_utc']), kernel.t0)
            end = _relative_us(dt(raw['end_utc']), kernel.t0)
        except (KeyError, TypeError, ValueError):
            continue
        event_id = str(raw.get('id', 'unknown'))
        kind = str(raw.get('kind', 'event'))
        spans.append((start, end, event_id, kind))
    return spans


def diagnose_warm_start_seed(
    seed: WarmStartSeed,
    kernel: FastKernel,
    *,
    snapshot_id: str | None = None,
    max_blocks: int | None = None,
) -> StructuralDiagnostic:
    seed = validate_warm_start_seed(seed)
    current = snapshot_id if snapshot_id is not None else _snapshot_id_of(kernel)
    snapshot_matches = bool(current) and seed.snapshot_id == current
    horizon = int(kernel.horizon_us)
    event_spans = _event_spans_for_conflicts(kernel)
    pinned = set(seed.pinned_block_indices)
    blocks: list[BlockDiagnostic] = []
    conflicts: list[str] = []
    out_of_bounds: list[int] = []
    locked_conflicts: list[int] = []
    overlaps: list[tuple[int, int]] = []
    too_short: list[int] = []
    relative_blocks = []
    for index, block in enumerate(seed.blocks):
        start = _relative_us(dt(block.start_utc), kernel.t0)
        end = _relative_us(dt(block.end_utc), kernel.t0)
        relative_blocks.append((start, end))
    for index, block in enumerate(seed.blocks):
        start, end = relative_blocks[index]
        oob = start < 0 or end > horizon
        short = end - start < _MIN_BLOCK_US
        if oob:
            out_of_bounds.append(index)
        if short:
            too_short.append(index)
        event_ids: list[str] = []
        for ev_start, ev_end, ev_id, ev_kind in event_spans:
            if max(start, ev_start) < min(end, ev_end):
                label = f'{ev_kind}:{ev_id}'
                if label not in event_ids:
                    event_ids.append(label)
        # Hard spans are exactly duty + fixed commitments in the kernel.
        if max(start, 0) < min(end, horizon):
            for span_start, span_end in list(kernel.duty_us) + list(kernel.fixed_us):
                if max(start, span_start) < min(end, span_end):
                    label = f'hard_span:{span_start}:{span_end}'
                    if not any(label.endswith(f':{span_end}') for label in event_ids):
                        # Only add the anonymous label when event metadata did
                        # not already name the exact conflicting event.
                        matching_ids = [
                            ev_id for ev_start, ev_end, ev_id, _kind in event_spans
                            if max(span_start, ev_start) < min(span_end, ev_end)
                        ]
                        if not matching_ids:
                            event_ids.append(label)
        overlapping: list[int] = []
        for other_index, (other_start, other_end) in enumerate(relative_blocks):
            if other_index == index:
                continue
            if max(start, other_start) < min(end, other_end):
                overlapping.append(other_index)
                pair = (min(index, other_index), max(index, other_index))
                if pair not in overlaps:
                    overlaps.append(pair)
        conflicts_entry = []
        for label in event_ids:
            entry = f'block[{index}]:{label}'
            conflicts_entry.append(entry)
            conflicts.append(entry)
        if index in pinned and (oob or event_ids or overlapping):
            locked_conflicts.append(index)
        blocks.append(BlockDiagnostic(
            index=index,
            start_us=start,
            end_us=end,
            role=block.role,
            pinned=index in pinned,
            out_of_bounds=oob,
            too_short=short,
            conflict_events=tuple(event_ids),
            overlaps_blocks=tuple(overlapping),
        ))
    if locked_conflicts:
        locked_conflicts = sorted(set(locked_conflicts))
        for index in locked_conflicts:
            conflicts.append(f'locked_block_conflict:{index}')
    # Overlap with a pinned block is itself a locked conflict even when the
    # other block carries the structural label.
    for left, right in overlaps:
        if (left in pinned or right in pinned) and right not in locked_conflicts:
            locked_conflicts.append(right)
            conflicts.append(f'locked_block_conflict:{right}')
    limit = max_blocks if max_blocks is not None else len(seed.blocks)
    valid = (snapshot_matches and not out_of_bounds and not too_short
             and not overlaps and not conflicts
             and len(seed.blocks) <= limit and len(seed.blocks) > 0)
    return StructuralDiagnostic(
        snapshot_matches=snapshot_matches,
        blocks=tuple(blocks),
        conflicts=tuple(conflicts),
        out_of_bounds=tuple(sorted(set(out_of_bounds))),
        locked_conflicts=tuple(sorted(set(locked_conflicts))),
        overlaps=tuple(sorted(set(overlaps))),
        too_short=tuple(sorted(set(too_short))),
        valid_structure=valid,
    )


# ---------------------------------------------------------------------------
# Plan/role helpers and authorization checks
# ---------------------------------------------------------------------------
_PlanRoles = tuple[tuple[int, int, str], ...]


def _seed_plan_roles(kernel: FastKernel, seed: WarmStartSeed) -> _PlanRoles:
    values = []
    for block in seed.blocks:
        start = _relative_us(dt(block.start_utc), kernel.t0)
        end = _relative_us(dt(block.end_utc), kernel.t0)
        values.append((start, end, block.role))
    return tuple(sorted(values, key=lambda item: (item[0], item[1], item[2])))


def _plan_of(roles: Sequence[tuple[int, int, str]]
             ) -> tuple[tuple[int, int], ...]:
    return tuple((int(start), int(end)) for start, end, _role in roles)


def _roles_of(plan: Sequence[tuple[int, int]],
              roles: Sequence[str] | None = None
              ) -> tuple[tuple[int, int, str], ...]:
    ordered = sorted((int(start), int(end)) for start, end in plan)
    if roles is None:
        roles = tuple('main' for _ in ordered)
    if len(roles) != len(ordered):
        raise ValueError('role count does not match block count')
    return tuple((start, end, role)
                 for (start, end), role in zip(ordered, roles))


@dataclass(frozen=True)
class _BlockMatch:
    original: int | None
    candidate: int | None
    kind: Literal['unchanged', 'shift', 'resize', 'role_change', 'removed', 'added']


def _match_plan_roles(original: Sequence[tuple[int, int, str]],
                      candidate: Sequence[tuple[int, int, str]]
                      ) -> tuple[_BlockMatch, ...]:
    """Deterministic pairing used by both authority checks and diffs."""
    used_candidate: set[int] = set()
    matches: list[_BlockMatch] = []
    matched_original: set[int] = set()
    # 1. exact span+role first.
    for oi, (os_, oe, orole) in enumerate(original):
        for ci, (cs, ce, crole) in enumerate(candidate):
            if ci in used_candidate:
                continue
            if (os_, oe, orole) == (cs, ce, crole):
                matches.append(_BlockMatch(oi, ci, 'unchanged'))
                used_candidate.add(ci)
                matched_original.add(oi)
                break
    # 2. remaining blocks greedily by strongest overlap, then same duration
    # with smallest displacement, then deterministic indices.
    remaining_pairs = []
    for oi, (os_, oe, orole) in enumerate(original):
        if oi in matched_original:
            continue
        o_dur = oe - os_
        for ci, (cs, ce, crole) in enumerate(candidate):
            if ci in used_candidate:
                continue
            c_dur = ce - cs
            overlap = max(0, min(oe, ce) - max(os_, cs))
            same_duration = o_dur == c_dur
            if overlap <= 0 and not same_duration:
                continue
            remaining_pairs.append((
                -overlap,
                0 if orole == crole else 1,
                abs(os_ - cs) if same_duration else 0,
                oi, ci))
    remaining_pairs.sort()
    paired_original: set[int] = set()
    for _neg_overlap, _role, _dist, oi, ci in remaining_pairs:
        if oi in paired_original or ci in used_candidate:
            continue
        os_, oe, orole = original[oi]
        cs, ce, crole = candidate[ci]
        if (os_, oe) == (cs, ce):
            kind = 'unchanged' if orole == crole else 'role_change'
        elif orole != crole:
            kind = 'role_change'
        elif (oe - os_) == (ce - cs):
            kind = 'shift'
        else:
            kind = 'resize'
        matches.append(_BlockMatch(oi, ci, kind))
        paired_original.add(oi)
        used_candidate.add(ci)
    matched_candidate = set(used_candidate)
    for oi, ci in zip(range(len(original)), range(len(candidate))):
        if oi in matched_original or oi in paired_original:
            continue
        if ci in matched_candidate:
            continue
        # Pair the remaining blocks in canonical order so a boundary change
        # that does not overlap (e.g. re-anchoring) is classified as resize,
        # not as an unauthorized delete+split pair.
        os_, oe, orole = original[oi]
        cs, ce, crole = candidate[ci]
        if orole != crole:
            kind = 'role_change'
        elif (oe - os_) == (ce - cs):
            kind = 'shift'
        else:
            kind = 'resize'
        matches.append(_BlockMatch(oi, ci, kind))
        paired_original.add(oi)
        used_candidate.add(ci)
        matched_candidate.add(ci)
    for oi in range(len(original)):
        if oi not in matched_original and oi not in paired_original:
            matches.append(_BlockMatch(oi, None, 'removed'))
    for ci in range(len(candidate)):
        if ci not in used_candidate:
            matches.append(_BlockMatch(None, ci, 'added'))
    matches.sort(key=lambda item: (
        -1 if item.original is None else item.original,
        -1 if item.candidate is None else item.candidate,
        item.kind))
    return tuple(matches)


def _authority_violations(seed: WarmStartSeed,
                          original: Sequence[tuple[int, int, str]],
                          candidate: Sequence[tuple[int, int, str]]
                          ) -> tuple[str, ...]:
    pinned = set(seed.pinned_block_indices)
    violations: list[str] = []
    # A parent block overlapping more than one candidate block was split;
    # explicit split authority covers the resulting piece boundary changes.
    split_parents = {
        oi for oi, (os_, oe, _orole) in enumerate(original)
        if sum(1 for cs, ce, _crole in candidate
               if max(os_, cs) < min(oe, ce)) > 1
    }
    matches = _match_plan_roles(original, candidate)
    for match in matches:
        if match.kind == 'unchanged':
            continue
        if match.original is not None and match.original in pinned:
            violations.append(f'pinned_block_modified:{match.original}')
            continue
        if match.original is not None and match.candidate is not None:
            os_, oe, orole = original[match.original]
            cs, ce, crole = candidate[match.candidate]
            if orole != crole:
                if not seed.allow_role_change:
                    violations.append(
                        f'role_change_not_authorized:{match.original}')
                if match.kind == 'role_change' and (os_, oe) != (cs, ce):
                    if (oe - os_) == (ce - cs):
                        if not seed.allow_shift:
                            violations.append(
                                f'shift_not_authorized:{match.original}')
                    elif not seed.allow_resize:
                        violations.append(
                            f'resize_not_authorized:{match.original}')
                continue
            if (os_, oe) == (cs, ce):
                continue
            if match.original in split_parents and seed.allow_split:
                continue
            if (oe - os_) == (ce - cs):
                if not seed.allow_shift:
                    violations.append(
                        f'shift_not_authorized:{match.original}')
            else:
                if not seed.allow_resize:
                    violations.append(
                        f'resize_not_authorized:{match.original}')
        elif match.original is not None and match.candidate is None:
            if not seed.allow_delete:
                violations.append(
                    f'delete_not_authorized:{match.original}')
        elif match.original is None and match.candidate is not None:
            if not seed.allow_split:
                violations.append(
                    f'split_not_authorized:{match.candidate}')
    return tuple(dict.fromkeys(violations))


def _default_candidate_roles(
    original: Sequence[tuple[int, int, str]],
    candidate_plan: Sequence[tuple[int, int]],
) -> tuple[str, ...]:
    """Keep seed roles for fixed-topology edits; derive duration roles for splits."""
    ordered = sorted((int(start), int(end)) for start, end in candidate_plan)
    if len(ordered) == len(original):
        return tuple(role for _start, _end, role in original)
    return tuple(
        'nap' if (end - start) / _US_PER_HOUR <= NAP_MAX_HOURS else 'main'
        for start, end in ordered)


def authorized_transition_violations(
    seed: WarmStartSeed,
    kernel: FastKernel,
    candidate_plan: Sequence[tuple[int, int]],
    candidate_roles: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Public authority audit for an original seed -> candidate transition."""
    seed = validate_warm_start_seed(seed)
    original = _seed_plan_roles(kernel, seed)
    if candidate_roles is None:
        candidate_roles = _default_candidate_roles(original, candidate_plan)
    candidate = _roles_of(candidate_plan, candidate_roles)
    return _authority_violations(seed, original, candidate)


def _commitment_satisfied(roles: Sequence[tuple[int, int, str]],
                          min_continuous_main_minutes: float | None) -> bool:
    if min_continuous_main_minutes is None:
        return True
    required_us = min_continuous_main_minutes * _US_PER_MINUTE
    return any(role == 'main' and end - start >= required_us
               for start, end, role in roles)


# ---------------------------------------------------------------------------
# Diff and repair result structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SegmentDiff:
    stage: Literal['original_to_repaired', 'repaired_to_recommended']
    unchanged: tuple[tuple[int, int], ...]
    moved: tuple[tuple[tuple[int, int], tuple[int, int]], ...]
    resized: tuple[tuple[tuple[int, int], tuple[int, int]], ...]
    role_changed: tuple[tuple[tuple[int, int], tuple[int, int]], ...]
    added: tuple[tuple[int, int], ...]
    removed: tuple[tuple[int, int], ...]


def _diff_plans(stage: str,
                original: Sequence[tuple[int, int, str]],
                updated: Sequence[tuple[int, int, str]]) -> SegmentDiff:
    unchanged: list[tuple[int, int]] = []
    moved = []
    resized = []
    role_changed = []
    added = []
    removed = []
    for match in _match_plan_roles(original, updated):
        if match.original is None:
            assert match.candidate is not None
            added.append((updated[match.candidate][0],
                          updated[match.candidate][1]))
        elif match.candidate is None:
            removed.append((original[match.original][0],
                            original[match.original][1]))
        else:
            os_, oe, _orole = original[match.original]
            cs, ce, _crole = updated[match.candidate]
            if match.kind == 'unchanged':
                unchanged.append((cs, ce))
            elif match.kind == 'shift':
                moved.append(((os_, oe), (cs, ce)))
            elif match.kind == 'resize':
                resized.append(((os_, oe), (cs, ce)))
            else:
                role_changed.append(((os_, oe), (cs, ce)))
    return SegmentDiff(
        stage=stage, unchanged=tuple(unchanged), moved=tuple(moved),
        resized=tuple(resized), role_changed=tuple(role_changed),
        added=tuple(added), removed=tuple(removed))


@dataclass(frozen=True)
class RepairAttempt:
    plan: tuple[tuple[int, int], ...]
    roles: tuple[str, ...]
    source: str
    depth: int
    gate_passed: bool
    failure_codes: tuple[str, ...]
    commitment_satisfied: bool
    recommended: bool = False


@dataclass(frozen=True)
class WarmStartRepairResult:
    status: str
    reason: str
    seed: WarmStartSeed
    diagnosis: StructuralDiagnostic
    original_plan: tuple[tuple[int, int], ...]
    repaired_plan: tuple[tuple[int, int], ...] | None
    repaired_roles: tuple[str, ...] | None
    recommended_plan: tuple[tuple[int, int], ...] | None
    recommended_roles: tuple[str, ...] | None
    recommended_blocks: tuple[dict, ...] | None
    recommended_candidate: EventCandidate | None
    recommended_metrics: Any | None
    attempts: tuple[RepairAttempt, ...]
    diffs: tuple[SegmentDiff, ...]
    blocked_alternatives: tuple[tuple[str, tuple[tuple[int, int], ...], tuple[str, ...]], ...]
    unmet_commitments: tuple[str, ...]
    relaxations: tuple[str, ...]
    required_authorizations: tuple[str, ...]
    evaluations: int
    budget: int
    authority_violations: tuple[str, ...] = ()

    @property
    def is_recommended(self) -> bool:
        return self.status in ('accepted_as_is', 'repaired_within_authority')


# ---------------------------------------------------------------------------
# Deterministic neighbour generation for repair / hot refinement
# ---------------------------------------------------------------------------
def _with_block(roles: Sequence[tuple[int, int, str]], index: int,
                start: int, end: int,
                role: str | None = None) -> _PlanRoles:
    values = list(roles)
    old_start, old_end, old_role = values[index]
    values[index] = (int(start), int(end), old_role if role is None else role)
    return tuple(sorted(values, key=lambda item: (item[0], item[1], item[2])))


def _clear_busy_pieces(start: int, end: int,
                       busy: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    pieces = [(start, end)]
    for b_start, b_end in sorted(busy):
        next_pieces = []
        for p_start, p_end in pieces:
            if b_end <= p_start or b_start >= p_end:
                next_pieces.append((p_start, p_end))
                continue
            if p_start < b_start:
                next_pieces.append((p_start, min(b_start, p_end)))
            if b_end < p_end:
                next_pieces.append((max(b_end, p_start), p_end))
        pieces = next_pieces
    return [(a, b) for a, b in pieces if b - a >= _MIN_BLOCK_US]


def _free_placements(duration: int, old_start: int,
                     free_spans: Sequence[tuple[int, int]],
                     *, limit: int = 6) -> list[tuple[int, int]]:
    placements: list[tuple[int, int]] = []
    for fs, fe in free_spans:
        if fe - fs < _MIN_BLOCK_US:
            continue
        if duration <= fe - fs:
            placements.append((fs, fs + duration))
            placements.append((fe - duration, fe))
        elif duration > fe - fs:
            # A shorter candidate can be placed at either boundary.
            placements.append((fs, fe))
    placements = list(dict.fromkeys(placements))
    placements.sort(key=lambda span: (
        abs(span[0] - old_start), span[0], span[1]))
    return placements[:limit]


def _generate_repair_neighbors(
    node_roles: _PlanRoles,
    failure_codes_per_block: Sequence[tuple[str, ...]],
    block_natural_hours: Sequence[float | None],
    *,
    kernel: FastKernel,
    free_spans: Sequence[tuple[int, int]],
    original_roles: _PlanRoles,
    seed: WarmStartSeed,
    max_blocks: int,
    max_proposals: int,
    blocked: list[tuple[str, tuple[tuple[int, int], ...], tuple[str, ...]]],
    blocked_codes: set[tuple[str, tuple[tuple[int, int], ...]]],
) -> list[tuple[str, _PlanRoles]]:
    """Build deterministic ordered repair proposals around failed blocks."""
    horizon = int(kernel.horizon_us)
    busy = list(kernel.duty_us) + list(kernel.fixed_us)
    shortlist: list[tuple[str, _PlanRoles]] = []
    seen: set[tuple[tuple[int, int, str], ...]] = set()
    node_plan = _plan_of(node_roles)

    def acceptable_structure(roles: Sequence[tuple[int, int, str]]) -> bool:
        plan = _plan_of(roles)
        if not plan or len(plan) > max_blocks:
            return False
        if not _is_valid_plan(plan, free_spans, horizon, max_blocks):
            return False
        return _commitment_satisfied(roles, seed.min_continuous_main_minutes)

    def add(op: str, roles: _PlanRoles, *, note: str = '') -> None:
        roles = tuple(sorted(roles, key=lambda item: (item[0], item[1], item[2])))
        plan = _plan_of(roles)
        if plan == node_plan:
            return
        sig = (op + (':' + note if note else ''), roles)
        if sig in seen:
            return
        mirrored = tuple(plan)
        if len(shortlist) >= max_proposals:
            return
        if not acceptable_structure(roles):
            return
        violations = _authority_violations(seed, original_roles, roles)
        if violations:
            key = ('|'.join(violations), mirrored)
            if key not in blocked_codes:
                blocked_codes.add(key)
                blocked.append((op, mirrored, violations))
            return
        seen.add(sig)
        shortlist.append((op, roles))

    def add_for_block(index: int, *, codes: tuple[str, ...]) -> None:
        start, end, role = node_roles[index]
        duration = end - start
        pinned = index in set(seed.pinned_block_indices)
        old_plan = [(s, e) for s, e, _r in node_roles]
        # Eq17 / spontaneous-duration clipping (authorized resize).
        if 'eq17_planned_exceeds_spontaneous' in codes:
            natural = None
            if index < len(block_natural_hours):
                natural = block_natural_hours[index]
            candidates: list[int] = []
            if isinstance(natural, (int, float)) and math.isfinite(float(natural)):
                clip_us = int(math.floor(float(natural) * _US_PER_HOUR))
                candidates.append(clip_us)
            candidates.extend([duration - 15 * _US_PER_MINUTE,
                               duration - 30 * _US_PER_MINUTE,
                               duration - 60 * _US_PER_MINUTE])
            for candidate_duration in candidates:
                if _MIN_BLOCK_US <= candidate_duration < duration:
                    add('repair.resize.eq17',
                        _with_block(node_roles, index, start,
                                    start + candidate_duration))
                    if not pinned:
                        add('repair.resize.eq17',
                            _with_block(node_roles, index, end - candidate_duration,
                                        end))
        # Hard/busy overlap: trim to free pieces or re-anchor to free window.
        if any(code in codes for code in (
                'duty_overlap', 'fixed_commitment_overlap', 'out_of_bounds',
                'structural_conflict')) or start < 0 or end > horizon:
            for piece in _clear_busy_pieces(
                    max(0, start), min(horizon, end), busy)[:4]:
                add('repair.trim_conflict',
                    _with_block(node_roles, index, piece[0], piece[1]))
            for placement in _free_placements(duration, start, free_spans):
                add('repair.shift_free',
                    _with_block(node_roles, index, placement[0], placement[1]))
            # A shorter fit inside a free window boundary.
            for fs, fe in free_spans[:6]:
                if fe - fs >= _MIN_BLOCK_US and fe - fs < duration:
                    span_len = fe - fs
                    add('repair.shorten_free',
                        _with_block(node_roles, index, fs, fs + span_len))
                    add('repair.shorten_free',
                        _with_block(node_roles, index, fe - span_len, fe))
        # SOL hard gate / Eq18: shift / extend / shorten around failed block.
        if any(code in codes for code in (
                'sol_above_hard_gate', 'sol_eq18_min_duration')):
            for delta_minutes in (-120.0, -60.0, -30.0, -15.0,
                                  15.0, 30.0, 60.0, 120.0):
                delta = int(round(delta_minutes * _US_PER_MINUTE))
                new_start, new_end = start + delta, end + delta
                if 0 <= new_start and new_end <= horizon:
                    add('repair.shift_sol',
                        _with_block(node_roles, index, new_start, new_end))
            if 'sol_eq18_min_duration' in codes:
                min_duration = int(round(EQ18_MIN_PLAN_HOURS * _US_PER_HOUR))
                if duration < min_duration:
                    target_duration = min_duration + 15 * _US_PER_MINUTE
                    add('repair.extend_sol',
                        _with_block(node_roles, index, start,
                                    min(start + target_duration, horizon)))
                    add('repair.extend_sol',
                        _with_block(node_roles, index,
                                    max(0, end - target_duration), end))
            for delta_minutes in (-60.0, -30.0, -15.0, 15.0, 30.0, 60.0):
                delta = int(round(delta_minutes * _US_PER_MINUTE))
                if duration + delta >= _MIN_BLOCK_US:
                    add('repair.resize_sol',
                        _with_block(node_roles, index, start,
                                    min(start + duration + delta, horizon)))
                    add('repair.resize_sol',
                        _with_block(node_roles, index,
                                    max(0, end - duration - delta), end))
        # Commitment: extend a main block to the required continuous duration.
        if any(code.startswith('commitment_unmet') for code in codes):
            if seed.min_continuous_main_minutes is not None:
                required_us = int(round(
                    seed.min_continuous_main_minutes * _US_PER_MINUTE))
                if role == 'main' and duration < required_us:
                    add('repair.extend_commitment',
                        _with_block(node_roles, index, start,
                                    min(start + required_us, horizon)))
                    add('repair.extend_commitment',
                        _with_block(node_roles, index,
                                    max(0, end - required_us), end))
                    for placement in _free_placements(
                            required_us, start, free_spans, limit=4):
                        if placement[1] - placement[0] >= required_us:
                            add('repair.move_commitment',
                                _with_block(node_roles, index,
                                            placement[0], placement[1]))
        # Predecessor neighbours along the failed block chain.
        if index > 0:
            pred = index - 1
            p_start, p_end, p_role = node_roles[pred]
            p_dur = p_end - p_start
            for delta_minutes in (-30.0, -15.0, 15.0, 30.0):
                delta = int(round(delta_minutes * _US_PER_MINUTE))
                if 0 <= p_start + delta and p_end + delta <= horizon:
                    add('repair.predecessor_shift',
                        _with_block(node_roles, pred,
                                    p_start + delta, p_end + delta))
            for delta_minutes in (-30.0, -15.0, 15.0, 30.0):
                delta = int(round(delta_minutes * _US_PER_MINUTE))
                if p_dur + delta >= _MIN_BLOCK_US:
                    add('repair.predecessor_resize',
                        _with_block(node_roles, pred, p_start,
                                    min(p_end + delta, horizon)))
                    add('repair.predecessor_resize',
                        _with_block(node_roles, pred,
                                    max(0, p_start - delta), p_end))
        # Generic short local neighbourhood always available for solver nodes.
        for delta_minutes in (-30.0, -15.0, 15.0, 30.0):
            delta = int(round(delta_minutes * _US_PER_MINUTE))
            if 0 <= start + delta and end + delta <= horizon:
                add('repair.local_shift',
                    _with_block(node_roles, index, start + delta, end + delta))
        for delta_minutes in (-30.0, -15.0, 15.0, 30.0):
            delta = int(round(delta_minutes * _US_PER_MINUTE))
            if duration + delta >= _MIN_BLOCK_US:
                add('repair.local_resize',
                    _with_block(node_roles, index, start,
                                min(start + duration + delta, horizon)))
                add('repair.local_resize',
                    _with_block(node_roles, index,
                                max(0, end - duration - delta), end))

    failed_indices = [index for index, codes in
                      enumerate(failure_codes_per_block) if codes]
    if not failed_indices:
        failed_indices = list(range(len(node_roles)))
    for index in failed_indices:
        if index < len(node_roles):
            add_for_block(index, codes=tuple(failure_codes_per_block[index]))
    return shortlist


# ---------------------------------------------------------------------------
# Bounded repair engine
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _ProbeOutcome:
    evaluation: Any | None
    error: str | None
    record: _EvaluationRecord | None
    blocks: tuple[dict, ...]


def repair_warm_start_seed(
    kernel: FastKernel,
    seed: WarmStartSeed,
    *,
    budget: int = 64,
    max_blocks: int | None = None,
    max_depth: int = 2,
    max_proposals_per_node: int = 48,
    max_invalid_proposals: int = 64,
    snapshot_id: str | None = None,
) -> WarmStartRepairResult:
    """Diagnose and repair one warm-start seed within its explicit authority."""
    seed = validate_warm_start_seed(seed)
    if not isinstance(kernel, FastKernel):
        raise TypeError('kernel must be a FastKernel')
    return _repair_warm_start_seed_impl(
        kernel, seed, budget=budget, max_blocks=max_blocks,
        max_depth=max_depth, max_proposals_per_node=max_proposals_per_node,
        max_invalid_proposals=max_invalid_proposals, snapshot_id=snapshot_id)


def _repair_warm_start_seed_impl(
    kernel: Any,
    seed: WarmStartSeed,
    *,
    budget: int = 64,
    max_blocks: int | None = None,
    max_depth: int = 2,
    max_proposals_per_node: int = 48,
    max_invalid_proposals: int = 64,
    snapshot_id: str | None = None,
) -> WarmStartRepairResult:
    seed = validate_warm_start_seed(seed)
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError('budget must be a positive integer')
    if max_depth < 0 or max_proposals_per_node < 1 or max_invalid_proposals < 0:
        raise ValueError('invalid repair limit')
    target_snapshot = snapshot_id if snapshot_id is not None else _snapshot_id_of(kernel)
    diagnosis = diagnose_warm_start_seed(
        seed, kernel, snapshot_id=target_snapshot, max_blocks=max_blocks)
    original_plan_roles = _seed_plan_roles(kernel, seed)
    original_plan = _plan_of(original_plan_roles)
    original_roles = tuple(role for _s, _e, role in original_plan_roles)

    def empty_result(status: str, reason: str, **kwargs) -> WarmStartRepairResult:
        unmet = ()
        relaxations = ()
        if seed.min_continuous_main_minutes is not None:
            unmet = (f'min_continuous_main_minutes:'
                     f'{seed.min_continuous_main_minutes:g}',)
            free = _free_spans(kernel)
            max_span = max((end - start for start, end in free), default=0)
            relaxations = (
                f'reduce min_continuous_main_minutes to '
                f'{max_span / _US_PER_MINUTE:g} (longest free window)',)
        return WarmStartRepairResult(
            status=status,
            reason=reason,
            seed=seed,
            diagnosis=diagnosis,
            original_plan=original_plan,
            repaired_plan=None,
            repaired_roles=None,
            recommended_plan=None,
            recommended_roles=None,
            recommended_blocks=None,
            recommended_candidate=None,
            recommended_metrics=None,
            attempts=kwargs.pop('attempts', ()),
            diffs=(),
            blocked_alternatives=kwargs.pop('blocked_alternatives', ()),
            unmet_commitments=unmet,
            relaxations=relaxations,
            required_authorizations=kwargs.pop('required_authorizations', ()),
            evaluations=kwargs.pop('evaluations', 0),
            budget=budget,
            authority_violations=kwargs.pop('authority_violations', ()),
        )

    if not diagnosis.snapshot_matches:
        return empty_result(
            'stale_snapshot',
            f'seed snapshot {seed.snapshot_id!r} does not match current '
            f'snapshot {target_snapshot!r}')

    horizon = int(kernel.horizon_us)
    free_spans = _free_spans(kernel)
    limit_blocks = max_blocks if max_blocks is not None else max(8, len(seed.blocks))
    # Certificate-based infeasibility: impossible geometry independent of any
    # edit authority (e.g. required 6 h continuous main sleep but every legal
    # free window is shorter than 6 h).
    if seed.min_continuous_main_minutes is not None:
        required_us = int(round(seed.min_continuous_main_minutes * _US_PER_MINUTE))
        longest = max((end - start for start, end in free_spans), default=0)
        if longest < required_us:
            return empty_result(
                'proven_infeasible',
                f'no legal free window can hold continuous main sleep of '
                f'{seed.min_continuous_main_minutes:g} min '
                f'(longest free window {longest / _US_PER_MINUTE:g} min)')
    if not free_spans and seed.blocks:
        return empty_result('proven_infeasible', 'no free window exists')

    # Shared probe evaluation: unique plan evaluations consume budget only;
    # failed nodes stay in attempts/blocked lists and never enter a pool.
    cache: dict[tuple[tuple[int, int], ...], _ProbeOutcome] = {}
    evaluated_count = 0
    budget_exhausted = False

    def probe(plan: tuple[tuple[int, int], ...],
              source: str) -> _ProbeOutcome | None:
        nonlocal evaluated_count, budget_exhausted
        if plan in cache:
            return cache[plan]
        if evaluated_count >= budget:
            budget_exhausted = True
            return None
        blocks = _blocks_from_plan(
            plan, kernel.t0, kernel.profile.get('home_timezone', 'UTC'))
        evaluated_count += 1
        try:
            evaluation = kernel.evaluate(blocks)
        except ValueError as exc:
            record = _record_from_evaluation(
                plan, blocks, source, error=str(exc))
            outcome = _ProbeOutcome(evaluation=None, error=str(exc),
                                    record=record, blocks=blocks)
        else:
            record = _record_from_evaluation(
                plan, blocks, source, evaluation)
            outcome = _ProbeOutcome(evaluation=evaluation, error=None,
                                    record=record, blocks=blocks)
        cache[plan] = outcome
        return outcome

    blocked: list[tuple[str, tuple[tuple[int, int], ...], tuple[str, ...]]] = []
    blocked_codes: set[tuple[str, tuple[tuple[int, int], ...]]] = set()
    attempts: list[RepairAttempt] = []

    def finish_accepted(plan: tuple[tuple[int, int], ...],
                        roles: _PlanRoles, source: str,
                        outcome: _ProbeOutcome,
                        status: str) -> WarmStartRepairResult:
        assert outcome.record is not None
        assert outcome.record.metrics is not None
        metrics = outcome.record.metrics
        candidate = EventCandidate(
            plan=plan, blocks=outcome.blocks, metrics=metrics, source=source)
        role_tuple = tuple(role for _s, _e, role in roles)
        repaired_plan = None if status == 'accepted_as_is' else plan
        repaired_roles = None if status == 'accepted_as_is' else role_tuple
        diffs: list[SegmentDiff] = []
        if repaired_plan is not None:
            diffs.append(_diff_plans('original_to_repaired',
                                     original_plan_roles, roles))
        # Recommendation is always re-checked against the original seed.
        violations = _authority_violations(seed, original_plan_roles, roles)
        if violations:
            return WarmStartRepairResult(
                status='requires_confirmation',
                reason='recommended plan would exceed explicit authority: '
                       + ', '.join(violations),
                seed=seed, diagnosis=diagnosis,
                original_plan=original_plan,
                repaired_plan=repaired_plan,
                repaired_roles=repaired_roles,
                recommended_plan=None, recommended_roles=None,
                recommended_blocks=None, recommended_candidate=None,
                recommended_metrics=None,
                attempts=tuple(attempts), diffs=tuple(diffs),
                blocked_alternatives=tuple(blocked[:max_invalid_proposals]),
                unmet_commitments=(), relaxations=(),
                required_authorizations=violations,
                evaluations=evaluated_count, budget=budget,
                authority_violations=violations)
        diffs.append(_diff_plans(
            'repaired_to_recommended',
            roles if repaired_plan is not None else original_plan_roles,
            roles))
        return WarmStartRepairResult(
            status=status,
            reason=('seed passes structure, physiology gate and commitments'
                    if status == 'accepted_as_is' else
                    f'repaired within explicit authority after '
                    f'{len(attempts)} probe(s)'),
            seed=seed, diagnosis=diagnosis,
            original_plan=original_plan,
            repaired_plan=repaired_plan,
            repaired_roles=repaired_roles,
            recommended_plan=plan,
            recommended_roles=role_tuple,
            recommended_blocks=outcome.blocks,
            recommended_candidate=candidate,
            recommended_metrics=metrics,
            attempts=tuple(attempts), diffs=tuple(diffs),
            blocked_alternatives=tuple(blocked[:max_invalid_proposals]),
            unmet_commitments=(), relaxations=(),
            required_authorizations=(),
            evaluations=evaluated_count, budget=budget)

    # Node queue: deterministic breadth-first over (plan, roles).
    from collections import deque
    queue: deque[tuple[_PlanRoles, int, str]] = deque()
    queue.append((original_plan_roles, 0, 'seed'))
    visited: set[tuple[tuple[int, int, str], ...]] = set()
    generated_count = 0
    max_total_nodes = max(64, budget * 8, max_proposals_per_node * 4)
    invalid_proposals = 0

    while queue:
        roles, depth, source = queue.popleft()
        canonical_roles = tuple(sorted(
            roles, key=lambda item: (item[0], item[1], item[2])))
        if canonical_roles in visited:
            continue
        visited.add(canonical_roles)
        plan = _plan_of(canonical_roles)
        structure_ok = (len(plan) <= limit_blocks
                        and _is_valid_plan(plan, free_spans, horizon,
                                           limit_blocks))
        outcome: _ProbeOutcome | None = None
        codes_per_block: list[tuple[str, ...]] = [
            () for _ in canonical_roles]
        block_natural: list[float | None] = [None for _ in canonical_roles]
        if structure_ok:
            outcome = probe(plan, source)
            if outcome is None:
                break
            if outcome.error is not None:
                gate_passed = False
                flat = (f'invalid_plan: {outcome.error}',)
                codes_per_block = [(flat[0],) for _ in canonical_roles]
            elif outcome.evaluation is not None:
                evaluation = outcome.evaluation
                gate_passed = bool(evaluation.gate_passed)
                block_natural = [
                    (None if value is None or not math.isfinite(float(value))
                     else float(value))
                    for value in evaluation.block_spontaneous_hours]
                if gate_passed:
                    codes_per_block = [() for _ in canonical_roles]
                else:
                    codes_per_block = [
                        tuple(codes or ())
                        for codes in evaluation.block_failure_codes]
            else:
                gate_passed = False
                codes_per_block = [('invalid_plan: missing evaluation',)] * len(canonical_roles)
        else:
            gate_passed = False
            # Structural failure labels drive the repair generators; every
            # offending block carries its diagnosis label.
            structural_codes: list[list[str]] = [
                [] for _ in canonical_roles]
            for index in diagnosis.out_of_bounds if canonical_roles == original_plan_roles else []:
                structural_codes[index].append('out_of_bounds')
            for diag_block in diagnosis.blocks:
                if canonical_roles == original_plan_roles:
                    index = diag_block.index
                    if diag_block.conflict_events:
                        for event in diag_block.conflict_events:
                            if event.startswith('duty'):
                                structural_codes[index].append('duty_overlap')
                            elif event.startswith('fixed'):
                                structural_codes[index].append('fixed_commitment_overlap')
                            else:
                                structural_codes[index].append('structural_conflict')
                    if diag_block.too_short:
                        structural_codes[index].append('too_short')
                    if diag_block.overlaps_blocks:
                        structural_codes[index].append('block_overlap')
            for index in range(len(canonical_roles)):
                if not structural_codes[index] and any(
                        max(0, canonical_roles[index][0]) < min(horizon, canonical_roles[index][1])
                        and any(max(canonical_roles[index][0], a)
                                < min(canonical_roles[index][1], b)
                                for a, b in list(kernel.duty_us) + list(kernel.fixed_us))
                        for _ in [0]):
                    structural_codes[index].append('duty_overlap')
            if not any(structural_codes):
                structural_codes = [['structural_conflict']
                                    for _ in canonical_roles]
            codes_per_block = [tuple(dict.fromkeys(codes))
                               for codes in structural_codes]

        commit_ok = _commitment_satisfied(
            canonical_roles, seed.min_continuous_main_minutes)
        flat_codes = tuple(dict.fromkeys(
            code for block_codes in codes_per_block for code in block_codes))
        if not commit_ok:
            # Mark main blocks short of the continuous commitment as failed
            # nodes for generating extension/move neighbours.
            if seed.min_continuous_main_minutes is not None:
                required_us = int(round(
                    seed.min_continuous_main_minutes * _US_PER_MINUTE))
                updated_codes = [list(codes) for codes in codes_per_block]
                for index, (start, end, role) in enumerate(canonical_roles):
                    if role == 'main' and end - start < required_us:
                        updated_codes[index].append('commitment_unmet')
                codes_per_block = [tuple(dict.fromkeys(codes))
                                   for codes in updated_codes]
                flat_codes = tuple(dict.fromkeys(
                    code for block_codes in codes_per_block
                    for code in block_codes))

        accepted = (structure_ok and outcome is not None
                    and outcome.error is None
                    and outcome.evaluation is not None
                    and outcome.evaluation.gate_passed and commit_ok)
        if accepted:
            attempts.append(RepairAttempt(
                plan=plan,
                roles=tuple(role for _s, _e, role in canonical_roles),
                source=source, depth=depth, gate_passed=True,
                failure_codes=(), commitment_satisfied=True,
                recommended=True))
            status = ('accepted_as_is' if plan == original_plan
                      and canonical_roles == original_plan_roles
                      else 'repaired_within_authority')
            return finish_accepted(plan, canonical_roles, source, outcome,
                                   status)
        attempts.append(RepairAttempt(
            plan=plan,
            roles=tuple(role for _s, _e, role in canonical_roles),
            source=source, depth=depth, gate_passed=gate_passed,
            failure_codes=flat_codes if flat_codes else (
                () if gate_passed else ('unknown_gate_failure',)),
            commitment_satisfied=commit_ok,
            recommended=False))

        if depth < max_depth and generated_count < max_total_nodes:
            neighbors = _generate_repair_neighbors(
                canonical_roles,
                codes_per_block,
                block_natural,
                kernel=kernel,
                free_spans=free_spans,
                original_roles=original_plan_roles,
                seed=seed,
                max_blocks=limit_blocks,
                max_proposals=max_proposals_per_node,
                blocked=blocked,
                blocked_codes=blocked_codes)
            for op, neighbor_roles in neighbors:
                canonical_neighbor = tuple(sorted(
                    neighbor_roles,
                    key=lambda item: (item[0], item[1], item[2])))
                if canonical_neighbor in visited:
                    continue
                generated_count += 1
                if generated_count >= max_total_nodes:
                    break
                queue.append((canonical_neighbor, depth + 1, op))
        invalid_proposals = len(blocked)
        if invalid_proposals >= max_invalid_proposals:
            blocked_codes.clear()
            break

    unmet = ()
    relaxations = ()
    if seed.min_continuous_main_minutes is not None:
        unmet = (f'min_continuous_main_minutes:'
                 f'{seed.min_continuous_main_minutes:g}',)
        longest = max((end - start for start, end in free_spans), default=0)
        relaxations = (
            f'reduce min_continuous_main_minutes to '
            f'{longest / _US_PER_MINUTE:g} (longest free window)',)

    # Distinguish budget exhaustion from authority confirmation and proof.
    if budget_exhausted:
        # If the only remaining way forward is blocked by authority, make that
        # explicit even when the evaluation budget also ran low.
        if blocked and not queue:
            required = sorted({violation for _op, _plan, violations in blocked
                               for violation in violations})
            return WarmStartRepairResult(
                status='requires_confirmation',
                reason='only unauthorized edit paths remain: '
                       + ', '.join(required),
                seed=seed, diagnosis=diagnosis,
                original_plan=original_plan,
                repaired_plan=None, repaired_roles=None,
                recommended_plan=None, recommended_roles=None,
                recommended_blocks=None, recommended_candidate=None,
                recommended_metrics=None,
                attempts=tuple(attempts), diffs=(),
                blocked_alternatives=tuple(blocked[:max_invalid_proposals]),
                unmet_commitments=unmet, relaxations=relaxations,
                required_authorizations=tuple(required),
                evaluations=evaluated_count, budget=budget)
        return WarmStartRepairResult(
            status='budget_exhausted',
            reason=f'repair evaluation budget {budget} exhausted before a '
                   'qualifying plan was found',
            seed=seed, diagnosis=diagnosis,
            original_plan=original_plan,
            repaired_plan=None, repaired_roles=None,
            recommended_plan=None, recommended_roles=None,
            recommended_blocks=None, recommended_candidate=None,
            recommended_metrics=None,
            attempts=tuple(attempts), diffs=(),
            blocked_alternatives=tuple(blocked[:max_invalid_proposals]),
            unmet_commitments=unmet, relaxations=relaxations,
            required_authorizations=(),
            evaluations=evaluated_count, budget=budget)

    if blocked:
        required = tuple(sorted({
            violation for _op, _plan, violations in blocked
            for violation in violations}))
        return WarmStartRepairResult(
            status='requires_confirmation',
            reason='repair requires explicit authorization for: '
                   + ', '.join(required),
            seed=seed, diagnosis=diagnosis,
            original_plan=original_plan,
            repaired_plan=None, repaired_roles=None,
            recommended_plan=None, recommended_roles=None,
            recommended_blocks=None, recommended_candidate=None,
            recommended_metrics=None,
            attempts=tuple(attempts), diffs=(),
            blocked_alternatives=tuple(blocked[:max_invalid_proposals]),
            unmet_commitments=unmet, relaxations=relaxations,
            required_authorizations=required,
            evaluations=evaluated_count, budget=budget)

    # Queue exhausted under the bounded neighborhood and no unauthorized path
    # was found. Without a structural infeasibility certificate this is only
    # "not found in this bounded deterministic pass", never proof of
    # infeasibility, so report budget_exhausted rather than proven_infeasible.
    if diagnosis.locked_conflicts:
        required = tuple(
            f'locked_block_conflict:{index}'
            for index in diagnosis.locked_conflicts)
        return WarmStartRepairResult(
            status='requires_confirmation',
            reason='pinned block conflicts with hard facts; explicit '
                   'confirmation required before moving it',
            seed=seed, diagnosis=diagnosis,
            original_plan=original_plan,
            repaired_plan=None, repaired_roles=None,
            recommended_plan=None, recommended_roles=None,
            recommended_blocks=None, recommended_candidate=None,
            recommended_metrics=None,
            attempts=tuple(attempts), diffs=(),
            blocked_alternatives=(),
            unmet_commitments=unmet, relaxations=relaxations,
            required_authorizations=required,
            evaluations=evaluated_count, budget=budget)
    return WarmStartRepairResult(
        status='budget_exhausted',
        reason='bounded deterministic repair queue exhausted without a '
               'qualifying plan (no structural infeasibility certificate)',
        seed=seed, diagnosis=diagnosis,
        original_plan=original_plan,
        repaired_plan=None, repaired_roles=None,
        recommended_plan=None, recommended_roles=None,
        recommended_blocks=None, recommended_candidate=None,
        recommended_metrics=None,
        attempts=tuple(attempts), diffs=(),
        blocked_alternatives=(),
        unmet_commitments=unmet, relaxations=relaxations,
        required_authorizations=(),
        evaluations=evaluated_count, budget=budget)


# ---------------------------------------------------------------------------
# Authorized hot-neighborhood enumeration
# ---------------------------------------------------------------------------
def enumerate_authorized_hot_neighbors(
    kernel: FastKernel,
    seed: WarmStartSeed,
    base_plan: Sequence[tuple[int, int]],
    *,
    config: EventSearchConfig | None = None,
    base_roles: Sequence[str] | None = None,
) -> tuple[tuple[str, tuple[tuple[int, int], ...]], ...]:
    """Deterministic discrete neighbours still within the seed's authority."""
    config = config or EventSearchConfig()
    original = _seed_plan_roles(kernel, seed)
    plan_roles = _roles_of(base_plan, base_roles)
    original_plan = _plan_of(original)
    if not base_roles:
        # Preserve role identity from original when the base topology matches.
        if len(plan_roles) == len(original):
            plan_roles = tuple(
                (start, end, original[index][2])
                for index, (start, end, _role) in enumerate(plan_roles))
    result: list[tuple[str, tuple[tuple[int, int], ...]]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for operator, neighbor_plan in _operator_neighbors(
            _plan_of(plan_roles), _free_spans(kernel), kernel, config):
        if neighbor_plan == original_plan or neighbor_plan in seen:
            continue
        violations = authorized_transition_violations(
            seed, kernel, neighbor_plan)
        if violations:
            continue
        seen.add(neighbor_plan)
        result.append((operator, neighbor_plan))
    return tuple(result)


# ---------------------------------------------------------------------------
# Budget ledger and integrated warm-start search
# ---------------------------------------------------------------------------
class _BudgetLedger:
    def __init__(self, kernel: FastKernel, total_budget: int,
                 *, intent_fn=None):
        self.kernel = kernel
        self.total_budget = total_budget
        self.intent_fn = intent_fn
        self.records: dict[tuple[tuple[int, int], ...], _EvaluationRecord] = {}
        self.raw: dict[tuple[tuple[int, int], ...], Any] = {}
        self.errors: dict[tuple[tuple[int, int], ...], str | None] = {}
        self.order: list[tuple[tuple[int, int], ...]] = []
        self.phase_used = {'cold': 0, 'hot_neighborhood': 0, 'repair': 0}
        self.phase_reserved = {'cold': 0, 'hot_neighborhood': 0, 'repair': 0}
        self.valid: dict[tuple[tuple[int, int], ...], _EvaluationRecord] = {}

    def evaluate(self, plan: tuple[tuple[int, int], ...], source: str,
                 phase: str, allowance: int) -> _EvaluationRecord | None:
        if plan in self.records:
            return self.records[plan]
        if len(self.records) >= self.total_budget:
            return None
        if self.phase_used[phase] >= allowance:
            return None
        blocks = _blocks_from_plan(
            plan, self.kernel.t0,
            self.kernel.profile.get('home_timezone', 'UTC'))
        raw_evaluation = None
        try:
            raw_evaluation = self.kernel.evaluate(blocks)
            record = _record_from_evaluation(
                plan, blocks, source, raw_evaluation)
            self.raw[plan] = raw_evaluation
            self.errors[plan] = None
        except ValueError as exc:
            record = _record_from_evaluation(
                plan, blocks, source, error=str(exc))
            self.raw[plan] = None
            self.errors[plan] = str(exc)
        if (record.gate_passed and self.intent_fn is not None
                and raw_evaluation is not None):
            record = replace(
                record,
                intent_objective=tuple(float(value) for value in
                                       self.intent_fn(raw_evaluation)))
        self.records[plan] = record
        self.order.append(plan)
        self.phase_used[phase] += 1
        # Repair probes are generator-only unless explicitly promoted after a
        # full commitment/authority check; cold/hot gate-passing plans enter.
        if record.gate_passed and phase != 'repair':
            self.valid[plan] = record
        return record


@dataclass(frozen=True)
class _WarmSeedOutcome:
    seed_index: int
    repair_result: WarmStartRepairResult | None
    skipped_reason: str | None


def _derive_budget_split(config: EventSearchConfig
                         ) -> tuple[dict[str, int], int]:
    total = config.max_evaluations
    hot = config.hot_neighborhood_reserved_evaluations
    repair = config.repair_reserved_evaluations
    cold = config.cold_reserved_evaluations
    if cold == 0:
        cold = max(0, total - hot - repair)
    reserved = {'cold': cold, 'hot_neighborhood': hot, 'repair': repair}
    return reserved, total - sum(reserved.values())


def run_warm_start_search(
    kernel: FastKernel,
    *,
    initial_blocks: Sequence[Sequence[Mapping]] = (),
    warm_seeds: Sequence[WarmStartSeed] = (),
    config: EventSearchConfig | None = None,
    landscape: Any | None = None,
) -> EventSearchResult:
    """Run cold search plus repair / hot-neighbour warm starts with reserved budgets."""
    if not isinstance(kernel, FastKernel):
        raise TypeError('kernel must be a FastKernel')
    config = config or EventSearchConfig(
        max_evaluations=max(240, 1),
        cold_reserved_evaluations=0,
        hot_neighborhood_reserved_evaluations=0,
        repair_reserved_evaluations=0)
    started = time.perf_counter()
    from .landscape import (SchedulingLandscape, geometry_from_kernel,
                            intent_objective_for_evaluation,
                            validate_landscape)
    if landscape is not None and not isinstance(landscape, SchedulingLandscape):
        raise TypeError('landscape must be a SchedulingLandscape or None')
    landscape_geometry = None
    intent_fn = None
    if landscape is not None:
        landscape_geometry = geometry_from_kernel(kernel)
        validate_landscape(landscape, landscape_geometry)
        intent_fn = (lambda evaluation: intent_objective_for_evaluation(
            evaluation, landscape, landscape_geometry))
    reserved, unallocated = _derive_budget_split(config)
    # Fixed reflow order: unused hot/repair reservations become additional
    # cold allowance; any cold leftover then flows hot -> repair. Duplicate or
    # invalid warm seeds consume nothing and can never squeeze cold search.
    cold_allowance = reserved['cold'] + unallocated
    hot_allowance = reserved['hot_neighborhood']
    repair_allowance = reserved['repair']
    total_budget = config.max_evaluations
    ledger = _BudgetLedger(kernel, total_budget, intent_fn=intent_fn)
    free_spans = _free_spans(kernel)
    horizon_us = int(kernel.horizon_us)
    timezone_name = kernel.profile.get('home_timezone', 'UTC')
    intent_by_plan: dict[tuple[tuple[int, int], ...], tuple[float, float, float]] = {}
    archive = (ParetoArchive(
        objective_fn=lambda candidate: intent_by_plan[candidate.plan],
        dimensions=3) if landscape is not None else ParetoArchive())
    invalid_warm_proposals = 0
    warm_results: list[WarmStartRepairResult] = []
    processed_seeds: list[tuple[WarmStartSeed, WarmStartRepairResult]] = []
    hot_candidates: dict[tuple[tuple[int, int], ...], str] = {}
    skipped_seeds = 0

    # 1. Repair phase -------------------------------------------------------
    seeds_list = list(warm_seeds)
    if len(seeds_list) > config.max_warm_seeds:
        skipped_seeds += len(seeds_list) - config.max_warm_seeds
        seeds_list = seeds_list[:config.max_warm_seeds]
    seen_seed_keys: set[tuple] = set()
    for seed_index, seed in enumerate(seeds_list):
        validate_warm_start_seed(seed)
        seed_plan = _plan_of(_seed_plan_roles(kernel, seed))
        key = (seed.snapshot_id, seed_plan, seed.pinned_block_indices,
               seed.pinned_block_ids, tuple(sorted(seed.authority.items())),
               seed.min_continuous_main_minutes)
        if key in seen_seed_keys:
            skipped_seeds += 1
            continue
        seen_seed_keys.add(key)
        remaining_repair = repair_allowance - ledger.phase_used['repair']
        if remaining_repair <= 0:
            break

        class _KernelProxy:
            def __init__(self, inner, ledger_obj):
                self._inner = inner
                self._ledger = ledger_obj

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def evaluate(self, blocks):
                from .event_search import _plan_from_blocks
                plan = _plan_from_blocks(blocks, self._inner.t0)
                record = self._ledger.evaluate(
                    plan, 'repair-probe', 'repair', repair_allowance)
                if record is None:
                    raise _RepairBudgetExhausted()
                raw = self._ledger.raw.get(plan)
                if raw is None:
                    raise ValueError(self._ledger.errors.get(plan) or 'invalid')
                return raw

        try:
            repair_result = _repair_warm_start_seed_impl(
                _KernelProxy(kernel, ledger), seed,
                budget=max(1, repair_allowance - ledger.phase_used['repair']),
                max_blocks=config.max_blocks,
                max_invalid_proposals=config.max_invalid_repair_proposals)
        except _RepairBudgetExhausted:
            repair_result = None
        if repair_result is None:
            break
        warm_results.append(repair_result)
        processed_seeds.append((seed, repair_result))
        invalid_warm_proposals += len(repair_result.blocked_alternatives)
        if repair_result.recommended_plan is not None:
            recommended = repair_result.recommended_plan
            record = ledger.records.get(recommended)
            if (record is not None and record.gate_passed
                    and record.metrics is not None):
                ledger.valid[recommended] = record
                hot_candidates[recommended] = (
                    f'warm-{seed_index + 1}:{repair_result.status}')

    # 2. Hot-neighbour phase ------------------------------------------------
    hot_event_config = config
    for seed, repair_result in processed_seeds:
        if repair_result.recommended_plan is None:
            continue
        base_roles = repair_result.recommended_roles
        neighbors = enumerate_authorized_hot_neighbors(
            kernel, seed, repair_result.recommended_plan,
            config=hot_event_config, base_roles=base_roles)
        for operator, plan in neighbors:
            remaining_hot = hot_allowance - ledger.phase_used['hot_neighborhood']
            if remaining_hot <= 0:
                break
            if plan in ledger.records:
                continue
            record = ledger.evaluate(plan, f'hot:{operator}',
                                     'hot_neighborhood', hot_allowance)
            if record is None:
                break
            if record.gate_passed:
                hot_candidates[plan] = f'hot:{operator}'
        if ledger.phase_used['hot_neighborhood'] >= hot_allowance:
            break

    # 3. Cold phase (receive unused repair/hot budgets first) --------------
    cold_extra = ((repair_allowance - ledger.phase_used['repair'])
                  + (hot_allowance - ledger.phase_used['hot_neighborhood']))
    cold_allowance = min(cold_allowance + cold_extra,
                         total_budget - len(ledger.records))
    # If repair exhausted all shared budget already, cold allowance is zero.
    cold_allowance = max(0, cold_allowance)
    cold_before = ledger.phase_used['cold']

    def cold_probe(plan: tuple[tuple[int, int], ...], source: str
                   ) -> tuple[_EvaluationRecord | None, _ProbeOutcome | None]:
        out_of_budget = (ledger.phase_used['cold'] >= cold_allowance
                         or len(ledger.records) >= total_budget)
        record = ledger.evaluate(plan, source, 'cold', cold_allowance)
        if record is None:
            return None, None
        blocks = _blocks_from_plan(plan, kernel.t0, timezone_name)
        outcome = _ProbeOutcome(
            evaluation=ledger.raw.get(plan),
            error=ledger.errors.get(plan),
            record=record, blocks=blocks)
        return record, outcome

    # Seed phase for cold search (deterministic initial/seeds).
    seeds = _initial_seeds(kernel, initial_blocks, config=config)
    for name, plan in seeds:
        if ledger.phase_used['cold'] >= cold_allowance:
            break
        if plan in ledger.records:
            continue
        if plan and _is_valid_plan(plan, free_spans, horizon_us,
                                   config.max_blocks):
            cold_probe(plan, name)
    expanded: set[tuple[tuple[int, int], ...]] = set()
    while ledger.phase_used['cold'] < cold_allowance \
            and len(ledger.records) < total_budget:
        if landscape is not None:
            parents = _select_parents(
                ledger.valid, expanded, config.parents_per_round,
                objective_of=lambda record: record.intent_objective,
                dimensions=3)
        else:
            parents = _select_parents(
                ledger.valid, expanded, config.parents_per_round)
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
            if ledger.phase_used['cold'] >= cold_allowance:
                break
            if plan in ledger.records:
                continue
            progressed = True
            source = operator
            if config.clip_to_spontaneous:
                # Delegate EQ17 clip handling to legacy evaluate semantics.
                record, outcome = cold_probe(plan, source)
                if (record is not None and outcome is not None
                        and record.failure_codes
                        == ('eq17_planned_exceeds_spontaneous',)
                        and outcome.evaluation is not None):
                    clipped = _clip_plan_eq17(
                        plan, outcome.evaluation,
                        free_spans, horizon_us, config.max_blocks)
                    if (clipped is not None and clipped != plan
                            and clipped not in ledger.records
                            and ledger.phase_used['cold'] < cold_allowance):
                        cold_probe(clipped, f'{source}+clip')
            else:
                cold_probe(plan, source)
        if not progressed:
            continue

    # Merge warm recommended and hot candidates into the ledger valid pool.
    for plan, source in sorted(hot_candidates.items()):
        if plan in ledger.valid:
            current = ledger.records[plan]
            ledger.records[plan] = replace(current, source=source)
            ledger.valid[plan] = ledger.records[plan]

    # Build archive and final views over every gate-passing evaluated plan.
    valid_pool = dict(ledger.valid)
    for plan in sorted(valid_pool):
        record = valid_pool[plan]
        if record.metrics is None:
            continue
        if record.intent_objective is not None:
            intent_by_plan[plan] = record.intent_objective
        archive.add(EventCandidate(
            plan=plan, blocks=record.blocks, metrics=record.metrics,
            source=record.source,
            intent_waking_hours=(None if record.intent_objective is None
                                 else record.intent_objective[0])))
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
    # Effective shares include fixed-order reflow: unused warm reserves went
    # back to cold first; cold -> hot -> repair is the documented fixed order.
    used_cold = ledger.phase_used['cold']
    used_hot = ledger.phase_used['hot_neighborhood']
    used_repair = ledger.phase_used['repair']
    budget_accounting = (
        ('cold', cold_allowance, used_cold),
        ('hot_neighborhood', hot_allowance, used_hot),
        ('repair', repair_allowance, used_repair),
    )
    return EventSearchResult(
        frontier=frontier,
        balanced=policy_picks['balanced'],
        policy_picks=policy_picks,
        evaluations=len(ledger.records),
        gate_passing_evaluations=sum(
            1 for record in ledger.records.values() if record.gate_passed),
        failed_evaluations=sum(
            1 for record in ledger.records.values() if not record.gate_passed),
        elapsed_seconds=time.perf_counter() - started,
        seed_count=len(seeds),
        operator_evaluations={name: 0 for name in
                              ('shift', 'resize', 'insert_delete', 'split_merge')},
        operator_valid={name: 0 for name in
                        ('shift', 'resize', 'insert_delete', 'split_merge')},
        max_evaluations=config.max_evaluations,
        valid_pool=valid_candidates,
        free_window_count=len(free_spans),
        warm_start_results=tuple(warm_results),
        budget_accounting=budget_accounting,
        invalid_warm_proposals=invalid_warm_proposals + skipped_seeds,
        landscape_guided=landscape is not None,
    )


class _RepairBudgetExhausted(Exception):
    pass


def _clip_plan_eq17(plan: tuple[tuple[int, int], ...], evaluation: Any,
                    free_spans: Sequence[tuple[int, int]], horizon_us: int,
                    max_blocks: int) -> tuple[tuple[int, int], ...] | None:
    clipped: list[tuple[int, int]] = []
    for index, ((block_start, block_end), codes, natural_hours) in enumerate(
            zip(plan, evaluation.block_failure_codes,
                evaluation.block_spontaneous_hours)):
        if ('eq17_planned_exceeds_spontaneous' in (codes or ())
                and natural_hours is not None
                and math.isfinite(float(natural_hours))):
            max_duration = int(math.floor(float(natural_hours) * _US_PER_HOUR))
            clipped_end = min(block_end, block_start + max_duration)
            if clipped_end - block_start < _MIN_BLOCK_US:
                return None
            clipped.append((block_start, clipped_end))
        else:
            clipped.append((block_start, block_end))
    candidate = tuple(sorted(clipped))
    if candidate == plan:
        return None
    if not _is_valid_plan(candidate, free_spans, horizon_us, max_blocks):
        return None
    return candidate


# ---------------------------------------------------------------------------
# Continuous cooperative refinement (fixed topology, cliff guard)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CooperativeRefinementConfig:
    max_evaluations: int = 50
    finite_difference_minutes: float = 5.0
    initial_step_minutes: float = 30.0
    min_step_minutes: float = 1.0
    max_iterations: int = 8
    max_backtracks: int = 4
    guard_max_exceedance_hours: float | None = None
    guard_min_reserve_score: float | None = None
    preserve_initial_guards: bool = True
    min_improvement: float = 1e-9

    def __post_init__(self):
        if (isinstance(self.max_evaluations, bool)
                or not isinstance(self.max_evaluations, int)
                or self.max_evaluations < 1):
            raise ValueError('max_evaluations must be >= 1')
        for name in ('finite_difference_minutes', 'initial_step_minutes',
                     'min_step_minutes'):
            value = _require_finite(name, getattr(self, name), minimum=0.0)
            if value <= 0.0:
                raise ValueError(f'{name} must be > 0')
        if self.min_step_minutes > self.initial_step_minutes:
            raise ValueError('min_step_minutes must be <= initial_step_minutes')
        for name in ('max_iterations', 'max_backtracks'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if self.guard_max_exceedance_hours is not None:
            _require_finite('guard_max_exceedance_hours',
                            self.guard_max_exceedance_hours, minimum=0.0)
        if self.guard_min_reserve_score is not None:
            _require_finite('guard_min_reserve_score',
                            self.guard_min_reserve_score, minimum=0.0)
        _require_bool('preserve_initial_guards', self.preserve_initial_guards)
        _require_finite('min_improvement', self.min_improvement, minimum=0.0)


@dataclass(frozen=True)
class RefinementStep:
    iteration: int
    kind: str
    step_fraction: float
    accepted: bool
    plan: tuple[tuple[int, int], ...]
    objective: float | None
    gate_passed: bool
    exceedance_hours: float | None
    reserve_score_end: float | None
    reason: str
    evaluation_index: int


@dataclass(frozen=True)
class CooperativeRefinementResult:
    status: str
    reason: str
    initial_plan: tuple[tuple[int, int], ...]
    best_plan: tuple[tuple[int, int], ...] | None
    initial_objective: float | None
    best_objective: float | None
    initial_metrics: Any | None
    best_metrics: Any | None
    evaluations: int
    budget: int
    iterations: int
    pinned_block_indices: tuple[int, ...]
    steps: tuple[RefinementStep, ...]
    cliff_rejections: int
    eq17_clips: int
    best_blocks: tuple[dict, ...] | None
    improved: bool


def preference_weighted_waking_hours(
    kernel: FastKernel,
    evaluation: Any,
    landscape: Any | None = None,
) -> float:
    """Intent-weighted off-duty waking hours for one evaluated candidate."""
    if landscape is None:
        return float(evaluation.w_eff)
    from .landscape import (
        CandidateObservation, WakingSample, _preference_weighted_hours_for_landscape,
        geometry_from_kernel, validate_landscape,
    )
    geometry = geometry_from_kernel(kernel)
    validate_landscape(landscape, geometry)
    samples = tuple(
        WakingSample(start_us=int(start), end_us=int(end), rt_ms=float(rt))
        for start, end, rt in zip(
            evaluation.sample_starts_us, evaluation.sample_ends_us,
            evaluation.sample_rt_ms))
    observation = CandidateObservation(
        candidate_id='refinement-evaluation',
        plan=((0, max(1, int(kernel.horizon_us))),),
        gate_passed=bool(evaluation.gate_passed),
        w_eff=float(evaluation.w_eff),
        exceedance_hours=float(evaluation.supra_exceedance_hours),
        reserve_score_end=float(evaluation.reserve_score[-1]),
        samples=samples,
        source='cooperative-refinement')
    return float(_preference_weighted_hours_for_landscape(
        observation, landscape, geometry))


def _free_spans_for_blocks(kernel: FastKernel,
                           plan: Sequence[tuple[int, int]]
                           ) -> list[tuple[int, int]]:
    free_spans = _free_spans(kernel)
    assigned: list[tuple[int, int]] = []
    for index, (start, end) in enumerate(plan):
        containing = None
        for span_index, (fs, fe) in enumerate(free_spans):
            if fs <= start and end <= fe:
                containing = (fs, fe)
                break
        if containing is None:
            raise ValueError(f'block {index} does not lie inside a free window')
        assigned.append(containing)
    return assigned


def continuous_cooperative_refine(
    kernel: FastKernel,
    initial_plan: Sequence[tuple[int, int]] | WarmStartSeed,
    *,
    landscape: Any | None = None,
    config: CooperativeRefinementConfig | None = None,
    pinned_block_indices: Sequence[int] | None = None,
) -> CooperativeRefinementResult:
    """Fixed-topology deterministic cooperative polish with cliff guardrails."""
    if not isinstance(kernel, FastKernel):
        raise TypeError('kernel must be a FastKernel')
    config = config or CooperativeRefinementConfig()
    if config.max_evaluations < 1:
        raise ValueError('max_evaluations must be >= 1')
    pinned: tuple[int, ...]
    if isinstance(initial_plan, WarmStartSeed):
        seed = validate_warm_start_seed(initial_plan)
        current_snapshot = _snapshot_id_of(kernel)
        if seed.snapshot_id != current_snapshot:
            raise ValueError('seed snapshot does not match kernel snapshot')
        roles_plan = _seed_plan_roles(kernel, seed)
        plan0 = _plan_of(roles_plan)
        if pinned_block_indices is None:
            pinned = seed.pinned_block_indices
        else:
            pinned = tuple(int(index) for index in pinned_block_indices)
    else:
        plan0 = tuple(sorted((int(a), int(b)) for a, b in initial_plan))
        pinned = tuple(int(index) for index in (pinned_block_indices or ()))
    if not plan0:
        raise ValueError('initial plan must not be empty')
    for start, end in plan0:
        if end - start < _MIN_BLOCK_US:
            raise ValueError('initial plan blocks must be >= 15 minutes')
    if pinned:
        if len(set(pinned)) != len(pinned):
            raise ValueError('duplicate pinned block index')
        for index in pinned:
            if index < 0 or index >= len(plan0):
                raise ValueError('pinned block index out of range')
        pinned = tuple(sorted(pinned))
    pinned_set = set(pinned)
    horizon_us = int(kernel.horizon_us)
    free_spans = _free_spans(kernel)
    spans = _free_spans_for_blocks(kernel, plan0)
    timezone_name = kernel.profile.get('home_timezone', 'UTC')
    evaluated: dict[tuple[tuple[int, int], ...], tuple[Any, _EvaluationRecord]] = {}
    steps: list[RefinementStep] = []
    seq = [0]
    budget = config.max_evaluations

    def evaluate_plan(plan: tuple[tuple[int, int], ...], source: str
                      ) -> tuple[Any | None, _EvaluationRecord | None]:
        if plan in evaluated:
            return evaluated[plan]
        if len(evaluated) >= budget:
            return None, None
        blocks = _blocks_from_plan(plan, kernel.t0, timezone_name)
        try:
            evaluation = kernel.evaluate(blocks)
        except ValueError as exc:
            record = _record_from_evaluation(
                plan, blocks, source, error=str(exc))
            evaluated[plan] = (None, record)  # type: ignore[assignment]
            return None, record
        record = _record_from_evaluation(plan, blocks, source, evaluation)
        evaluated[plan] = (evaluation, record)
        return evaluation, record

    objective_initial_eval, initial_record = evaluate_plan(plan0, 'refine:initial')
    if objective_initial_eval is None or not objective_initial_eval.gate_passed:
        return CooperativeRefinementResult(
            status='initial_infeasible',
            reason='initial plan does not pass the physical validity gate',
            initial_plan=plan0, best_plan=None,
            initial_objective=None, best_objective=None,
            initial_metrics=(None if initial_record is None
                             else initial_record.metrics),
            best_metrics=None, evaluations=len(evaluated), budget=budget,
            iterations=0, pinned_block_indices=pinned, steps=(),
            cliff_rejections=0, eq17_clips=0, best_blocks=None,
            improved=False)

    initial_objective = preference_weighted_waking_hours(
        kernel, objective_initial_eval, landscape)
    initial_metrics = _metrics_from_evaluation(objective_initial_eval)
    guard_max = (config.guard_max_exceedance_hours
                 if config.guard_max_exceedance_hours is not None
                 else (float(objective_initial_eval.supra_exceedance_hours)
                       if config.preserve_initial_guards else None))
    guard_min = (config.guard_min_reserve_score
                 if config.guard_min_reserve_score is not None
                 else (float(objective_initial_eval.reserve_score[-1])
                       if config.preserve_initial_guards else None))

    def guard_ok(evaluation: Any) -> tuple[bool, str]:
        if not evaluation.gate_passed:
            codes = tuple(sorted({
                code for block_codes in evaluation.block_failure_codes
                for code in (block_codes or ())}))
            return False, 'gate:' + ','.join(codes)
        if guard_max is not None and (
                float(evaluation.supra_exceedance_hours) > guard_max + 1e-9):
            return False, 'fatigue_guard'
        if guard_min is not None and (
                float(evaluation.reserve_score[-1]) < guard_min - 1e-9):
            return False, 'reserve_guard'
        return True, 'ok'

    def project_plan(x_plan: tuple[tuple[int, int], ...],
                     deltas: Sequence[int]) -> tuple[tuple[int, int], ...] | None:
        if len(deltas) != 2 * len(x_plan):
            raise ValueError('coordinate delta length mismatch')
        result = list(x_plan)
        # Pinned coordinates are immutable.
        for index in range(len(x_plan)):
            if index in pinned_set:
                continue
            start0, end0 = x_plan[index]
            span_start, span_end = spans[index]
            prev_end = result[index - 1][1] if index > 0 else span_start
            next_start = result[index + 1][0] if index + 1 < len(x_plan) else span_end
            lo = max(span_start, prev_end)
            hi = min(span_end, next_start)
            desired_start = start0 + int(deltas[2 * index])
            desired_end = end0 + int(deltas[2 * index + 1])
            if hi - lo < _MIN_BLOCK_US:
                # Neighbours are fixed in this pass; cannot project inside gap.
                return None
            new_start = min(max(desired_start, lo), hi - _MIN_BLOCK_US)
            new_end = min(max(desired_end, new_start + _MIN_BLOCK_US), hi)
            if new_end - new_start < _MIN_BLOCK_US:
                return None
            result[index] = (new_start, new_end)
        # Verify pinned blocks are literally untouched.
        for index in pinned:
            if result[index] != x_plan[index]:
                return None
        return tuple(result)

    def objective_of(evaluation: Any) -> float:
        return preference_weighted_waking_hours(kernel, evaluation, landscape)

    current_plan = plan0
    current_eval = objective_initial_eval
    current_obj = initial_objective
    best_eval = objective_initial_eval
    best_metrics = initial_metrics
    best_obj = initial_objective
    best_blocks: tuple[dict, ...] | None = tuple(
        dict(block) for block in _blocks_from_plan(plan0, kernel.t0, timezone_name))
    cliff_rejections = 0
    eq17_clips = 0
    iterations = 0
    budget_exhausted = False
    no_improvement = False
    free_coords = [index for index in range(len(plan0))
                   if index not in pinned_set]

    def evaluate_step(plan: tuple[tuple[int, int], ...], kind: str,
                      iteration: int, fraction: float
                      ) -> tuple[Any | None, float | None, str, int]:
        nonlocal budget_exhausted
        before = len(evaluated)
        evaluation, record = evaluate_plan(plan, f'refine:{kind}')
        if evaluation is None and record is not None:
            # Invalid plan (ValueError) cannot occur after projection.
            steps.append(RefinementStep(
                iteration=iteration, kind=kind, step_fraction=fraction,
                accepted=False, plan=plan, objective=None,
                gate_passed=False, exceedance_hours=None,
                reserve_score_end=None,
                reason=f'invalid:{record.failure_codes}', evaluation_index=before))
            return None, None, 'invalid', before
        if record is None or evaluation is None:
            budget_exhausted = True
            return None, None, 'budget', before
        obj = objective_of(evaluation)
        return evaluation, obj, 'ok', before

    for iteration in range(config.max_iterations):
        if budget_exhausted or len(evaluated) >= budget:
            break
        # Finite-difference projected gradient over free block endpoints.
        gradients: dict[int, float] = {}
        eps_us = int(round(config.finite_difference_minutes * _US_PER_MINUTE))
        for coordinate in [2 * i + offset for i in free_coords
                           for offset in (0, 1)]:
            if budget_exhausted or len(evaluated) >= budget:
                break
            block_index, offset = divmod(coordinate, 2)
            # Forward difference with projection; if the projection clips or
            # the step hits a cliff, also probe the backward direction.
            probe_values: list[tuple[float, float]] = []
            for direction in (1, -1):
                if budget_exhausted or len(evaluated) >= budget:
                    break
                deltas = [0] * (2 * len(current_plan))
                deltas[coordinate] = direction * eps_us
                projected = project_plan(current_plan, deltas)
                if projected is None or projected == current_plan:
                    continue
                actual = (projected[block_index][offset]
                          - current_plan[block_index][offset])
                if actual == 0:
                    continue
                evaluation, obj, status, eval_index = evaluate_step(
                    projected, 'finite_difference', iteration, 0.0)
                if status == 'budget':
                    break
                if evaluation is not None and obj is not None:
                    ok, reason = guard_ok(evaluation)
                    if ok:
                        probe_values.append(
                            (direction * (obj - current_obj) / abs(actual)
                             * _US_PER_MINUTE, float(actual)))
                    else:
                        cliff_rejections += 1
                        steps.append(RefinementStep(
                            iteration=iteration, kind='finite_difference',
                            step_fraction=0.0, accepted=False,
                            plan=projected, objective=obj,
                            gate_passed=bool(evaluation.gate_passed),
                            exceedance_hours=float(
                                evaluation.supra_exceedance_hours),
                            reserve_score_end=float(evaluation.reserve_score[-1]),
                            reason=reason, evaluation_index=eval_index))
                # One side of a finite difference is enough when feasible; if
                # forward feasible use it for deterministic lower cost.
                if probe_values:
                    break
            if probe_values:
                # Prefer forward finite difference if feasible, otherwise the
                # backward difference already collected.
                gradient = probe_values[0][0]
                gradients[coordinate] = gradient
            else:
                gradients[coordinate] = 0.0
        if budget_exhausted or len(evaluated) >= budget:
            break
        if not gradients or all(abs(value) <= 1e-12
                                for value in gradients.values()):
            no_improvement = True
            break
        # Cooperative direction: scale all free coordinates together so the
        # largest finite-difference slope maps to initial_step_minutes.
        max_abs = max(abs(value) for value in gradients.values())
        direction_delta = [0] * (2 * len(current_plan))
        step_us = config.initial_step_minutes * _US_PER_MINUTE
        for coordinate, gradient in gradients.items():
            scaled = gradient / max_abs if max_abs > 0 else 0.0
            direction_delta[coordinate] = int(round(scaled * step_us))
        if all(delta == 0 for delta in direction_delta):
            no_improvement = True
            break
        accepted_this_round = False
        fraction = 1.0
        for backtrack in range(config.max_backtracks + 1):
            if budget_exhausted or len(evaluated) >= budget:
                break
            trial_deltas = [int(round(delta * fraction))
                            for delta in direction_delta]
            trial_plan = project_plan(current_plan, trial_deltas)
            if trial_plan is None or trial_plan == current_plan:
                fraction *= 0.5
                if fraction < config.min_step_minutes / config.initial_step_minutes:
                    break
                continue
            evaluation, obj, status, eval_index = evaluate_step(
                trial_plan, 'line_search', iteration, fraction)
            if status == 'budget':
                break
            if evaluation is None or obj is None:
                cliff_rejections += 1
                fraction *= 0.5
                if fraction < config.min_step_minutes / config.initial_step_minutes:
                    break
                continue
            ok, reason = guard_ok(evaluation)
            if not ok and reason.startswith('gate:'):
                # Eq 17 clipping pull-back for non-pinned offending blocks.
                if 'eq17_planned_exceeds_spontaneous' in reason and evaluation is not None:
                    clipped = _clip_plan_eq17(
                        trial_plan, evaluation, free_spans, horizon_us,
                        max(len(trial_plan), 1))
                    if clipped is not None:
                        clipped = tuple(
                            clipped[i] if i not in pinned_set else current_plan[i]
                            for i in range(len(current_plan)))
                        if tuple(clipped) != trial_plan:
                            clip_eval, clip_obj, clip_status, clip_index = evaluate_step(
                                tuple(clipped), 'eq17_clip', iteration, fraction)
                            if clip_status == 'ok' and clip_eval is not None \
                                    and clip_obj is not None:
                                clip_ok, clip_reason = guard_ok(clip_eval)
                                if clip_ok:
                                    steps.append(RefinementStep(
                                        iteration=iteration, kind='eq17_clip',
                                        step_fraction=fraction, accepted=True,
                                        plan=tuple(clipped), objective=clip_obj,
                                        gate_passed=True,
                                        exceedance_hours=float(
                                            clip_eval.supra_exceedance_hours),
                                        reserve_score_end=float(
                                            clip_eval.reserve_score[-1]),
                                        reason='eq17_clipped',
                                        evaluation_index=clip_index))
                                    if clip_obj > current_obj + config.min_improvement:
                                        eq17_clips += 1
                                        current_plan = tuple(clipped)
                                        current_eval = clip_eval
                                        current_obj = clip_obj
                                        accepted_this_round = True
                                        if clip_obj > best_obj + config.min_improvement:
                                            best_obj = clip_obj
                                            best_eval = clip_eval
                                            best_metrics = _metrics_from_evaluation(clip_eval)
                                            best_blocks = tuple(dict(block) for block in
                                                                _blocks_from_plan(current_plan, kernel.t0, timezone_name))
                                        if len(evaluated) >= budget:
                                            budget_exhausted = True
                                        break
                                    else:
                                        cliff_rejections += 1
                                    break
            if not ok:
                cliff_rejections += 1
                steps.append(RefinementStep(
                    iteration=iteration, kind='line_search',
                    step_fraction=fraction, accepted=False, plan=trial_plan,
                    objective=obj, gate_passed=bool(evaluation.gate_passed),
                    exceedance_hours=float(evaluation.supra_exceedance_hours),
                    reserve_score_end=float(evaluation.reserve_score[-1]),
                    reason=reason, evaluation_index=eval_index))
                fraction *= 0.5
                if fraction < config.min_step_minutes / config.initial_step_minutes:
                    break
                continue
            if obj <= current_obj + config.min_improvement:
                steps.append(RefinementStep(
                    iteration=iteration, kind='line_search',
                    step_fraction=fraction, accepted=False, plan=trial_plan,
                    objective=obj, gate_passed=True,
                    exceedance_hours=float(evaluation.supra_exceedance_hours),
                    reserve_score_end=float(evaluation.reserve_score[-1]),
                    reason='no_objective_gain', evaluation_index=eval_index))
                cliff_rejections += 1
                fraction *= 0.5
                if fraction < config.min_step_minutes / config.initial_step_minutes:
                    break
                continue
            steps.append(RefinementStep(
                iteration=iteration, kind='line_search',
                step_fraction=fraction, accepted=True, plan=trial_plan,
                objective=obj, gate_passed=True,
                exceedance_hours=float(evaluation.supra_exceedance_hours),
                reserve_score_end=float(evaluation.reserve_score[-1]),
                reason='accepted', evaluation_index=eval_index))
            current_plan = trial_plan
            current_eval = evaluation
            current_obj = obj
            accepted_this_round = True
            if obj > best_obj + config.min_improvement:
                best_obj = obj
                best_eval = evaluation
                best_metrics = _metrics_from_evaluation(evaluation)
                best_blocks = tuple(
                    dict(block) for block in
                    _blocks_from_plan(current_plan, kernel.t0, timezone_name))
            if len(evaluated) >= budget:
                budget_exhausted = True
            break
        if not accepted_this_round:
            no_improvement = True
            break
        iterations += 1

    if budget_exhausted and best_obj > initial_objective + config.min_improvement:
        status = 'budget_exhausted'
        reason = f'improved until evaluation budget {budget} was exhausted'
    elif budget_exhausted:
        status = 'budget_exhausted'
        reason = f'evaluation budget {budget} exhausted without improvement'
    elif best_obj > initial_objective + config.min_improvement:
        status = 'improved'
        reason = f'objective improved by {best_obj - initial_objective:.6g}'
    else:
        status = 'no_improvement'
        reason = ('bounded cooperative search found no feasible improving '
                  'step' if no_improvement or not budget_exhausted
                  else 'no improvement')
    improved = best_obj > initial_objective + config.min_improvement
    return CooperativeRefinementResult(
        status=status,
        reason=reason,
        initial_plan=plan0,
        best_plan=(current_plan if improved else plan0),
        initial_objective=initial_objective,
        best_objective=best_obj,
        initial_metrics=initial_metrics,
        best_metrics=best_metrics,
        evaluations=len(evaluated),
        budget=budget,
        iterations=iterations,
        pinned_block_indices=pinned,
        steps=tuple(steps),
        cliff_rejections=cliff_rejections,
        eq17_clips=eq17_clips,
        best_blocks=(best_blocks if improved else tuple(
            dict(block) for block in _blocks_from_plan(plan0, kernel.t0, timezone_name))),
        improved=improved)
