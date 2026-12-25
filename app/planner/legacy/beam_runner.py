"""Archived Stage 1-3 ``beam`` main-sleep search (historical comparison only).

Do not import from production code.  This runner is loaded lazily only when an
explicit legacy experiment selects ``search_backend='beam'``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from app.evaluation import evaluate_sleep_plan

from ..pareto import EvaluatedPlan, metrics_from_report
from .actions import MainSleepActionExpander, StrategicNapActionExpander, WindowActionExpander
from .context import PlacedSleep, PlannerContext, stamp_instant
from .refine import refine_candidates
from .search import (blocks_signature, run_beam_search,
                     select_pareto_diverse, select_refinement_targets)

MAIN_SLEEP_ROLE = 'main'


@dataclass(frozen=True)
class LegacyBeamOutput:
    evaluated: Tuple[EvaluatedPlan, ...]
    stats: Dict[str, Any]


def _blocks_to_dicts(blocks: Sequence[PlacedSleep],
                     home_timezone: str) -> Tuple[Dict[str, Any], ...]:
    ordered = sorted(blocks, key=lambda block: (block.start, block.end))
    result = []
    for index, block in enumerate(ordered):
        prefix = ('main-sleep' if block.role == MAIN_SLEEP_ROLE
                  else 'strategic-nap')
        result.append({
            'id': f'{prefix}-{index + 1}',
            'start_utc': stamp_instant(block.start),
            'end_utc': stamp_instant(block.end),
            'role': block.role,
            'timezone': home_timezone,
        })
    return tuple(result)


def _select_for_evaluation(
    context: PlannerContext,
    blocks_list: Sequence[Tuple[PlacedSleep, ...]],
    limit: int,
) -> List[Tuple[PlacedSleep, ...]]:
    by_signature: Dict[Tuple[Tuple[Any, ...], ...], Tuple[PlacedSleep, ...]] = {}
    proxy_items = []
    for blocks in blocks_list:
        signature = blocks_signature(blocks)
        if signature in by_signature:
            continue
        by_signature[signature] = blocks
        proxy, _ = context.plan_proxy(blocks)
        proxy_items.append((signature, proxy))
    selected = select_pareto_diverse(proxy_items, limit)
    return [by_signature[signature] for signature, _ in selected]


def run_legacy_beam_plan(
    timeline_snapshot: Dict[str, Any],
    *,
    reference_time_utc: str,
    horizon_hours: float,
    physiology_config: Any,
    beam_width: int,
    scan_step_minutes: float,
    refine_top_k: int,
    refine_rounds: int,
    max_evaluated_candidates: int,
    action_expanders: Sequence[WindowActionExpander],
    enable_sleep_inertia: bool,
) -> LegacyBeamOutput:
    """Run the archived deterministic three-stage beam planner."""
    context = PlannerContext(
        timeline_snapshot, reference_time_utc=reference_time_utc,
        horizon_hours=horizon_hours, physiology_config=physiology_config,
        scan_step_minutes=scan_step_minutes)
    expanders: Tuple[WindowActionExpander, ...] = (
        MainSleepActionExpander(), StrategicNapActionExpander()
    ) + tuple(action_expanders)
    beam_output = run_beam_search(context, expanders, beam_width=beam_width)

    stage1_candidates: List[Tuple[PlacedSleep, ...]] = []
    seen_stage1 = set()
    for state in beam_output.terminals:
        signature = blocks_signature(state.blocks)
        if signature not in seen_stage1:
            seen_stage1.add(signature)
            stage1_candidates.append(tuple(sorted(
                state.blocks, key=lambda item: (item.start, item.end))))
    targets = select_refinement_targets(beam_output.terminals, refine_top_k)
    refinement = refine_candidates(context, targets, rounds=refine_rounds)
    stage1_signatures = {blocks_signature(blocks) for blocks in stage1_candidates}

    candidate_pool: List[Tuple[PlacedSleep, ...]] = []
    seen_pool = set()
    for blocks in list(stage1_candidates) + list(refinement.candidates):
        signature = blocks_signature(blocks)
        if signature not in seen_pool:
            seen_pool.add(signature)
            candidate_pool.append(blocks)

    selected_blocks = _select_for_evaluation(
        context, candidate_pool, max_evaluated_candidates)
    evaluated: List[EvaluatedPlan] = []
    invalid = 0
    for blocks in selected_blocks:
        block_dicts = _blocks_to_dicts(blocks, context.home_timezone)
        report = evaluate_sleep_plan(
            timeline_snapshot, [dict(block) for block in block_dicts],
            reference_time_utc=stamp_instant(context.reference_time),
            horizon_hours=context.horizon_hours,
            physiology_config=physiology_config,
            enable_sleep_inertia=enable_sleep_inertia)
        if report.validity_gate.passed is not True:
            invalid += 1
            continue
        source = 'stage1' if blocks_signature(blocks) in stage1_signatures else 'refined'
        evaluated.append(EvaluatedPlan(
            blocks=block_dicts, report=report,
            metrics=metrics_from_report(report), source=source))

    stats = {
        'free_window_count': len(context.free_windows),
        'stage1_expanded_count': beam_output.expanded_count,
        'stage1_terminal_count': len(stage1_candidates),
        'refinement_proposals': refinement.proposals,
        'refinement_accepted': refinement.accepted,
        'refined_candidate_count': refinement.accepted,
        'deduplicated_candidates': len(candidate_pool),
        'evaluated_candidates': len(selected_blocks),
        'stage3_truncated_count': max(0, len(candidate_pool) - len(selected_blocks)),
        'invalid_candidates': invalid,
        'valid_candidates': len(evaluated),
    }
    return LegacyBeamOutput(evaluated=tuple(evaluated), stats=stats)
