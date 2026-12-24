"""Three-stage deterministic Layer 3 planning pipeline."""
from typing import Any, Dict, List, Sequence, Tuple

from app.evaluation import evaluate_sleep_plan

from .actions import MainSleepActionExpander, StrategicNapActionExpander, WindowActionExpander
from .constants import (DEFAULT_BEAM_WIDTH, DEFAULT_HORIZON_HOURS,
                        DEFAULT_MAX_EVALUATED_CANDIDATES,
                        DEFAULT_REFINE_ROUNDS, DEFAULT_REFINE_TOP_K,
                        DEFAULT_SCAN_STEP_MINUTES, MAIN_SLEEP_ROLE)
from .context import PlacedSleep, PlannerContext, stamp_instant
from .models import PlannerCandidate, PlannerResult, PlannerStats
from .pareto import (EvaluatedPlan, extract_frontier, metrics_from_report,
                     min_max_normalize, select_policy_picks, utopia_distance)
from .refine import refine_candidates
from .search import (blocks_signature, run_beam_search,
                     select_pareto_diverse, select_refinement_targets)


def _blocks_to_dicts(blocks: Sequence[PlacedSleep], home_timezone: str) -> Tuple[Dict[str, Any], ...]:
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


def _select_for_evaluation(context: PlannerContext, blocks_list: Sequence[Tuple[PlacedSleep, ...]],
                           limit: int) -> List[Tuple[PlacedSleep, ...]]:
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


def plan_sleep_schedules(
    timeline_snapshot: Dict[str, Any],
    *,
    reference_time_utc: str,
    horizon_hours: float = DEFAULT_HORIZON_HOURS,
    physiology_config: Any = None,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    scan_step_minutes: float = DEFAULT_SCAN_STEP_MINUTES,
    refine_top_k: int = DEFAULT_REFINE_TOP_K,
    refine_rounds: int = DEFAULT_REFINE_ROUNDS,
    max_evaluated_candidates: int = DEFAULT_MAX_EVALUATED_CANDIDATES,
    action_expanders: Sequence[WindowActionExpander] = (),
    enable_sleep_inertia: bool = True,
) -> PlannerResult:
    """Plan main-sleep **Sleep Block**s and select Pareto policy points.

    The solver is fully deterministic and uses Layer 1 public APIs
    (``advance_ump``, Eq 2 SOL, Eq 3 duration) for Stage 1/2 screening, then
    runs the authoritative Layer 2 ``evaluate_sleep_plan`` on surviving
    candidates in Stage 3. It imports only public Layer 1 / Layer 2 APIs and
    never seeds the passive instinctive baseline into the solver pool.

    Parameters
    ----------
    timeline_snapshot:
        Layer 1/2 Timeline snapshot dictionary.
    reference_time_utc:
        ISO-8601 **Reference Time** anchoring the planning horizon.
    horizon_hours:
        Forward **Planning Horizon** length (default 120 h).
    physiology_config:
        Optional Layer 1 physiological configuration passed through to
        Layer 2 verification.
    beam_width:
        Stage 1 beam width (prefix Pareto diversity pruning cap).
    scan_step_minutes:
        Stage 1 onset scan grid inside each free window (15-30 min).
    refine_top_k:
        Number of Stage 1 terminal candidates sent to Stage 2 refinement.
    refine_rounds:
        Stage 2 coordinate-shift rounds (1-2).
    max_evaluated_candidates:
        Cap on deduplicated candidates sent to exhaustive Layer 2 evaluation.
    action_expanders:
        Extra Stage 1 window action expanders mounted alongside main sleep
        and the default joint causal **Strategic Nap** branch.
    enable_sleep_inertia:
        Whether Layer 2 verification enables the calibrated McCauley et al.
        (2024) sleep-inertia overlay (default ``True``; pass ``False`` to
        explicitly disable it).
    """
    if beam_width < 1:
        raise ValueError('beam_width must be at least 1')
    if refine_top_k < 0:
        raise ValueError('refine_top_k must be nonnegative')
    if refine_rounds < 0:
        raise ValueError('refine_rounds must be nonnegative')
    if max_evaluated_candidates < 1:
        raise ValueError('max_evaluated_candidates must be at least 1')
    if not isinstance(enable_sleep_inertia, bool):
        raise ValueError('enable_sleep_inertia must be boolean')

    context = PlannerContext(
        timeline_snapshot, reference_time_utc=reference_time_utc,
        horizon_hours=horizon_hours, physiology_config=physiology_config,
        scan_step_minutes=scan_step_minutes)

    # Stage 1: physics-pruned progressive beam search.
    expanders: Tuple[WindowActionExpander, ...] = (
        MainSleepActionExpander(), StrategicNapActionExpander()) + tuple(action_expanders)
    beam_output = run_beam_search(context, expanders, beam_width=beam_width)

    # Stage 2: deterministic local boundary refinement of top K terminals.
    stage1_candidates: List[Tuple[PlacedSleep, ...]] = []
    seen_stage1 = set()
    for state in beam_output.terminals:
        signature = blocks_signature(state.blocks)
        if signature not in seen_stage1:
            seen_stage1.add(signature)
            stage1_candidates.append(tuple(sorted(state.blocks,
                                                  key=lambda item: (item.start, item.end))))
    targets = select_refinement_targets(beam_output.terminals, refine_top_k)
    refinement = refine_candidates(context, targets, rounds=refine_rounds)
    stage1_signatures = {blocks_signature(blocks) for blocks in stage1_candidates}

    # Keep every deduplicated Stage 1 terminal plus any Stage 2 variants.
    candidate_pool: List[Tuple[PlacedSleep, ...]] = []
    seen_pool = set()
    for blocks in list(stage1_candidates) + list(refinement.candidates):
        signature = blocks_signature(blocks)
        if signature not in seen_pool:
            seen_pool.add(signature)
            candidate_pool.append(blocks)

    # Stage 3: authoritative Layer 2 verification + Pareto/Utopia selection.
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

    frontier = extract_frontier(evaluated)
    normalized = min_max_normalize([plan.objective for plan in frontier])
    distances = [utopia_distance(row) for row in normalized]
    entries = sorted(zip(frontier, normalized, distances), key=lambda item: item[0].signature)
    sorted_frontier = [item[0] for item in entries]
    sorted_normalized = [item[1] for item in entries]
    sorted_distances = [item[2] for item in entries]
    picks = select_policy_picks(sorted_frontier, sorted_normalized)

    candidates: Tuple[PlannerCandidate, ...] = tuple(
        PlannerCandidate(
            blocks=plan.blocks, report=plan.report, metrics=plan.metrics,
            normalized_metrics=normalized_row, utopia_distance=distance,
            source=plan.source)
        for plan, normalized_row, distance in zip(sorted_frontier, sorted_normalized,
                                                  sorted_distances))

    def _pick(name: str):
        index = picks.get(name)
        return None if index is None else candidates[index]

    stats = PlannerStats(
        free_window_count=len(context.free_windows),
        stage1_expanded_count=beam_output.expanded_count,
        stage1_terminal_count=len(stage1_candidates),
        refinement_proposals=refinement.proposals,
        refinement_accepted=refinement.accepted,
        refined_candidate_count=refinement.accepted,
        deduplicated_candidates=len(candidate_pool),
        evaluated_candidates=len(selected_blocks),
        stage3_truncated_count=max(0, len(candidate_pool) - len(selected_blocks)),
        invalid_candidates=invalid,
        valid_candidates=len(evaluated),
        frontier_size=len(candidates),
        beam_width=beam_width,
        scan_step_minutes=float(scan_step_minutes),
        refine_top_k=refine_top_k,
        refine_rounds=refine_rounds,
        max_evaluated_candidates=max_evaluated_candidates,
    )
    metadata = {
        'schema_version': 'rooster-planner-v1',
        'policy_selection': '4d_minmax_utopia_knee',
        'objective_dimensions': (
            'off_duty_waking_quality', 'reserve_score',
            'circadian_cpd_mean_hours', 'habit_commitment_alignment'),
        'weff_metric': 'waking_quality.w_eff',
        'reserve_metric': 'recovery_curve.reserve_score[-1]',
        'cpd_metric': 'circadian_alignment.mean_cpd_hours (minimize)',
        'habit_metric': '-(habit_deviation_hours + flexible_commitment_overlap_hours)',
    }
    return PlannerResult(
        reference_time_utc=stamp_instant(context.reference_time),
        horizon_hours=context.horizon_hours,
        candidates=candidates,
        balanced=_pick('balanced'),
        waking_first=_pick('waking_first'),
        recovery_first=_pick('recovery_first'),
        habit_aligned=_pick('habit_aligned'),
        stats=stats,
        metadata=metadata,
    )
