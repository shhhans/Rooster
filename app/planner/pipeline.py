"""Three-stage deterministic Layer 3 planning pipeline."""
from dataclasses import dataclass, replace
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.contracts.time import dt
from app.evaluation import evaluate_sleep_plan

from .actions import MainSleepActionExpander, StrategicNapActionExpander, WindowActionExpander
from .constants import (DEFAULT_BEAM_WIDTH, DEFAULT_HORIZON_HOURS,
                        DEFAULT_MAX_EVALUATED_CANDIDATES,
                        DEFAULT_REFINE_ROUNDS, DEFAULT_REFINE_TOP_K,
                        DEFAULT_SCAN_STEP_MINUTES, MAIN_SLEEP_ROLE)
from .context import PlacedSleep, PlannerContext, stamp_instant
from .event_search import EventSearchConfig, EventCandidate, run_event_search
from .fast_kernel import FastKernel
from .models import PlannerCandidate, PlannerResult, PlannerStats
from .pareto import (NEW_3D_POLICY, OLD_4D_POLICY, EvaluatedPlan, PolicySpec,
                     extract_frontier, metrics_from_report,
                     min_max_normalize, project_candidate, raw_metrics_from_report,
                     raw_metrics_to_dict, select_policy_picks_for,
                     select_tolerance_pick, tolerance_pick_key,
                     utopia_distance)
from .refine import refine_candidates
from .search import (blocks_signature, run_beam_search,
                     select_pareto_diverse, select_refinement_targets)


@dataclass(frozen=True)
class PlannerExperimentConfig:
    """Internal experiment switches; defaults preserve production behaviour."""

    search_backend: str = 'beam'          # 'beam' | 'event_search'
    policy_version: str = 'old_4d'        # 'old_4d' | 'new_3d'
    event_search: EventSearchConfig | None = None
    #: Optional experimental ordered-tolerance picks: (tol_E hours, tol_R pts).
    tolerance_picks: Tuple[Tuple[float, float], ...] = ()

    def __post_init__(self):
        if self.search_backend not in ('beam', 'event_search'):
            raise ValueError("search_backend must be 'beam' or 'event_search'")
        if self.policy_version not in ('old_4d', 'new_3d'):
            raise ValueError("policy_version must be 'old_4d' or 'new_3d'")
        if self.event_search is not None and not isinstance(
                self.event_search, EventSearchConfig):
            raise TypeError('event_search must be an EventSearchConfig or None')
        if self.tolerance_picks:
            if self.policy_version != 'new_3d':
                raise ValueError('tolerance_picks require policy_version=new_3d')
            for pair in self.tolerance_picks:
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError('each tolerance_picks item must be (tol_E, tol_R)')
                for value in pair:
                    if isinstance(value, bool) or not isinstance(value, (int, float)) \
                            or not math.isfinite(float(value)) or float(value) < 0.0:
                        raise ValueError(
                            'tolerance_picks values must be finite nonnegative numbers')


def _policy_for_version(version: str) -> PolicySpec:
    return OLD_4D_POLICY if version == 'old_4d' else NEW_3D_POLICY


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


def _event_search_priority_order(
        valid_pool: Sequence[EventCandidate]) -> List[EventCandidate]:
    """Deterministic priority order for authoritative re-evaluation.

    Deduplicates by plan signature, then prioritizes:
    1. the three explicit 3D axis extrema (W_eff max, fatigue exceedance min,
       endpoint ReserveScore max);
    2. minimum flexible-commitment overlap;
    3. minimum circadian phase offset (mean CPD);
    4. compromise candidates: the 3D and legacy-4D Utopia-knee balanced picks
       and the legacy habit/flexible alignment extreme;
    5. all remaining candidates ordered by 3D then legacy-4D distance to the
       Utopia point, then signature.
    """
    by_signature: Dict[Tuple[Tuple[int, int], ...], EventCandidate] = {}
    for candidate in sorted(valid_pool, key=lambda item: item.signature):
        by_signature.setdefault(candidate.signature, candidate)
    candidates = list(by_signature.values())
    if not candidates:
        return []
    signatures = [candidate.signature for candidate in candidates]
    count = len(candidates)
    objectives_3d = [project_candidate(candidate, NEW_3D_POLICY)
                     for candidate in candidates]
    ordered: List[int] = []

    def add(index: int) -> None:
        if index not in ordered:
            ordered.append(index)

    def extreme(dimension: int) -> int:
        remaining = tuple(d for d in range(3) if d != dimension)
        return min(range(count), key=lambda index: (
            -objectives_3d[index][dimension],)
            + tuple(-objectives_3d[index][other] for other in remaining)
            + (signatures[index],))

    for dimension in range(3):
        add(extreme(dimension))

    metrics = [candidate.metrics for candidate in candidates]
    add(min(range(count), key=lambda index: (
        metrics[index].flexible_commitment_overlap_hours,
        -metrics[index].w_eff,
        -metrics[index].reserve_score_end,
        signatures[index])))
    add(min(range(count), key=lambda index: (
        metrics[index].cpd_mean_hours,
        -metrics[index].w_eff,
        signatures[index])))

    picks_3d, _, _, distances_3d = select_policy_picks_for(candidates, NEW_3D_POLICY)
    picks_old, _, _, distances_old = select_policy_picks_for(candidates, OLD_4D_POLICY)
    add(picks_3d['balanced'])
    add(picks_old['balanced'])
    add(min(range(count), key=lambda index: (
        metrics[index].habit_deviation_hours
        + metrics[index].flexible_commitment_overlap_hours,
        -metrics[index].w_eff,
        signatures[index])))

    remaining = sorted(
        (index for index in range(count) if index not in ordered),
        key=lambda index: (distances_3d[index], distances_old[index],
                           signatures[index]))
    ordered.extend(remaining)
    return [candidates[index] for index in ordered]


def _event_search_authoritative_pool(
    search_result, timeline_snapshot: Dict[str, Any], *,
    reference_time_utc: str, horizon_hours: float, physiology_config: Any,
    enable_sleep_inertia: bool, max_evaluated_candidates: int,
) -> Tuple[List[EvaluatedPlan], int, List[Dict[str, Any]], int]:
    """Authoritatively re-evaluate the prioritized valid pool within budget.

    Returns ``(evaluated, invalid_count, diagnostics, attempts)``. Only
    authoritative gate-passing reports enter ``evaluated``; verification
    failures are skipped in deterministic order until the attempt budget is
    exhausted.
    """
    ordered = _event_search_priority_order(search_result.valid_pool)
    evaluated: List[EvaluatedPlan] = []
    diagnostics: List[Dict[str, Any]] = []
    invalid = 0
    attempts = 0
    for candidate in ordered:
        if attempts >= max_evaluated_candidates:
            break
        attempts += 1
        block_dicts = tuple(dict(block) for block in candidate.blocks)
        fast_metrics = raw_metrics_to_dict(candidate.metrics)
        try:
            report = evaluate_sleep_plan(
                timeline_snapshot, [dict(block) for block in block_dicts],
                reference_time_utc=reference_time_utc,
                horizon_hours=horizon_hours,
                physiology_config=physiology_config,
                enable_sleep_inertia=enable_sleep_inertia)
        except ValueError as exc:
            invalid += 1
            diagnostics.append({
                'signature': [[int(start), int(end)]
                              for start, end in candidate.signature],
                'source': candidate.source,
                'fast_metrics': fast_metrics,
                'official_metrics': None,
                'official_gate_passed': False,
                'validated': False,
                'failure_reasons': [f'value_error: {exc}'],
            })
            continue
        official_valid = report.validity_gate.passed is True
        try:
            official_metrics = raw_metrics_to_dict(
                raw_metrics_from_report(report))
        except (AttributeError, ValueError):
            official_metrics = None
        if not official_valid:
            invalid += 1
        else:
            evaluated.append(EvaluatedPlan(
                blocks=block_dicts, report=report,
                metrics=metrics_from_report(report),
                source=candidate.source))
        diagnostics.append({
            'signature': [[int(start), int(end)]
                          for start, end in candidate.signature],
            'source': candidate.source,
            'fast_metrics': fast_metrics,
            'official_metrics': official_metrics,
            'official_gate_passed': official_valid,
            'validated': official_valid,
            'failure_reasons': sorted({
                reason.code for reason in report.validity_gate.failure_reasons
            }) if not official_valid else [],
        })
    return evaluated, invalid, diagnostics, attempts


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
    experiment: PlannerExperimentConfig | None = None,
) -> PlannerResult:
    """Plan main-sleep **Sleep Block**s and select Pareto policy points.

    The solver is fully deterministic and uses Layer 1 public APIs
    (``advance_ump``, Eq 2 SOL, Eq 3 duration) for Stage 1/2 screening, then
    runs the authoritative Layer 2 ``evaluate_sleep_plan`` on surviving
    candidates in Stage 3. It imports only public Layer 1 / Layer 2 APIs and
    never seeds the passive instinctive baseline into the solver pool.

    ``experiment`` is an internal controlled-experiment switch (defaults
    preserve the production ``beam`` search and legacy ADR-0005 4D policy).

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
    experiment:
        Internal experiment configuration selecting the search backend
        (``beam`` default or ``event_search``) and policy version (legacy
        ``old_4d`` default or explicit ``new_3d``).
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
    experiment = experiment or PlannerExperimentConfig()
    policy = _policy_for_version(experiment.policy_version)

    context: PlannerContext | None = None
    extra_metadata: Dict[str, Any] = {}
    if experiment.search_backend == 'beam':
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
            frontier_size=0,  # filled after frontier construction
            beam_width=beam_width,
            scan_step_minutes=float(scan_step_minutes),
            refine_top_k=refine_top_k,
            refine_rounds=refine_rounds,
            max_evaluated_candidates=max_evaluated_candidates,
        )
    else:
        search_config = experiment.event_search or EventSearchConfig()
        kernel = FastKernel(
            timeline_snapshot, reference_time_utc=reference_time_utc,
            horizon_hours=horizon_hours,
            physiology_config=physiology_config,
            enable_sleep_inertia=enable_sleep_inertia)
        search_result = run_event_search(kernel, config=search_config)
        evaluated, invalid, diagnostics, attempts = _event_search_authoritative_pool(
            search_result, timeline_snapshot,
            reference_time_utc=reference_time_utc,
            horizon_hours=horizon_hours,
            physiology_config=physiology_config,
            enable_sleep_inertia=enable_sleep_inertia,
            max_evaluated_candidates=max_evaluated_candidates)
        stats = PlannerStats(
            free_window_count=search_result.free_window_count,
            stage1_expanded_count=search_result.evaluations,
            stage1_terminal_count=len(search_result.valid_pool),
            refinement_proposals=0,
            refinement_accepted=0,
            refined_candidate_count=0,
            deduplicated_candidates=len(search_result.valid_pool),
            evaluated_candidates=attempts,
            stage3_truncated_count=max(0, len(search_result.valid_pool) - attempts),
            invalid_candidates=invalid,
            valid_candidates=len(evaluated),
            frontier_size=0,  # filled after frontier construction
            beam_width=beam_width,
            scan_step_minutes=float(scan_step_minutes),
            refine_top_k=refine_top_k,
            refine_rounds=refine_rounds,
            max_evaluated_candidates=max_evaluated_candidates,
        )
        extra_metadata.update({
            'search_backend': 'event_search',
            'event_search_evaluations': search_result.evaluations,
            'event_search_gate_passing_evaluations':
                search_result.gate_passing_evaluations,
            'event_search_failed_evaluations': search_result.failed_evaluations,
            'event_search_seed_count': search_result.seed_count,
            'event_search_max_evaluations': search_result.max_evaluations,
            'event_search_operator_evaluations':
                dict(search_result.operator_evaluations),
            'event_search_valid_pool_size': len(search_result.valid_pool),
            'authoritative_reevaluations': attempts,
            'authoritative_valid_candidates': len(evaluated),
            'event_search_diagnostics': {
                'priority_order_size': len(search_result.valid_pool),
                'evaluated': diagnostics,
            },
        })

    frontier = extract_frontier(evaluated, policy=policy)
    sorted_frontier = sorted(frontier, key=lambda plan: plan.signature)
    picks, objectives, normalized_rows, distances = select_policy_picks_for(
        sorted_frontier, policy)

    candidates: Tuple[PlannerCandidate, ...] = tuple(
        PlannerCandidate(
            blocks=plan.blocks, report=plan.report, metrics=plan.metrics,
            normalized_metrics=normalized_row, utopia_distance=distance,
            source=plan.source)
        for plan, normalized_row, distance in zip(
            sorted_frontier, normalized_rows, distances))

    def _pick(name: str):
        index = picks.get(name)
        return None if index is None else candidates[index]

    tolerance_selections: Dict[str, Optional[PlannerCandidate]] = {}
    tolerance_metadata: Dict[str, Dict[str, Any]] = {}
    for tolerance_e, tolerance_r in experiment.tolerance_picks:
        key = tolerance_pick_key(tolerance_e, tolerance_r)
        index = select_tolerance_pick(
            sorted_frontier,
            max_exceedance_tolerance_hours=float(tolerance_e),
            reserve_loss_tolerance_points=float(tolerance_r))
        tolerance_selections[key] = None if index is None else candidates[index]
        tolerance_metadata[key] = {
            'exceedance_tolerance_hours': float(tolerance_e),
            'reserve_loss_tolerance_points': float(tolerance_r),
            'rule': (
                'E <= min_E + tol_E -> R >= max_R_in_E_filtered - tol_R -> '
                'maximize W_eff (deterministic tie-break: E min, R max, signature)'
            ),
        }

    stats = replace(stats, frontier_size=len(candidates))

    if experiment.policy_version == 'old_4d':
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
    else:
        metadata = {
            'schema_version': 'rooster-planner-v1',
            'policy_selection': '3d_minmax_utopia_knee',
            'weff_metric': 'waking_quality.w_eff',
            'exceedance_metric': 'waking_quality.supra_exceedance_hours (minimize)',
            'reserve_metric': 'recovery_curve.reserve_score[-1]',
            'lifestyle_picks': {
                'more_daytime': {
                    'label': '白天多些时间',
                    'order': ('W_eff max', 'exceedance_hours min', 'reserve_score max'),
                },
                'less_fatigue': {
                    'label': '少些疲惫',
                    'order': ('exceedance_hours min', 'W_eff max', 'reserve_score max'),
                },
                'reserve_first': {
                    'label': '留足后劲',
                    'order': ('reserve_score max', 'exceedance_hours min', 'W_eff max'),
                },
                'balanced': {
                    'label': '均衡点',
                    'order': ('min-max normalized Euclidean distance to utopia (no tolerance)'),
                },
            },
        }
        metadata.update(policy.metadata())
    if tolerance_metadata:
        metadata['tolerance_picks'] = tolerance_metadata
    metadata.update(extra_metadata)
    resolved_reference_time = (context.reference_time if context is not None
                               else dt(reference_time_utc))
    return PlannerResult(
        reference_time_utc=stamp_instant(resolved_reference_time),
        horizon_hours=horizon_hours,
        candidates=candidates,
        balanced=_pick('balanced'),
        waking_first=_pick('waking_first'),
        recovery_first=_pick('recovery_first'),
        habit_aligned=_pick('habit_aligned'),
        more_daytime=_pick('more_daytime'),
        less_fatigue=_pick('less_fatigue'),
        reserve_first=_pick('reserve_first'),
        stats=stats,
        metadata=metadata,
        tolerance_picks=tolerance_selections,
    )
