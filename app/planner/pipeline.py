"""Three-stage deterministic Layer 3 planning pipeline (ADR-0006 defaults).

The stable default is the enhanced deterministic ``event_search`` over the
pure-numeric 6D fast kernel, followed by authoritative Layer 2 re-evaluation
and the explicit 3D objective frontier

    (off-duty waking quality ``W_eff`` up,
     severe-fatigue ``>340 ms`` exceedance hours down,
     endpoint ``ReserveScore`` up)

with the deterministic ``more_daytime`` / ``less_fatigue`` /
``reserve_first`` lifestyle picks and the min-max normalized ``balanced`` knee.

The archived ADR-0005 ``beam`` + legacy 4D path remains reachable only through
an explicit ``PlannerExperimentConfig(search_backend='beam',
policy_version='old_4d')`` (or :func:`plan_sleep_schedules_legacy`) for
historical comparisons.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.contracts.time import dt, stamp
from app.evaluation import evaluate_sleep_plan

from .event_search import EventCandidate, EventSearchConfig, run_event_search
from .fast_kernel import FastKernel
from .models import PlannerCandidate, PlannerResult, PlannerStats
from .pareto import (NEW_3D_POLICY, EvaluatedPlan, PolicySpec,
                     extract_frontier, metrics_from_report, project_candidate,
                     raw_metrics_from_report, raw_metrics_to_dict,
                     select_policy_picks_for, select_tolerance_pick,
                     tolerance_pick_key)

#: Enhanced PR #78 deterministic search switches used by the new default path.
DEFAULT_EVENT_SEARCH_CONFIG = EventSearchConfig(
    max_evaluations=240,
    window_anchored_seeds=True,
    window_reanchor_moves=True,
    clip_to_spontaneous=True,
    max_proposals_per_parent=20,
)


@dataclass(frozen=True)
class PlannerExperimentConfig:
    """Experiment switches; defaults are the production 3D event search.

    ``search_backend='beam'`` and ``policy_version='old_4d'`` are the explicit
    archived ADR-0005 historical comparison entry and are never selected by
    default.
    """

    search_backend: str = 'event_search'   # 'event_search' | legacy 'beam'
    policy_version: str = 'new_3d'         # 'new_3d' | legacy 'old_4d'
    event_search: EventSearchConfig | None = DEFAULT_EVENT_SEARCH_CONFIG
    #: Optional experimental ordered-tolerance picks: (tol_E hours, tol_R pts).
    tolerance_picks: Tuple[Tuple[float, float], ...] = ()

    def __post_init__(self):
        if self.search_backend not in ('event_search', 'beam'):
            raise ValueError(
                "search_backend must be 'event_search' or legacy 'beam'")
        if self.policy_version not in ('new_3d', 'old_4d'):
            raise ValueError(
                "policy_version must be 'new_3d' or legacy 'old_4d'")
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
    if version == 'old_4d':
        # Explicit archived ADR-0005 historical comparison only.
        from .pareto import OLD_4D_POLICY
        return OLD_4D_POLICY
    return NEW_3D_POLICY


def _resolved_event_search_config(experiment: PlannerExperimentConfig
                                  ) -> EventSearchConfig:
    if experiment.event_search is not None:
        return experiment.event_search
    return DEFAULT_EVENT_SEARCH_CONFIG


def _event_search_priority_order(
        valid_pool: Sequence[EventCandidate],
        *, include_legacy_4d: bool = False) -> List[EventCandidate]:
    """Deterministic priority order for authoritative re-evaluation.

    Deduplicates by plan signature, then prioritizes:
    1. the three explicit 3D axis extrema (W_eff max, fatigue exceedance min,
       endpoint ReserveScore max);
    2. minimum flexible-commitment overlap;
    3. minimum circadian phase offset (mean CPD);
    4. compromise candidates: the 3D Utopia-knee balanced pick and (only for
       the explicit legacy comparison policy) the legacy-4D picks;
    5. all remaining candidates ordered by 3D (then optional legacy-4D)
       distance to the Utopia point, then signature.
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

    picks_3d, _, _, distances_3d = select_policy_picks_for(
        candidates, NEW_3D_POLICY)
    add(picks_3d['balanced'])
    distances_old: Optional[List[float]] = None
    if include_legacy_4d:
        from .pareto import OLD_4D_POLICY
        picks_old, _, _, old_distances = select_policy_picks_for(
            candidates, OLD_4D_POLICY)
        distances_old = old_distances
        add(picks_old['balanced'])
        add(min(range(count), key=lambda index: (
            metrics[index].habit_deviation_hours
            + metrics[index].flexible_commitment_overlap_hours,
            -metrics[index].w_eff,
            signatures[index])))

    remaining = sorted(
        (index for index in range(count) if index not in ordered),
        key=lambda index: (
            distances_3d[index],
            distances_old[index] if distances_old is not None else 0.0,
            signatures[index]))
    ordered.extend(remaining)
    return [candidates[index] for index in ordered]


def _event_search_authoritative_pool(
    search_result, timeline_snapshot: Dict[str, Any], *,
    reference_time_utc: str, horizon_hours: float, physiology_config: Any,
    enable_sleep_inertia: bool, max_evaluated_candidates: int,
    include_legacy_4d: bool = False,
) -> Tuple[List[EvaluatedPlan], int, List[Dict[str, Any]], int, int]:
    """Authoritatively re-evaluate the prioritized valid pool within budget.

    Returns ``(evaluated, invalid_count, diagnostics, attempts,
    deduplicated_pool_size)``. Only authoritative gate-passing reports enter
    ``evaluated``; verification failures are skipped in deterministic order
    until the attempt budget is exhausted.
    """
    ordered = _event_search_priority_order(
        search_result.valid_pool, include_legacy_4d=include_legacy_4d)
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
    return evaluated, invalid, diagnostics, attempts, len(ordered)


def plan_sleep_schedules(
    timeline_snapshot: Dict[str, Any],
    *,
    reference_time_utc: str,
    horizon_hours: float = 120.0,
    physiology_config: Any = None,
    beam_width: int = 6,
    scan_step_minutes: float = 30.0,
    refine_top_k: int = 3,
    refine_rounds: int = 2,
    max_evaluated_candidates: int = 8,
    action_expanders: Sequence[Any] = (),
    enable_sleep_inertia: bool = True,
    experiment: PlannerExperimentConfig | None = None,
) -> PlannerResult:
    """Plan main-sleep **Sleep Block**s and select Pareto policy points.

    By default the solver runs the enhanced deterministic ``event_search``
    (PR #78 gap-closure switches + ``max_evaluations=240``) on the pure-numeric
    6D fast kernel, authoritatively re-evaluates the prioritized pool through
    Layer 2 ``evaluate_sleep_plan`` (capped by ``max_evaluated_candidates``),
    and returns the explicit 3D frontier with ``more_daytime`` /
    ``less_fatigue`` / ``reserve_first`` lifestyle picks plus ``balanced``.

    ``beam_width`` / ``scan_step_minutes`` / ``refine_top_k`` /
    ``refine_rounds`` / ``action_expanders`` apply only to the explicit
    archived legacy comparison ``experiment=PlannerExperimentConfig(
    search_backend='beam', policy_version='old_4d')``.  The solver imports no
    retired legacy planning package and never seeds the passive instinctive
    baseline into its candidate pool.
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

    resolved_reference_time = dt(reference_time_utc)
    extra_metadata: Dict[str, Any] = {}
    if experiment.search_backend == 'beam':
        from .legacy.beam_runner import run_legacy_beam_plan
        legacy = run_legacy_beam_plan(
            timeline_snapshot, reference_time_utc=reference_time_utc,
            horizon_hours=horizon_hours, physiology_config=physiology_config,
            beam_width=beam_width, scan_step_minutes=scan_step_minutes,
            refine_top_k=refine_top_k, refine_rounds=refine_rounds,
            max_evaluated_candidates=max_evaluated_candidates,
            action_expanders=action_expanders,
            enable_sleep_inertia=enable_sleep_inertia)
        evaluated = list(legacy.evaluated)
        stats = PlannerStats(
            frontier_size=0,  # filled after frontier construction
            beam_width=beam_width,
            scan_step_minutes=float(scan_step_minutes),
            refine_top_k=refine_top_k,
            refine_rounds=refine_rounds,
            max_evaluated_candidates=max_evaluated_candidates,
            **legacy.stats)
    else:
        search_config = _resolved_event_search_config(experiment)
        kernel = FastKernel(
            timeline_snapshot, reference_time_utc=reference_time_utc,
            horizon_hours=horizon_hours,
            physiology_config=physiology_config,
            enable_sleep_inertia=enable_sleep_inertia)
        search_result = run_event_search(kernel, config=search_config)
        (evaluated, invalid, diagnostics, attempts,
         priority_count) = _event_search_authoritative_pool(
            search_result, timeline_snapshot,
            reference_time_utc=reference_time_utc,
            horizon_hours=horizon_hours,
            physiology_config=physiology_config,
            enable_sleep_inertia=enable_sleep_inertia,
            max_evaluated_candidates=max_evaluated_candidates,
            include_legacy_4d=experiment.policy_version == 'old_4d')
        stats = PlannerStats(
            free_window_count=search_result.free_window_count,
            stage1_expanded_count=search_result.evaluations,
            stage1_terminal_count=priority_count,
            refinement_proposals=0,
            refinement_accepted=0,
            refined_candidate_count=0,
            deduplicated_candidates=priority_count,
            evaluated_candidates=attempts,
            stage3_truncated_count=max(0, priority_count - attempts),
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
            'event_search_max_evaluations': search_config.max_evaluations,
            'event_search_switches': {
                'window_anchored_seeds': search_config.window_anchored_seeds,
                'window_reanchor_moves': search_config.window_reanchor_moves,
                'max_proposals_per_parent': search_config.max_proposals_per_parent,
                'clip_to_spontaneous': search_config.clip_to_spontaneous,
            },
            'event_search_evaluations': search_result.evaluations,
            'event_search_gate_passing_evaluations':
                search_result.gate_passing_evaluations,
            'event_search_failed_evaluations': search_result.failed_evaluations,
            'event_search_seed_count': search_result.seed_count,
            'event_search_operator_evaluations':
                dict(search_result.operator_evaluations),
            'event_search_valid_pool_size': priority_count,
            'authoritative_reevaluations': attempts,
            'authoritative_valid_candidates': len(evaluated),
            'event_search_diagnostics': {
                'priority_order_size': priority_count,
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
    return PlannerResult(
        reference_time_utc=stamp(resolved_reference_time),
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


def plan_sleep_schedules_legacy(
    timeline_snapshot: Dict[str, Any],
    *,
    reference_time_utc: str,
    horizon_hours: float = 120.0,
    physiology_config: Any = None,
    beam_width: int = 6,
    scan_step_minutes: float = 30.0,
    refine_top_k: int = 3,
    refine_rounds: int = 2,
    max_evaluated_candidates: int = 8,
    action_expanders: Sequence[Any] = (),
    enable_sleep_inertia: bool = True,
) -> PlannerResult:
    """Explicit archived ADR-0005 beam + legacy 4D comparison entry."""
    return plan_sleep_schedules(
        timeline_snapshot, reference_time_utc=reference_time_utc,
        horizon_hours=horizon_hours, physiology_config=physiology_config,
        beam_width=beam_width, scan_step_minutes=scan_step_minutes,
        refine_top_k=refine_top_k, refine_rounds=refine_rounds,
        max_evaluated_candidates=max_evaluated_candidates,
        action_expanders=action_expanders,
        enable_sleep_inertia=enable_sleep_inertia,
        experiment=PlannerExperimentConfig(
            search_backend='beam', policy_version='old_4d'))
