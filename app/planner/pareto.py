"""Stage 3: centralized raw-metric projections, dominance and policy selection.

Every Layer 3 objective is derived from one explicit :class:`RawMetrics`
record. Fast-kernel candidate metrics (``EventSearchMetrics`` subclasses
``RawMetrics``) and authoritative Layer 2 reports convert to the same raw
record, so projection, dominance, normalization and named picks can never
silently drift between the fast and official paths.

Policies are explicit versioned specs:

- ``adr0005_4d`` -- legacy ADR-0005 4D policy: ``W_eff`` up, endpoint
  ReserveScore up, mean CPD down, ``-(habit_deviation + flexible_overlap)``
  up;
- ``astra_3d`` -- explicit new 3D policy: ``W_eff`` up, severe fatigue
  exceedance hours (``> 340 ms`` non-duty awake) down, endpoint ReserveScore
  up, plus deterministic lifestyle picks;
- ``event_search_legacy_4d`` -- the event-search module's legacy archive
  orientation ``(W_eff, -exceedance, ReserveScore, -mean CPD)`` retained only
  for compatibility of the experimental search result.
"""
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Sequence, Tuple

from .models import PlannerMetrics


@dataclass(frozen=True)
class RawMetrics:
    """Full decoupled Layer 2 raw outcome record (higher/lower directions explicit)."""

    w_eff: float
    exceedance_hours: float
    reserve_score_end: float
    cpd_mean_hours: float
    habit_deviation_hours: float = 0.0
    flexible_commitment_overlap_hours: float = 0.0
    supra_auc_ms_hours: float = 0.0
    d_bar_end: float = 0.0
    non_duty_awake_hours: float = 0.0
    max_cpd_hours: float = 0.0
    cpd_x_hours: Tuple[float, ...] = ()
    cpd_y_hours: Tuple[float, ...] = ()
    cpd_day_values_hours: Tuple[float, ...] = ()

    @property
    def supra_exceedance_hours(self) -> float:
        """Readable alias matching the Layer 2 ``WakingQuality`` field name."""
        return self.exceedance_hours


@dataclass(frozen=True)
class ObjectiveDimension:
    """One named policy objective derived from raw metrics (oriented higher-is-better)."""

    name: str
    raw_components: Tuple[Tuple[str, float], ...]
    raw_metric: str | None = None
    #: Direction of the raw metric(s) in the desired outcome, for metadata.
    direction: str = 'maximize'

    def value(self, raw: RawMetrics) -> float:
        return sum(coefficient * float(getattr(raw, field_name))
                   for field_name, coefficient in self.raw_components)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'raw_metric': self.raw_metric,
            'raw_components': [
                {'metric': field_name, 'coefficient': coefficient}
                for field_name, coefficient in self.raw_components
            ],
            'direction': self.direction,
            'oriented': 'maximize',
        }


@dataclass(frozen=True)
class PolicySpec:
    """Versioned projection of raw metrics into a named oriented objective vector."""

    version: str
    label: str
    dimensions: Tuple[ObjectiveDimension, ...]

    @property
    def dimension_count(self) -> int:
        return len(self.dimensions)

    def project(self, raw: RawMetrics) -> Tuple[float, ...]:
        return tuple(dimension.value(raw) for dimension in self.dimensions)

    def metadata(self) -> Dict[str, Any]:
        return {
            'policy_version': self.version,
            'policy_label': self.label,
            'objective_dimension_count': self.dimension_count,
            'objective_dimensions': tuple(dimension.name for dimension in self.dimensions),
            'objective_directions': {
                dimension.name: dimension.direction for dimension in self.dimensions
            },
            'objective_specs': [dimension.to_dict() for dimension in self.dimensions],
        }


#: LEGACY ARCHIVE (ADR-0005 comparison only): explicit 4D policy orientation.
#: New code defaults to ``NEW_3D_POLICY`` and selects the old 4D policy only
#: through an explicit ``policy_version='old_4d'`` legacy experiment.
OLD_4D_POLICY = PolicySpec(
    version='adr0005_4d',
    label='旧 4D 政策 (ADR-0005)',
    dimensions=(
        ObjectiveDimension(
            name='off_duty_waking_quality',
            raw_components=(('w_eff', 1.0),),
            raw_metric='w_eff',
            direction='maximize',
        ),
        ObjectiveDimension(
            name='reserve_score',
            raw_components=(('reserve_score_end', 1.0),),
            raw_metric='reserve_score_end',
            direction='maximize',
        ),
        ObjectiveDimension(
            name='circadian_cpd_mean_hours',
            raw_components=(('cpd_mean_hours', -1.0),),
            raw_metric='cpd_mean_hours',
            direction='minimize',
        ),
        ObjectiveDimension(
            name='habit_commitment_alignment',
            raw_components=(('habit_deviation_hours', -1.0),
                            ('flexible_commitment_overlap_hours', -1.0)),
            raw_metric=None,
            direction='minimize',
        ),
    ),
)

NEW_3D_POLICY = PolicySpec(
    version='astra_3d',
    label='新 3D 政策 (Astra: W_eff / 严重疲劳超限 / ReserveScore)',
    dimensions=(
        ObjectiveDimension(
            name='off_duty_waking_quality',
            raw_components=(('w_eff', 1.0),),
            raw_metric='w_eff',
            direction='maximize',
        ),
        ObjectiveDimension(
            name='severe_fatigue_exceedance_hours',
            raw_components=(('exceedance_hours', -1.0),),
            raw_metric='exceedance_hours',
            direction='minimize',
        ),
        ObjectiveDimension(
            name='reserve_score',
            raw_components=(('reserve_score_end', 1.0),),
            raw_metric='reserve_score_end',
            direction='maximize',
        ),
    ),
)

#: LEGACY ARCHIVE: event-search prototype archive orientation retained only
#: for compatibility with the standalone event-search result contracts.
EVENT_SEARCH_LEGACY_4D_POLICY = PolicySpec(
    version='event_search_legacy_4d',
    label='Event search legacy 4D archive',
    dimensions=(
        ObjectiveDimension(
            name='off_duty_waking_quality',
            raw_components=(('w_eff', 1.0),),
            raw_metric='w_eff',
            direction='maximize',
        ),
        ObjectiveDimension(
            name='severe_fatigue_exceedance_hours',
            raw_components=(('exceedance_hours', -1.0),),
            raw_metric='exceedance_hours',
            direction='minimize',
        ),
        ObjectiveDimension(
            name='reserve_score',
            raw_components=(('reserve_score_end', 1.0),),
            raw_metric='reserve_score_end',
            direction='maximize',
        ),
        ObjectiveDimension(
            name='circadian_cpd_mean_hours',
            raw_components=(('cpd_mean_hours', -1.0),),
            raw_metric='cpd_mean_hours',
            direction='minimize',
        ),
    ),
)

POLICY_BY_VERSION = {
    'old_4d': OLD_4D_POLICY,
    'new_3d': NEW_3D_POLICY,
}


def raw_metrics_from_report(report: Any) -> RawMetrics:
    """Extract the full raw metric record from one authoritative Layer 2 report."""
    quality = report.waking_quality
    reserve_scores = report.recovery_curve.reserve_score
    if not reserve_scores:
        raise ValueError('Layer 2 report has an empty ReserveScore curve')
    alignment = report.circadian_alignment
    days = getattr(alignment, 'days', ()) or ()
    return RawMetrics(
        w_eff=float(quality.w_eff),
        exceedance_hours=float(quality.supra_exceedance_hours),
        reserve_score_end=float(reserve_scores[-1]),
        cpd_mean_hours=float(alignment.mean_cpd_hours),
        habit_deviation_hours=float(quality.habit_deviation_hours),
        flexible_commitment_overlap_hours=float(quality.flexible_commitment_overlap_hours),
        supra_auc_ms_hours=float(quality.supra_auc_ms_hours),
        d_bar_end=float(getattr(report.recovery_curve, 'd_bar_end', 0.0)),
        non_duty_awake_hours=float(getattr(quality, 'non_duty_awake_hours', 0.0)),
        max_cpd_hours=float(getattr(alignment, 'max_cpd_hours', 0.0)),
        cpd_x_hours=tuple(float(day.x_hours) for day in days),
        cpd_y_hours=tuple(float(day.y_hours) for day in days),
        cpd_day_values_hours=tuple(float(day.cpd_hours) for day in days),
    )


def raw_metrics_from_fast_evaluation(evaluation: Any) -> RawMetrics:
    """Extract the full raw metric record from one ``FastEvaluation``."""
    return RawMetrics(
        w_eff=float(evaluation.w_eff),
        exceedance_hours=float(evaluation.supra_exceedance_hours),
        reserve_score_end=float(evaluation.reserve_score[-1]),
        cpd_mean_hours=float(evaluation.mean_cpd_hours),
        habit_deviation_hours=float(getattr(evaluation, 'habit_deviation_hours', 0.0)),
        flexible_commitment_overlap_hours=float(
            getattr(evaluation, 'flexible_commitment_overlap_hours', 0.0)),
        supra_auc_ms_hours=float(getattr(evaluation, 'supra_auc_ms_hours', 0.0)),
        d_bar_end=float(getattr(evaluation, 'd_bar_end', 0.0)),
        non_duty_awake_hours=float(getattr(evaluation, 'non_duty_awake_hours', 0.0)),
        max_cpd_hours=float(getattr(evaluation, 'max_cpd_hours', 0.0)),
        cpd_x_hours=tuple(float(value) for value in getattr(evaluation, 'cpd_x_hours', ())),
        cpd_y_hours=tuple(float(value) for value in getattr(evaluation, 'cpd_y_hours', ())),
        cpd_day_values_hours=tuple(
            float(value) for value in getattr(evaluation, 'cpd_hours', ())),
    )


def raw_metrics_from_metrics(metrics: PlannerMetrics) -> RawMetrics:
    """Reconstruct the raw record from the public ``PlannerMetrics`` surface."""
    habit_deviation = float(metrics.habit_deviation_hours)
    flexible_overlap = float(metrics.flexible_commitment_overlap_hours)
    # Legacy manually-constructed PlannerMetrics carried only the combined
    # habit_commitment_alignment field; keep its 4D projection value exact.
    if habit_deviation == 0.0 and flexible_overlap == 0.0 \
            and metrics.habit_commitment_alignment != 0.0:
        habit_deviation = -float(metrics.habit_commitment_alignment)
    return RawMetrics(
        w_eff=float(metrics.off_duty_waking_quality),
        exceedance_hours=float(metrics.supra_exceedance_hours),
        reserve_score_end=float(metrics.reserve_score),
        cpd_mean_hours=float(metrics.cpd_mean_hours),
        habit_deviation_hours=habit_deviation,
        flexible_commitment_overlap_hours=flexible_overlap,
        supra_auc_ms_hours=float(metrics.supra_auc_ms_hours),
        d_bar_end=float(metrics.d_bar_end),
        non_duty_awake_hours=float(metrics.non_duty_awake_hours),
        max_cpd_hours=float(metrics.max_cpd_hours),
        cpd_x_hours=tuple(float(value) for value in metrics.cpd_x_hours),
        cpd_y_hours=tuple(float(value) for value in metrics.cpd_y_hours),
        cpd_day_values_hours=tuple(float(value) for value in metrics.cpd_day_values_hours),
    )


def metrics_from_report(report: Any) -> PlannerMetrics:
    """Extract the legacy 4D fields plus all retained raw Layer 2 metrics."""
    raw = raw_metrics_from_report(report)
    return PlannerMetrics(
        off_duty_waking_quality=raw.w_eff,
        reserve_score=raw.reserve_score_end,
        cpd_mean_hours=raw.cpd_mean_hours,
        habit_commitment_alignment=-(raw.habit_deviation_hours
                                     + raw.flexible_commitment_overlap_hours),
        supra_exceedance_hours=raw.exceedance_hours,
        habit_deviation_hours=raw.habit_deviation_hours,
        flexible_commitment_overlap_hours=raw.flexible_commitment_overlap_hours,
        supra_auc_ms_hours=raw.supra_auc_ms_hours,
        d_bar_end=raw.d_bar_end,
        non_duty_awake_hours=raw.non_duty_awake_hours,
        max_cpd_hours=raw.max_cpd_hours,
        cpd_x_hours=raw.cpd_x_hours,
        cpd_y_hours=raw.cpd_y_hours,
        cpd_day_values_hours=raw.cpd_day_values_hours,
    )


def _coerce_raw(value: Any) -> RawMetrics:
    if isinstance(value, RawMetrics):
        return value
    if isinstance(value, PlannerMetrics):
        return raw_metrics_from_metrics(value)
    # Duck-typed PlannerMetrics-like test doubles with the legacy 4 fields.
    if hasattr(value, 'w_eff') and hasattr(value, 'reserve_score_end'):
        return RawMetrics(
            w_eff=float(value.w_eff),
            exceedance_hours=float(getattr(value, 'exceedance_hours',
                                           getattr(value, 'supra_exceedance_hours', 0.0))),
            reserve_score_end=float(value.reserve_score_end),
            cpd_mean_hours=float(value.cpd_mean_hours),
            habit_deviation_hours=float(getattr(value, 'habit_deviation_hours', 0.0)),
            flexible_commitment_overlap_hours=float(
                getattr(value, 'flexible_commitment_overlap_hours', 0.0)),
        )
    raise TypeError(f'cannot read raw metrics from {type(value).__name__}')


def project_raw_metrics(raw: RawMetrics | PlannerMetrics,
                        policy: PolicySpec = NEW_3D_POLICY) -> Tuple[float, ...]:
    """Project one raw/legacy metrics record into a named oriented tuple."""
    return policy.project(_coerce_raw(raw))


def _candidate_raw(candidate: Any) -> RawMetrics:
    raw = getattr(candidate, 'raw_metrics', None)
    if isinstance(raw, RawMetrics):
        return raw
    metrics = getattr(candidate, 'metrics', None)
    if metrics is not None:
        return _coerce_raw(metrics)
    return _coerce_raw(candidate)


def project_candidate(candidate: Any,
                      policy: PolicySpec = NEW_3D_POLICY) -> Tuple[float, ...]:
    """Project any evaluated/candidate record into the policy objective vector."""
    return policy.project(_candidate_raw(candidate))


def raw_metrics_to_dict(raw: RawMetrics) -> Dict[str, Any]:
    return {
        'w_eff': float(raw.w_eff),
        'supra_exceedance_hours': float(raw.exceedance_hours),
        'reserve_score_end': float(raw.reserve_score_end),
        'cpd_mean_hours': float(raw.cpd_mean_hours),
        'habit_deviation_hours': float(raw.habit_deviation_hours),
        'flexible_commitment_overlap_hours': float(raw.flexible_commitment_overlap_hours),
        'supra_auc_ms_hours': float(raw.supra_auc_ms_hours),
        'd_bar_end': float(raw.d_bar_end),
        'non_duty_awake_hours': float(raw.non_duty_awake_hours),
        'max_cpd_hours': float(raw.max_cpd_hours),
        'cpd_x_hours': [float(value) for value in raw.cpd_x_hours],
        'cpd_y_hours': [float(value) for value in raw.cpd_y_hours],
        'cpd_day_values_hours': [float(value) for value in raw.cpd_day_values_hours],
    }


@dataclass(frozen=True)
class EvaluatedPlan:
    blocks: Tuple[Dict[str, Any], ...]
    report: Any
    metrics: PlannerMetrics
    source: str

    @property
    def raw_metrics(self) -> RawMetrics:
        return raw_metrics_from_metrics(self.metrics)

    @property
    def objective(self) -> Tuple[float, float, float, float]:
        return self.metrics.objective_vector

    @property
    def signature(self) -> Tuple[Tuple[str, str], ...]:
        return tuple((block['start_utc'], block['end_utc']) for block in self.blocks)


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def extract_frontier(evaluated: Sequence[EvaluatedPlan],
                     policy: PolicySpec = NEW_3D_POLICY) -> List[EvaluatedPlan]:
    """Strict Pareto non-dominated frontier under ``policy`` (oriented higher-is-better)."""
    vectors = [project_candidate(candidate, policy) for candidate in evaluated]
    frontier = []
    for index, candidate in enumerate(evaluated):
        if not any(
            dominates(vectors[other_index], vectors[index])
            for other_index in range(len(evaluated))
            if other_index != index
        ):
            frontier.append(candidate)
    return frontier


def min_max_normalize(objectives: Sequence[Tuple[float, ...]],
                      *, lower: Sequence[float] | None = None,
                      upper: Sequence[float] | None = None) -> List[Tuple[float, ...]]:
    """Min-max normalize into ``[0, 1]^n``; zero-span dimensions map to 1.0."""
    if not objectives:
        return []
    dimensions = len(objectives[0])
    if lower is None:
        lower = tuple(min(values[d] for values in objectives) for d in range(dimensions))
    if upper is None:
        upper = tuple(max(values[d] for values in objectives) for d in range(dimensions))
    normalized = []
    for values in objectives:
        row = []
        for d, value in enumerate(values):
            if upper[d] <= lower[d]:
                row.append(1.0)
            else:
                row.append((value - lower[d]) / (upper[d] - lower[d]))
        normalized.append(tuple(row))
    return normalized


def utopia_distance(normalized: Sequence[float]) -> float:
    return math.sqrt(sum((1.0 - value) ** 2 for value in normalized))


def select_policy_picks(
    frontier: Sequence[EvaluatedPlan],
    normalized: Sequence[Tuple[float, ...]],
) -> Dict[str, int]:
    """Legacy 4D named picks (indices into ``frontier``), retained for callers."""
    if not frontier:
        return {}
    objectives = [plan.objective for plan in frontier]

    def signature(index: int) -> Tuple[Tuple[str, str], ...]:
        return frontier[index].signature

    def extreme(dimension: int) -> int:
        def key(index: int):
            objective = objectives[index]
            remaining = tuple(-objective[d] for d in range(4) if d != dimension)
            return (-objective[dimension],) + remaining + (signature(index),)
        return min(range(len(frontier)), key=key)

    distances = [utopia_distance(row) for row in normalized]
    balanced = min(range(len(frontier)), key=lambda index: (
        distances[index],) + tuple(-value for value in objectives[index])
        + (signature(index),))
    return {
        'balanced': balanced,
        'waking_first': extreme(0),
        'recovery_first': extreme(1),
        'habit_aligned': extreme(3),
    }


def select_policy_picks_for(
    frontier: Sequence[Any],
    policy: PolicySpec = NEW_3D_POLICY,
) -> Tuple[Dict[str, int], List[Tuple[float, ...]], List[Tuple[float, ...]], List[float]]:
    """Deterministically select named picks on a frontier under ``policy``.

    Returns ``(picks, objectives, normalized, distances)`` where indices refer
    to positions in ``frontier``.

    - ``balanced``: exact Euclidean distance to the all-ones Utopia point in
      min-max normalized space; ties break by the lexicographically larger
      oriented raw vector, then the lexicographically smaller signature.
    - legacy 4D policy: single-axis extremes ``waking_first`` (dim 0),
      ``recovery_first`` (dim 1) and ``habit_aligned`` (dim 3), ties broken
      by the remaining oriented dimensions in fixed order then signature.
    - new 3D policy: ``more_daytime`` (W max -> E min -> R max),
      ``less_fatigue`` (E min -> W max -> R max) and ``reserve_first``
      (R max -> E min -> W max), ties broken by signature. Old 4D pick keys
      are intentionally not populated under the new policy.
    """
    if not frontier:
        return {}, [], [], []
    objectives = [project_candidate(candidate, policy) for candidate in frontier]
    normalized = min_max_normalize(objectives)
    distances = [utopia_distance(row) for row in normalized]
    dimension_count = policy.dimension_count

    def signature(index: int):
        candidate = frontier[index]
        return candidate.signature

    def extreme(dimension: int) -> int:
        remaining = tuple(d for d in range(dimension_count) if d != dimension)
        return min(range(len(frontier)), key=lambda index: (
            -objectives[index][dimension],)
            + tuple(-objectives[index][other] for other in remaining)
            + (signature(index),))

    balanced = min(range(len(frontier)), key=lambda index: (
        distances[index],) + tuple(-value for value in objectives[index])
        + (signature(index),))
    picks: Dict[str, int] = {'balanced': balanced}
    if policy.version == OLD_4D_POLICY.version:
        picks['waking_first'] = extreme(0)
        picks['recovery_first'] = extreme(1)
        picks['habit_aligned'] = extreme(3)
    elif policy.version == NEW_3D_POLICY.version:
        # 3D oriented vector is (W_eff, -exceedance_hours, reserve_score).
        picks['more_daytime'] = min(range(len(frontier)), key=lambda index: (
            -objectives[index][0], -objectives[index][1], -objectives[index][2],
            signature(index)))
        picks['less_fatigue'] = min(range(len(frontier)), key=lambda index: (
            -objectives[index][1], -objectives[index][0], -objectives[index][2],
            signature(index)))
        picks['reserve_first'] = min(range(len(frontier)), key=lambda index: (
            -objectives[index][2], -objectives[index][1], -objectives[index][0],
            signature(index)))
    return picks, objectives, normalized, distances


def tolerance_pick_key(max_exceedance_tolerance_hours: float,
                       reserve_loss_tolerance_points: float) -> str:
    """Canonical label for one ordered-tolerance pick (experiment metadata)."""
    return (f'tolE{float(max_exceedance_tolerance_hours):g}'
            f'_tolR{float(reserve_loss_tolerance_points):g}')


def select_tolerance_pick(
    frontier: Sequence[Any],
    *,
    max_exceedance_tolerance_hours: float,
    reserve_loss_tolerance_points: float,
) -> int | None:
    """Ordered-tolerance pick on the explicit 3D ``(W_eff, E, Reserve)`` frontier.

    Deterministic sequential rule (all tolerances caller-supplied, never
    hard-coded physiological constants):

    1. Let ``min_E`` be the smallest severe-fatigue exceedance hours ``E`` on
       the frontier; keep ``E <= min_E + max_exceedance_tolerance_hours``.
    2. Within that E-filtered set, let ``max_R`` be the largest endpoint
       ReserveScore; keep ``R >= max_R - reserve_loss_tolerance_points``.
    3. Maximize ``W_eff`` within the surviving set; ties break by smaller E,
       larger R, then the lexicographically smaller candidate signature.

    ``max_R`` is evaluated inside the E-filtered set as specified by the
    ordered rule, not over the unfiltered frontier. Returns ``None`` only for
    an empty frontier; validation rejects negative/non-finite tolerances.
    """
    for label, value in (
            ('max_exceedance_tolerance_hours', max_exceedance_tolerance_hours),
            ('reserve_loss_tolerance_points', reserve_loss_tolerance_points)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValueError(f'{label} must be a finite nonnegative number')
    if not frontier:
        return None
    objectives = [project_candidate(candidate, NEW_3D_POLICY)
                  for candidate in frontier]
    exceedance = [-objective[1] for objective in objectives]
    reserve = [objective[2] for objective in objectives]
    min_exceedance = min(exceedance)
    eligible_exceedance = [
        index for index, value in enumerate(exceedance)
        if value <= min_exceedance + float(max_exceedance_tolerance_hours)
    ]
    max_reserve_in_eligible = max(reserve[index] for index in eligible_exceedance)
    eligible_reserve = [
        index for index in eligible_exceedance
        if reserve[index] >= max_reserve_in_eligible
        - float(reserve_loss_tolerance_points)
    ]
    return min(eligible_reserve, key=lambda index: (
        -objectives[index][0], exceedance[index], -reserve[index],
        frontier[index].signature))
