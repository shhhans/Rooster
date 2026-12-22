"""Stage 3: 4D Pareto frontier and min-max normalized Utopia Knee selection."""
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Sequence, Tuple

from .models import PlannerMetrics


@dataclass(frozen=True)
class EvaluatedPlan:
    blocks: Tuple[Dict[str, Any], ...]
    report: Any
    metrics: PlannerMetrics
    source: str

    @property
    def objective(self) -> Tuple[float, float, float, float]:
        return self.metrics.objective_vector

    @property
    def signature(self) -> Tuple[Tuple[str, str], ...]:
        return tuple((block['start_utc'], block['end_utc']) for block in self.blocks)


def metrics_from_report(report: Any) -> PlannerMetrics:
    """Extract the four Layer 2 outcome dimensions from a report.

    - **Off-Duty Waking Quality**: ``waking_quality.w_eff`` (maximize);
    - **Slow-Debt** recovery: endpoint ``ReserveScore``,
      ``recovery_curve.reserve_score[-1]`` (maximize);
    - internal-phase **Composite Phase Deviation**:
      ``circadian_alignment.mean_cpd_hours`` (minimize);
    - **Habit** / flexible **Commitment** fit: negative sum of
      ``habit_deviation_hours`` and ``flexible_commitment_overlap_hours``
      (maximize).
    """
    quality = report.waking_quality
    reserve_scores = report.recovery_curve.reserve_score
    if not reserve_scores:
        raise ValueError('Layer 2 report has an empty ReserveScore curve')
    return PlannerMetrics(
        off_duty_waking_quality=float(quality.w_eff),
        reserve_score=float(reserve_scores[-1]),
        cpd_mean_hours=float(report.circadian_alignment.mean_cpd_hours),
        habit_commitment_alignment=float(
            -(float(quality.habit_deviation_hours)
              + float(quality.flexible_commitment_overlap_hours))),
    )


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def extract_frontier(evaluated: Sequence[EvaluatedPlan]) -> List[EvaluatedPlan]:
    """Strict 4D Pareto non-dominated frontier (all dimensions maximize)."""
    frontier = []
    for index, candidate in enumerate(evaluated):
        if not any(
            dominates(other.objective, candidate.objective)
            for other_index, other in enumerate(evaluated)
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
    """Deterministic named picks over the frontier (indices into ``frontier``).

    Tie-breaking rule: all comparisons use the oriented 4D vector
    (``w_eff``, ``reserve_score``, ``-cpd_mean``, ``habit_fit``). Extremes
    break ties by the remaining oriented dimensions in that fixed order,
    then by the lexicographically smaller canonical block signature.
    ``balanced`` minimizes the exact Euclidean distance to ``(1, 1, 1, 1)``
    in the min-max normalized space; ties break by the lexicographically
    larger oriented raw vector, then by the smaller canonical signature.
    """
    if not frontier:
        return {}

    def signature(index: int) -> Tuple[Tuple[str, str], ...]:
        return frontier[index].signature

    def extreme(dimension: int) -> int:
        def key(index: int):
            objective = frontier[index].objective
            remaining = tuple(-objective[d] for d in range(4) if d != dimension)
            return (-objective[dimension],) + remaining + (signature(index),)
        return min(range(len(frontier)), key=key)

    distances = [utopia_distance(row) for row in normalized]
    balanced = min(range(len(frontier)), key=lambda index: (
        distances[index],) + tuple(-value for value in frontier[index].objective)
        + (signature(index),))
    return {
        'balanced': balanced,
        'waking_first': extreme(0),
        'recovery_first': extreme(1),
        'habit_aligned': extreme(3),
    }
