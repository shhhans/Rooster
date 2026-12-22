"""Layer 3 deterministic physiological Pareto planner (ADR-0005).

Single top-level public facade: :func:`plan_sleep_schedules`. The package
depends only on public Layer 1 (``app.sleep_model.api``) and Layer 2
(``app.evaluation``) APIs, never on the retired legacy planning package, and
never seeds the passive instinctive baseline into the solver candidate pool
(that baseline is benchmarked independently in offline ablation).
"""
from .models import (PlannerCandidate, PlannerMetrics, PlannerPolicyPicks,
                     PlannerResult, PlannerStats)
from .pipeline import plan_sleep_schedules

__all__ = [
    'plan_sleep_schedules',
    'PlannerCandidate',
    'PlannerMetrics',
    'PlannerPolicyPicks',
    'PlannerResult',
    'PlannerStats',
]
