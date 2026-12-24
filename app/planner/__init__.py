"""Layer 3 deterministic physiological planner (ADR-0006).

Single top-level public facade: :func:`plan_sleep_schedules`, whose default is
the enhanced deterministic ``event_search`` + explicit 3D frontier with the
``more_daytime`` / ``less_fatigue`` / ``reserve_first`` lifestyle picks and
``balanced`` knee.  The archived ADR-0005 beam + legacy 4D comparison remains
reachable only through :func:`plan_sleep_schedules_legacy` or an explicit
``PlannerExperimentConfig(search_backend='beam', policy_version='old_4d')``.

The package depends only on public Layer 1 (``app.sleep_model.api``) and
Layer 2 (``app.evaluation``) APIs, never on the retired legacy planning
package, and never seeds the passive instinctive baseline into the solver
candidate pool (that baseline is benchmarked independently in offline
ablation).
"""
from .models import (PlannerCandidate, PlannerMetrics, PlannerPolicyPicks,
                     PlannerResult, PlannerStats)
from .pipeline import plan_sleep_schedules, plan_sleep_schedules_legacy

__all__ = [
    'plan_sleep_schedules',
    'plan_sleep_schedules_legacy',
    'PlannerCandidate',
    'PlannerMetrics',
    'PlannerPolicyPicks',
    'PlannerResult',
    'PlannerStats',
]
