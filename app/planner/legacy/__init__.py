"""ARCHIVED early Layer 3 beam search + legacy 4D planner comparison.

This package is isolated from the production planner path.  New code must not
import it: the stable public entry point is
:func:`app.planner.plan_sleep_schedules`, whose default is the enhanced
``event_search`` search with the explicit 3D objective frontier (ADR-0006).

The archived modules remain reachable only through the explicit historical
comparison switch ``PlannerExperimentConfig(search_backend='beam',
policy_version='old_4d')`` (or the convenience
``plan_sleep_schedules_legacy`` wrapper).  They are kept solely for
reproducing ADR-0005-era comparisons.
"""
from __future__ import annotations

__all__: list[str] = []
