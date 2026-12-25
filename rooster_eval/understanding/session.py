"""Deterministic session seeding shared by the suite builder and runner.

Every understanding v2 scenario session is backed by the real read-only
``app.planner.tools.PlannerToolSession`` with a deterministic initial Sleep
Plan so ``observe`` exposes objective physiological diagnostics for T7.  The
plan is the habitual home-timezone sleep window clipped to the free sleepable
spans (the same deterministic baseline plan used by the offline ablation mock);
it is an evaluation input only and never mutates any scenario fixture or
database.
"""
from copy import deepcopy

from rooster_eval.ablation.fixtures import Scenario
from rooster_eval.ablation.provider import mock_valid_blocks

from app.planner.tools import PlannerToolSession


def baseline_sleep_plan(scenario: Scenario) -> list[dict]:
    """Deterministic initial Sleep Plan for one Eva scenario."""
    return [deepcopy(dict(block)) for block in mock_valid_blocks(scenario)]


def create_scenario_session(scenario: Scenario) -> PlannerToolSession:
    """Create the real read-only planner tool session for one scenario."""
    return PlannerToolSession(
        deepcopy(scenario.planner_snapshot()),
        reference_time_utc=scenario.reference_time_utc,
        horizon_hours=scenario.horizon_hours,
        initial_sleep_blocks=baseline_sleep_plan(scenario),
    )
