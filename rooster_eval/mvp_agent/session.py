"""Isolated production ``PlannerToolSession`` factory over frozen Eva fixtures.

Every case starts from a committed Eva A-F fixture snapshot copied into a
fresh in-memory session.  The default wall-clock convention is Home Port
``Asia/Shanghai`` (UTC+8).  A deterministic baseline sleep draft is seeded
with neutral block ids, and optional pre-seeded independent landscape pulls
are applied through the real ``modify_landscape`` tool before the agent runs.
No SQLite database is ever opened or modified.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable, Mapping

from app.planner.tools import PlannerToolSession

from rooster_eval.ablation.fixtures import Scenario, load_scenarios
from rooster_eval.ablation.provider import mock_valid_blocks

from .constants import HOME_TIMEZONE, NEUTRAL_SNAPSHOT_ID


def load_scenario_map(fixture_dir=None) -> dict[str, Scenario]:
    """Load committed Eva fixtures keyed by their frozen moment (A-F)."""
    by_moment: dict[str, Scenario] = {}
    for scenario in load_scenarios(fixture_dir):
        moment = str(scenario.fixture.get('frozen_moment') or '')
        if not moment:
            raise ValueError(
                f"{scenario.scenario_id}: missing frozen_moment")
        by_moment[moment] = scenario
    return by_moment


def initial_sleep_blocks(scenario: Scenario) -> list[dict[str, Any]]:
    """Baseline gate-valid sleep draft with neutral ids assigned by session."""
    blocks: list[dict[str, Any]] = []
    for block in mock_valid_blocks(scenario):
        blocks.append({
            'start_utc': str(block['start_utc']),
            'end_utc': str(block['end_utc']),
            'role': str(block.get('role', 'main')),
        })
    return blocks


def create_mvp_session(scenario: Scenario,
                       preseed_landscape_ops: Iterable[Mapping[str, Any]] = ()
                       ) -> PlannerToolSession:
    """Build one isolated real ``PlannerToolSession`` for a frozen scenario."""
    snapshot = deepcopy(scenario.planner_snapshot())
    # Keep the evaluation fixture namespace out of model-visible observe output.
    snapshot['snapshot_id'] = NEUTRAL_SNAPSHOT_ID
    session = PlannerToolSession(
        snapshot,
        reference_time_utc=scenario.reference_time_utc,
        horizon_hours=scenario.horizon_hours,
        initial_sleep_blocks=initial_sleep_blocks(scenario),
        timezone_name=HOME_TIMEZONE,
    )
    for op in preseed_landscape_ops:
        result = session.modify_landscape(dict(op))
        if not result.get('ok'):
            raise RuntimeError(
                f'preseed landscape fixture failed: {result.get("error")}')
    return session
