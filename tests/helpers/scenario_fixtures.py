"""Loader for the canonical mini scenario fixtures (TESTING.md Section 2).

The three fixtures under ``tests/fixtures/scenarios/`` are deterministic,
lightweight, single-timezone inputs for rule / mechanism / API tests:

- ``steady_day``: routine 48 h schedule, no conflicts, no cross-timezone;
- ``night_duty_conflict``: night duty overlapping the habitual sleep window
  plus the duty-adjacent short-fragment boundary;
- ``roster_minimal``: minimal ``/api/v1/roster/confirm`` request body.

The real 120 h Eva scenarios under ``rooster_eval/scenarios/`` remain
scientific-regression / E2E-smoke assets only. History in the scenario
fixtures reaches at least 24 h before ``now_utc``, so they are also valid
inputs for the real Layer 2 evaluator when a test deliberately needs it.
"""
from __future__ import annotations

import json
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

from app.contracts.time import dt, stamp

FIXTURE_DIR = Path(__file__).resolve().parents[1] / 'fixtures' / 'scenarios'

STEADY_DAY = 'steady_day'
NIGHT_DUTY_CONFLICT = 'night_duty_conflict'
ROSTER_MINIMAL = 'roster_minimal'

SCENARIO_SCHEMA = 'rooster-test-scenario-v1'
ROSTER_SCHEMA = 'rooster-test-roster-v1'

_REQUIRED_SCENARIO = ('schema_version', 'scenario_id', 'now_utc', 'horizon_hours',
                      'profile', 'initial_state', 'events')
_REQUIRED_ROSTER_BODY = ('user_id', 'file_sha256', 'coverage_month', 'proposal', 'profile')


def load_scenario_fixture(name: str) -> dict:
    """Load and structurally validate one canonical fixture by name."""
    path = FIXTURE_DIR / f'{name}.json'
    fixture = json.loads(path.read_text(encoding='utf-8'))
    schema = fixture.get('schema_version')
    if schema == SCENARIO_SCHEMA:
        missing = [key for key in _REQUIRED_SCENARIO if key not in fixture]
        if missing:
            raise ValueError(f'{path.name}: missing fields {missing}')
        if float(fixture['horizon_hours']) < 24.0 or float(fixture['horizon_hours']) > 48.0:
            raise ValueError(f'{path.name}: mini scenario horizons must stay within 24-48 h')
    elif schema == ROSTER_SCHEMA:
        body = fixture.get('confirm_body')
        missing = [key for key in _REQUIRED_ROSTER_BODY if not (body or {}).get(key)]
        if missing:
            raise ValueError(f'{path.name}: confirm_body missing fields {missing}')
    else:
        raise ValueError(f'{path.name}: unsupported schema_version {schema!r}')
    return fixture


def planner_view(fixture: dict) -> dict:
    """Timeline-snapshot view of a scenario fixture for Layer 2 / rule inputs."""
    horizon = float(fixture['horizon_hours'])
    return {'snapshot_id': f"test-fixture:{fixture['scenario_id']}",
            'revision': 1,
            'now_utc': fixture['now_utc'],
            'horizon_end_utc': stamp(dt(fixture['now_utc']) + timedelta(hours=horizon)),
            'profile': deepcopy(fixture['profile']),
            'initial_state': deepcopy(fixture.get('initial_state') or {}),
            'events': deepcopy(fixture['events'])}


def confirm_body(fixture: dict) -> dict:
    """Deep-copied ``/api/v1/roster/confirm`` request body of the roster fixture."""
    return deepcopy(fixture['confirm_body'])
