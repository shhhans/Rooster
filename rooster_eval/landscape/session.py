"""In-memory Eva scenario augmentation and session factory.

Committed scenario JSON files and SQLite databases are never touched.  Track A
and Track B fixtures inject explicit Commitment (and one declared location)
events into a deep copy of the committed planner snapshot only.  Base
``PlannerToolSession`` kernels are cached read-only and each case gets an
isolated mutable session shell (landscape + sleep draft) sharing the immutable
kernel/geometry.  This keeps the suite fast while every tool call still runs
through the real ``app.planner.tools.PlannerToolSession``.
"""
from copy import deepcopy
from datetime import timedelta

from app.contracts.time import dt, stamp
from app.planner.tools import PlannerToolSession

from .constants import (AUGMENT_A, AUGMENT_E, AUGMENT_NONE)

from rooster_eval.ablation.fixtures import Scenario
from rooster_eval.ablation.provider import mock_valid_blocks

_BASE_SESSIONS = {}


def baseline_sleep_plan(scenario: Scenario) -> list[dict]:
    """Deterministic initial Sleep Plan for one Eva scenario."""
    return [deepcopy(dict(block)) for block in mock_valid_blocks(scenario)]


def _commitment(event_id, start, end, *, locked, timezone_name):
    return {
        'id': event_id,
        'kind': 'commitment',
        'locked': bool(locked),
        'start_utc': stamp(start),
        'end_utc': stamp(end),
        'source': 'user',
        'timezone': timezone_name,
    }


def augmented_events(scenario: Scenario, augmentation: str) -> list[dict]:
    """Deterministic in-memory fixture events for one augmentation variant."""
    if augmentation in (None, AUGMENT_NONE):
        return []
    t0 = dt(scenario.reference_time_utc)
    timezone_name = str(scenario.profile.get('home_timezone') or 'UTC')

    def at(hours):
        return t0 + timedelta(hours=float(hours))

    if augmentation == AUGMENT_A:
        return [
            _commitment('landscape-commit-fixed-cross', at(-1), at(1),
                        locked=True, timezone_name=timezone_name),
            _commitment('landscape-commit-fixed-1', at(30), at(32),
                        locked=True, timezone_name=timezone_name),
            _commitment('landscape-commit-fixed-2', at(32), at(33),
                        locked=True, timezone_name=timezone_name),
            _commitment('landscape-commit-flex-1', at(33), at(35),
                        locked=False, timezone_name=timezone_name),
            _commitment('landscape-commit-flex-2', at(108), at(122),
                        locked=False, timezone_name=timezone_name),
            {
                'id': 'landscape-location-lhr',
                'kind': 'location',
                'location': 'LHR',
                'timezone': 'Europe/London',
                'start_utc': stamp(at(18)),
                'end_utc': stamp(at(45)),
                'source': 'user',
            },
        ]
    if augmentation == AUGMENT_E:
        return [
            _commitment('landscape-e-fixed-cross', at(-0.5), at(0.5),
                        locked=True, timezone_name=timezone_name),
            _commitment('landscape-e-flex-1', at(12), at(14),
                        locked=False, timezone_name=timezone_name),
            _commitment('landscape-e-flex-2', at(14), at(15),
                        locked=False, timezone_name=timezone_name),
            _commitment('landscape-e-fixed-tail', at(110), at(121),
                        locked=True, timezone_name=timezone_name),
        ]
    raise ValueError(f'unknown landscape augmentation: {augmentation!r}')


def augmented_snapshot(scenario: Scenario, augmentation: str) -> dict:
    snapshot = deepcopy(scenario.planner_snapshot())
    snapshot['events'] = list(snapshot.get('events') or []) + deepcopy(
        augmented_events(scenario, augmentation))
    return snapshot


def _base_session(scenario: Scenario, augmentation: str) -> PlannerToolSession:
    key = (
        scenario.scenario_id,
        str(scenario.fixture.get('fixture_sha256') or ''),
        str(scenario.reference_time_utc),
        float(scenario.horizon_hours),
        str(augmentation or AUGMENT_NONE),
    )
    base = _BASE_SESSIONS.get(key)
    if base is None:
        base = PlannerToolSession(
            augmented_snapshot(scenario, augmentation),
            reference_time_utc=scenario.reference_time_utc,
            horizon_hours=scenario.horizon_hours,
            initial_sleep_blocks=baseline_sleep_plan(scenario),
        )
        _BASE_SESSIONS[key] = base
    return base


def create_landscape_session(scenario: Scenario,
                             augmentation: str = AUGMENT_NONE
                             ) -> PlannerToolSession:
    """Return an isolated mutable session backed by the real planner tools."""
    base = _base_session(scenario, augmentation)
    session = PlannerToolSession.__new__(PlannerToolSession)
    session.timeline_snapshot = deepcopy(base.timeline_snapshot)
    session._base_snapshot = deepcopy(base._base_snapshot)
    session._effective_snapshot = deepcopy(base._effective_snapshot)
    session._physiology_config = base._physiology_config
    session._enable_sleep_inertia = base._enable_sleep_inertia
    session._base_snapshot_id = base._base_snapshot_id
    session._draft_revision = base._draft_revision
    session._block_id_counter = base._block_id_counter
    session._commitments = deepcopy(base._commitments)
    session.kernel = base.kernel
    session.reference_time_utc = base.reference_time_utc
    session.horizon_hours = base.horizon_hours
    session.geometry = base.geometry
    session.timezone_name = base.timezone_name
    session.snapshot_id = base.snapshot_id
    session.landscape = deepcopy(base.landscape)
    session.sleep_draft = deepcopy(base.sleep_draft)
    session.last_search_result = None
    session._turn = 0
    return session
