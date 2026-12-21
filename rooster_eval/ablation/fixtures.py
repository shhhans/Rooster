"""Fixture loading, validation and Layer 2 snapshot construction.

The committed JSON fixtures under ``rooster_eval/scenarios/`` are the single
benchmark truth for every Mock/Dry-Run test and offline run: no test depends
on a local ``.db``. Loading verifies the fixture content fingerprint, the
visibility contract (``end <= reference_time_utc``) and the 120 h planner-view
isolation (no duty at or after ``t0 + 120 h``).
"""
from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path

from app.contracts.time import dt, stamp

from .extractor import SCENARIO_SCHEMA_VERSION, fixture_fingerprint

DEFAULT_FIXTURE_DIR = Path(__file__).resolve().parent.parent / 'scenarios'


class FixtureError(ValueError):
    """A scenario fixture is missing, malformed or fails a guard."""


def validate_scenario(fixture):
    """Structural + contract validation of one scenario fixture."""
    if not isinstance(fixture, dict):
        raise FixtureError('fixture must be a JSON object')
    required = ('schema_version', 'scenario_id', 'reference_time_utc', 'horizon_hours',
                'profile', 'history', 'duties', 'tail_window', 'fixture_sha256')
    missing = [key for key in required if key not in fixture]
    if missing:
        raise FixtureError(f"{fixture.get('scenario_id', '<unnamed>')}: missing fields {missing}")
    if fixture['schema_version'] != SCENARIO_SCHEMA_VERSION:
        raise FixtureError(
            f"{fixture['scenario_id']}: unsupported schema_version {fixture['schema_version']!r}")
    if fixture_fingerprint(fixture) != fixture['fixture_sha256']:
        raise FixtureError(f"{fixture['scenario_id']}: content fingerprint mismatch")
    t0 = dt(fixture['reference_time_utc'])
    horizon_end = t0 + timedelta(hours=float(fixture['horizon_hours']))
    tail = fixture['tail_window']
    if dt(tail['start_utc']) != horizon_end:
        raise FixtureError(f"{fixture['scenario_id']}: tail_window start must equal the horizon end")
    for event in fixture['history']:
        if event.get('kind') != 'sleep_actual':
            raise FixtureError(f"{fixture['scenario_id']}: history entries must be sleep_actual")
        if dt(event['end_utc']) > t0:
            raise FixtureError(
                f"{fixture['scenario_id']}: visibility leak {event['id']} ends after the "
                'reference time')
    for event in fixture['duties']:
        if dt(event['start_utc']) >= horizon_end:
            raise FixtureError(
                f"{fixture['scenario_id']}: planner-view leak {event['id']} starts at or "
                'after the horizon end')
    for event in tail['duties']:
        if not (dt(event['start_utc']) < dt(tail['end_utc'])
                and dt(event['end_utc']) > horizon_end):
            raise FixtureError(
                f"{fixture['scenario_id']}: tail duty {event['id']} does not overlap the "
                'tail window')
    if 'home_timezone' not in fixture['profile']:
        raise FixtureError(f"{fixture['scenario_id']}: profile missing home_timezone")


class Scenario:
    """One validated frozen scenario fixture with its two snapshot views."""

    def __init__(self, fixture):
        validate_scenario(fixture)
        self.fixture = fixture

    @property
    def scenario_id(self):
        return self.fixture['scenario_id']

    @property
    def reference_time_utc(self):
        return self.fixture['reference_time_utc']

    @property
    def horizon_hours(self):
        return float(self.fixture['horizon_hours'])

    @property
    def profile(self):
        return self.fixture['profile']

    @property
    def history(self):
        return self.fixture['history']

    @property
    def duties(self):
        return self.fixture['duties']

    @property
    def tail_duties(self):
        return self.fixture['tail_window']['duties']

    @property
    def tail_end_utc(self):
        return self.fixture['tail_window']['end_utc']

    def planner_snapshot(self):
        """The only Timeline view any planner arm may see (no tail roster)."""
        return {'snapshot_id': f"rooster-eval:{self.scenario_id}", 'revision': 1,
                'now_utc': self.reference_time_utc,
                'horizon_end_utc': stamp(dt(self.reference_time_utc)
                                         + timedelta(hours=self.horizon_hours)),
                'profile': deepcopy(self.profile), 'initial_state': {},
                'events': deepcopy(self.history) + deepcopy(self.duties)}

    def full_snapshot(self):
        """The evaluation view including the tail roster (144 h horizon)."""
        return {'snapshot_id': f"rooster-eval:{self.scenario_id}", 'revision': 1,
                'now_utc': self.reference_time_utc, 'horizon_end_utc': self.tail_end_utc,
                'profile': deepcopy(self.profile), 'initial_state': {},
                'events': deepcopy(self.history) + deepcopy(self.duties)
                + deepcopy(self.tail_duties)}


def load_scenario(path) -> Scenario:
    path = Path(path)
    if not path.exists():
        raise FixtureError(f'scenario fixture not found: {path}')
    try:
        fixture = json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise FixtureError(f'{path.name}: invalid JSON ({exc})') from None
    return Scenario(fixture)


def load_scenarios(fixture_dir=None, scenario_ids=None) -> list[Scenario]:
    """Load (a subset of) the committed scenario fixtures, ordered by id."""
    directory = Path(fixture_dir) if fixture_dir is not None else DEFAULT_FIXTURE_DIR
    if not directory.exists():
        raise FixtureError(f'scenario fixture directory not found: {directory}')
    if scenario_ids:
        scenarios = [load_scenario(directory / f'{scenario_id}.json')
                     for scenario_id in scenario_ids]
    else:
        scenarios = [load_scenario(path) for path in sorted(directory.glob('*.json'))]
    if not scenarios:
        raise FixtureError(f'no scenario fixtures found in {directory}')
    ids = [scenario.scenario_id for scenario in scenarios]
    if len(set(ids)) != len(ids):
        raise FixtureError('duplicate scenario ids in fixture directory')
    return scenarios
