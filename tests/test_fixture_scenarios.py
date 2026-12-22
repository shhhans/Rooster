"""Smoke tests for the canonical mini scenario fixtures (TESTING.md Section 2).

The three fixtures under ``tests/fixtures/scenarios/`` must keep their
declared contract: deterministic, single-timezone, 24-48 h horizons, with
the specific properties each canonical asset promises (steady_day conflict-
free; night_duty_conflict carrying the night-duty overlap and the short-
fragment boundary; roster_minimal a valid confirm request body).
"""
import pytest
from datetime import timedelta

from app.contracts.time import dt, interval

from tests.helpers.scenario_fixtures import (NIGHT_DUTY_CONFLICT, ROSTER_MINIMAL, STEADY_DAY,
                                             confirm_body, load_scenario_fixture, planner_view)


def test_steady_day_is_conflict_free_and_single_timezone():
    fixture = load_scenario_fixture(STEADY_DAY)
    assert fixture['horizon_hours'] == 48.0
    assert fixture['profile']['home_timezone'] == 'UTC'
    assert all(event.get('timezone', 'UTC') == 'UTC' for event in fixture['events'])
    duties = [interval(event) for event in fixture['events'] if event['kind'] == 'duty']
    histories = [interval(event) for event in fixture['events'] if event['kind'] == 'sleep_actual']
    # no duty overlaps any historical (habitual) sleep window: no conflicts pre-baked
    for duty_start, duty_end in duties:
        for sleep_start, sleep_end in histories:
            assert duty_start >= sleep_end or duty_end <= sleep_start
    # history reaches at least 24 h before now_utc (real-evaluator warmup compatible)
    now = dt(fixture['now_utc'])
    assert min(end for _, end in histories) >= now - timedelta(hours=48)
    assert any(start <= now - timedelta(hours=24) <= end
               for start, end in histories)


def test_night_duty_conflict_has_overlap_and_fragment_boundary():
    fixture = load_scenario_fixture(NIGHT_DUTY_CONFLICT)
    duties = sorted((interval(event) for event in fixture['events'] if event['kind'] == 'duty'))
    bed_hour = int(float(str(fixture['profile']['habit_bed_local']).split(':')[0]))
    wake_hour = int(float(str(fixture['profile']['habit_wake_local']).split(':')[0]))
    habitual = [(dt(fixture['now_utc']).replace(hour=bed_hour),
                 dt(fixture['now_utc']).replace(hour=wake_hour) + timedelta(days=1))]
    assert len(duties) == 2
    night_start, night_end = duties[0]
    # the night duty overlaps the habitual sleep window (22:00-07:00)
    assert any(night_start < sleep_end and sleep_start < night_end for sleep_start, sleep_end in habitual)
    # the short-fragment boundary: a short duty <= 1.7 h starting within 15 min of the night duty
    short_start, short_end = duties[1]
    assert (short_end - short_start) <= timedelta(hours=1.7)
    assert timedelta(minutes=0) <= short_start - night_end <= timedelta(minutes=15)


def test_roster_minimal_is_a_valid_confirm_body():
    fixture = load_scenario_fixture(ROSTER_MINIMAL)
    body = confirm_body(fixture)
    assert body['user_id'] and len(body['file_sha256']) == 64 and body['coverage_month']
    events = body['proposal']['proposed_events']
    assert events and events[0]['event_type'] == 'flight'
    payload = events[0]['schedule_payload']
    assert payload['departure'] and payload['arrival'] and payload['origin_tz'] == 'UTC'


def test_planner_view_is_a_valid_layer2_snapshot():
    for name in (STEADY_DAY, NIGHT_DUTY_CONFLICT):
        snapshot = planner_view(load_scenario_fixture(name))
        assert snapshot['now_utc'] and snapshot['horizon_end_utc']
        assert dt(snapshot['horizon_end_utc']) > dt(snapshot['now_utc'])
        assert snapshot['profile']['home_timezone'] == 'UTC'
        assert snapshot['events']
    # visibility contract: no history event ends after the knowledge cutoff
    snapshot = planner_view(load_scenario_fixture(STEADY_DAY))
    now = dt(snapshot['now_utc'])
    assert all(dt(event['end_utc']) <= now for event in snapshot['events']
               if event['kind'] == 'sleep_actual')


def test_unknown_fixture_name_raises():
    with pytest.raises(FileNotFoundError):
        load_scenario_fixture('missing_fixture')
    with pytest.raises(ValueError):
        load_scenario_fixture('../melatonin/parameters')  # wrong schema_version for this loader
