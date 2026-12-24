"""Tests for the committed Eva scenario fixtures and the snapshot views.

The committed fixtures are the only benchmark truth for Mock/Dry-Run tests:
no test may depend on a local ``.db``.
"""
import json
from datetime import datetime, timedelta, timezone

import pytest

from rooster_eval.ablation.extractor import DEFAULT_SOURCE_SHA256
from rooster_eval.ablation.fixtures import (FixtureError, Scenario, load_scenario,
                                            load_scenarios, validate_scenario)

UTC = timezone.utc


@pytest.fixture(scope='module')
def scenarios():
    return load_scenarios()


def test_six_committed_fixtures_load_and_validate(scenarios):
    assert len(scenarios) == 6
    ids = [scenario.scenario_id for scenario in scenarios]
    assert len(set(ids)) == 6
    for scenario in scenarios:
        assert scenario.fixture['schema_version'] == 'rooster-eval-scenario-v1'
        assert scenario.fixture['source']['db_sha256'] == DEFAULT_SOURCE_SHA256


def test_route_families_cover_all_three_sequence_families(scenarios):
    families = {scenario.fixture['route_family'] for scenario in scenarios}
    assert families == {'HKG-LHR', 'HKG-SYD', 'HKG-PEK'}
    moments = {scenario.fixture['frozen_moment'] for scenario in scenarios}
    assert moments == {'A', 'B', 'C', 'D', 'E', 'F'}


def test_commutes_are_injected_into_matching_scenario_windows(scenarios):
    by_id = {scenario.scenario_id: scenario for scenario in scenarios}

    def commute_ids(events):
        return [event['id'] for event in events if event['kind'] == 'commute']

    expected_horizon = {
        'eva-a-lhr-outbound-20261112T1300Z': {
            '20a3f9ac-a702-4862-9dec-2ae33da1e44a',
            'c3db5136-83a1-4503-9c68-f1ff48380736',
            '544dfb80-d4ff-4eff-975d-2fc22a24a11e',
            'b020d429-7c05-4c8b-8341-72bdd1fcce5e'},
        'eva-b-lhr-return-prep-20261114T1200Z': {
            '544dfb80-d4ff-4eff-975d-2fc22a24a11e',
            'b020d429-7c05-4c8b-8341-72bdd1fcce5e',
            '58a48255-63ee-488d-b84e-f07251b6c9fc',
            '0c333d94-6300-4dab-908c-81d6e2f6d30a'},
        'eva-c-syd-outbound-20261118T0400Z': {
            '58a48255-63ee-488d-b84e-f07251b6c9fc',
            '0c333d94-6300-4dab-908c-81d6e2f6d30a',
            '7ea5b899-8b8c-48ac-8eca-85ddcbe4dcfa',
            'a3fec59a-a747-43c7-8e95-4cd1ec4e4c02'},
        'eva-d-syd-arrival-20261119T1100Z': {
            '0c333d94-6300-4dab-908c-81d6e2f6d30a',
            '7ea5b899-8b8c-48ac-8eca-85ddcbe4dcfa',
            'a3fec59a-a747-43c7-8e95-4cd1ec4e4c02'},
        'eva-e-syd-return-recovery-20261120T1200Z': {
            'a3fec59a-a747-43c7-8e95-4cd1ec4e4c02'},
        'eva-f-pek-short-turn-20261130T0500Z': {
            'c659cdb5-f739-4b73-b4bc-6202678bb60a'},
    }
    for scenario_id, expected in expected_horizon.items():
        scenario = by_id[scenario_id]
        ids = commute_ids(scenario.duties)
        assert set(ids) == expected, scenario_id
        assert len(ids) == len(expected)
        assert scenario.fixture['provenance']['commute_event_count'] == len(expected)
        for event in scenario.duties:
            if event['kind'] == 'commute':
                assert event['source'] == 'system'
                assert event['start_utc'].endswith('Z') and event['end_utc'].endswith('Z')
    # Scenario B's 24 h tail carries the next day's commute and the crossing one.
    tail_ids = commute_ids(by_id['eva-b-lhr-return-prep-20261114T1200Z'].tail_duties)
    assert tail_ids == ['0c333d94-6300-4dab-908c-81d6e2f6d30a',
                        '7ea5b899-8b8c-48ac-8eca-85ddcbe4dcfa']
    # The archived history/source fingerprint stays the initial DB; commute
    # archive provenance is recorded without rolling back synthetic history.
    for scenario in scenarios:
        assert scenario.fixture['source']['db_sha256'] == DEFAULT_SOURCE_SHA256
        assert scenario.fixture['provenance']['commute_source_db_sha256'] == (
            '8da1dd140ca17186244b7aa1f0ae0ac045b685fbd621ecb78937ef0d669a9efa')


def test_visibility_contract_holds_for_every_committed_fixture(scenarios):
    for scenario in scenarios:
        t0 = datetime.fromisoformat(scenario.reference_time_utc.replace('Z', '+00:00'))
        horizon_end = t0 + timedelta(hours=120.0)
        tail_end = t0 + timedelta(hours=144.0)
        for event in scenario.history:
            assert event['kind'] == 'sleep_actual'
            assert datetime.fromisoformat(event['end_utc'].replace('Z', '+00:00')) <= t0
        for event in scenario.duties:
            start = datetime.fromisoformat(event['start_utc'].replace('Z', '+00:00'))
            end = datetime.fromisoformat(event['end_utc'].replace('Z', '+00:00'))
            assert start < horizon_end and end > t0
        for event in scenario.tail_duties:
            start = datetime.fromisoformat(event['start_utc'].replace('Z', '+00:00'))
            end = datetime.fromisoformat(event['end_utc'].replace('Z', '+00:00'))
            assert start < tail_end and end > horizon_end


def test_route_coverage_inside_windows(scenarios):
    by_family = {}
    for scenario in scenarios:
        by_family.setdefault(scenario.fixture['route_family'], []).append(scenario)
    assert by_family['HKG-LHR'], 'LHR scenarios missing'
    assert by_family['HKG-SYD'], 'SYD scenarios missing'
    assert by_family['HKG-PEK'], 'PEK scenarios missing'
    pek = by_family['HKG-PEK'][0]
    assert any(event.get('flight_id') == '0391' for event in pek.duties)


def test_fingerprint_detects_tampering(scenarios):
    scenario = scenarios[0]
    fixture = json.loads(json.dumps(scenario.fixture))
    fixture['duties'][0]['start_utc'] = '2026-01-01T00:00:00Z'
    with pytest.raises(FixtureError, match='fingerprint'):
        validate_scenario(fixture)


def test_planner_snapshot_excludes_tail_roster(scenarios):
    scenario = scenarios[0]
    planner = scenario.planner_snapshot()
    full = scenario.full_snapshot()
    horizon_end = datetime.fromisoformat(scenario.tail_end_utc.replace('Z', '+00:00'))
    planner_ids = {event['id'] for event in planner['events']}
    full_ids = {event['id'] for event in full['events']}
    assert planner_ids | {event['id'] for event in scenario.tail_duties} == full_ids
    for event in planner['events']:
        if event['kind'] in ('duty', 'flight'):
            start = datetime.fromisoformat(event['start_utc'].replace('Z', '+00:00'))
            assert start < horizon_end
    assert planner['now_utc'] == scenario.reference_time_utc
    assert full['horizon_end_utc'] == scenario.tail_end_utc


def test_planner_events_carry_history_and_profile(scenarios):
    scenario = scenarios[0]
    planner = scenario.planner_snapshot()
    assert planner['profile']['home_timezone'] == 'Asia/Shanghai'
    kinds = {event['kind'] for event in planner['events']}
    assert 'sleep_actual' in kinds and 'flight' in kinds
    assert len(planner['events']) == len(scenario.history) + len(scenario.duties)


def test_snapshot_identity_is_stable_per_view(scenarios):
    from app.sleep_model.contracts import digest
    scenario = scenarios[0]
    assert digest(scenario.planner_snapshot()) == digest(scenario.planner_snapshot())
    assert digest(scenario.full_snapshot()) == digest(scenario.full_snapshot())
    assert digest(scenario.planner_snapshot()) != digest(scenario.full_snapshot())


def test_missing_fixture_raises(tmp_path):
    with pytest.raises(FixtureError, match='not found'):
        load_scenario(tmp_path / 'nope.json')


def test_empty_fixture_dir_raises(tmp_path):
    with pytest.raises(FixtureError, match='no scenario fixtures'):
        load_scenarios(fixture_dir=tmp_path)


def test_scenario_id_subset_selection(scenarios):
    picked = load_scenarios(scenario_ids=[scenarios[0].scenario_id])
    assert [scenario.scenario_id for scenario in picked] == [scenarios[0].scenario_id]


def test_scenario_wrapper_rejects_non_dict():
    with pytest.raises(FixtureError, match='JSON object'):
        Scenario([])
