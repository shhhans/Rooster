"""Deterministic tests for the five planner tools and their OpenAI schemas.

Covers the pure deterministic tool foundation on the canonical ``steady_day``
fixture (no DB, no network, no RNG, no LLM, no instinctive simulator):
- 5-tool OpenAI-compatible JSON schema contract;
- ``observe`` five-block summary including the active Waking Landscape;
- ``inspect_landscape`` 15-minute local-timezone sampling;
- ``modify_landscape`` CRUD, slope presets and adversarial hard-zone conflict;
- ``modify_sleep`` draft/pinned seed handling without touching the landscape;
- ``search`` default warm start, automatic cold start with no sleep
  arrangement, explicit ``cold_start=True``, landscape guidance, dual metric
  columns and deduplicated lifestyle alternatives.
"""
from copy import deepcopy

import inspect

import pytest

from app.contracts.time import dt
from app.planner.landscape import (
    WakingSample,
    evaluate_waking_weight,
    intent_objective_for_evaluation,
    sample_landscape_window,
)
from app.planner.tools import (
    TOOL_NAMES,
    TOOL_SCHEMA_BY_NAME,
    TOOL_SCHEMAS,
    PlannerToolSession,
    execute_tool,
    get_tool_schemas,
)
from tests.helpers.scenario_fixtures import (
    STEADY_DAY,
    load_scenario_fixture,
    planner_view,
)

HOUR_US = 3_600_000_000
MINUTE_US = 60_000_000


def _h(hours):
    return int(round(hours * HOUR_US))


def _m(minutes):
    return int(round(minutes * MINUTE_US))


@pytest.fixture(scope='module')
def fixture():
    loaded = load_scenario_fixture(STEADY_DAY)
    return {
        'fixture': loaded,
        'snapshot': planner_view(loaded),
        'horizon': float(loaded['horizon_hours']),
    }


def _session(fixture, **kwargs):
    return PlannerToolSession(
        deepcopy(fixture['snapshot']),
        reference_time_utc=fixture['snapshot']['now_utc'],
        horizon_hours=fixture['horizon'],
        **kwargs,
    )


def _session_with_events(fixture, extra_events, **kwargs):
    snapshot = deepcopy(fixture['snapshot'])
    snapshot['events'] = list(snapshot.get('events') or []) + deepcopy(
        list(extra_events))
    return PlannerToolSession(
        snapshot,
        reference_time_utc=snapshot['now_utc'],
        horizon_hours=fixture['horizon'],
        **kwargs,
    )


def test_openai_tool_schemas_expose_exactly_six_deterministic_tools():
    assert TOOL_NAMES == (
        'observe', 'inspect_landscape', 'modify_commitment',
        'modify_landscape', 'modify_sleep', 'search')
    assert isinstance(TOOL_SCHEMAS, list)
    assert len(TOOL_SCHEMAS) == 6
    names = []
    for schema in TOOL_SCHEMAS:
        assert schema['type'] == 'function'
        function = schema['function']
        assert isinstance(function['name'], str)
        assert isinstance(function['description'], str)
        assert function['parameters']['type'] == 'object'
        assert isinstance(function['parameters']['properties'], dict)
        names.append(function['name'])
    assert tuple(names) == TOOL_NAMES
    assert set(TOOL_SCHEMA_BY_NAME) == set(TOOL_NAMES)
    commitment_props = TOOL_SCHEMA_BY_NAME['modify_commitment'][
        'function']['parameters']['properties']
    assert 'target_pct' in commitment_props
    assert 'timing' in commitment_props
    # No alertness or per-activity slope/tau selection parameter is exposed.
    assert 'alertness' not in commitment_props
    assert 'slope' not in commitment_props
    assert 'tau_hours' not in commitment_props
    # Deep copy: callers may mutate their returned list without touching ours.
    copied = get_tool_schemas()
    copied[0]['function']['name'] = 'mutated'
    assert TOOL_SCHEMAS[0]['function']['name'] == 'observe'


def test_observe_returns_five_high_signal_blocks_with_landscape(fixture):
    session = _session(fixture)
    result = execute_tool(session, 'observe', {})
    assert result['ok'] is True
    assert result['tool'] == 'observe'
    assert len(result['blocks']) == 5
    block_names = [block['block'] for block in result['blocks']]
    assert block_names == [
        'schedule', 'sleep_and_gate', 'objective_and_fatigue',
        'landscape_baseline', 'landscape_pulls']

    schedule = result['schedule']
    assert schedule['free_windows']
    assert schedule['duty']
    assert schedule['duty'][0]['id'] == 'steady-duty-day-1'
    assert schedule['duty'][0]['start_utc'] == '2026-06-01T09:00:00Z'
    assert schedule['fixed_commitments'] == []
    assert schedule['flexible_commitments'] == []
    assert 'commute' in schedule

    # Before any sleep draft the sleep/gate block is explicit and honest.
    assert result['sleep_and_gate']['has_sleep_plan'] is False
    assert result['sleep_and_gate']['gate_passed'] is None

    baseline = result['landscape_baseline']
    assert baseline['baseline_mode'] == 'local_daytime'
    assert baseline['edge_tau_hours'] == pytest.approx(0.45)
    assert baseline['curve'] == 'double_sigmoid_daytime'
    assert 'baseline_mode=local_daytime' in baseline['one_line']
    assert result['landscape_pulls']['pull_count'] == 0

    # Add one pull with inference provenance; observe shows baseline + detail.
    session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'evening',
        'start_utc': '2026-06-01T19:00:00Z',
        'end_utc': '2026-06-01T22:00:00Z',
        'target_pct': 160, 'slope': 'gentle', 'evidence_id': 'vague-evening',
        'inferred': True,
    })
    observed = session.observe()
    assert observed['landscape_pulls']['pull_count'] == 1
    pull = observed['landscape_pulls']['pulls'][0]
    assert pull['pull_id'] == 'evening'
    assert pull['target_pct'] == pytest.approx(160.0)
    assert pull['slope'] == 'gentle'
    assert pull['tau_hours'] == pytest.approx(1.20)
    assert pull['inferred'] is True
    assert pull['evidence_id'] == 'vague-evening'
    assert result['tool'] == 'observe'


def test_observe_exposes_profile_actual_sleep_and_duty_metadata(fixture):
    snapshot = deepcopy(fixture['snapshot'])
    snapshot['events'].append({
        'id': 'flight-metadata', 'kind': 'flight',
        'start_utc': '2026-06-01T17:30:00Z',
        'end_utc': '2026-06-01T19:00:00Z',
        'timezone': 'Asia/Hong_Kong', 'source': 'system',
        'flight_id': '9999', 'origin': 'HKG', 'destination': 'LHR',
        'origin_timezone': 'Asia/Hong_Kong',
        'destination_timezone': 'Europe/London',
    })
    session = PlannerToolSession(
        snapshot, reference_time_utc=snapshot['now_utc'],
        horizon_hours=fixture['horizon'])
    observed = session.observe()
    # Additive top-level profile keeps the original user Habit fields.
    assert observed['profile'] == snapshot['profile']
    # Explicit completed Actual Sleep history list (read-only, additive).
    actual = observed['schedule']['actual_sleep']
    assert [event['id'] for event in actual] == [
        'steady-hist-sleep-1', 'steady-hist-sleep-2']
    assert actual[0]['timezone'] == 'UTC'
    assert actual[0]['start_utc'] == '2026-05-30T23:00:00Z'
    assert actual[0]['end_utc'] == '2026-05-31T07:00:00Z'
    flight = next(event for event in observed['schedule']['duty']
                  if event['id'] == 'flight-metadata')
    assert flight['kind'] == 'flight'
    assert flight['flight_id'] == '9999'
    assert flight['origin'] == 'HKG' and flight['destination'] == 'LHR'
    assert flight['origin_timezone'] == 'Asia/Hong_Kong'
    assert flight['destination_timezone'] == 'Europe/London'
    assert flight['timezone'] == 'Asia/Hong_Kong'
    assert flight['source'] == 'system'


def test_observe_reports_sleep_block_gate_and_severe_fatigue_when_drafted(fixture):
    session = _session(fixture)
    # Night schedule from 23:00 to 07:00 next day is a valid draft seed.
    draft = session.modify_sleep({
        'blocks': [{
            'start_utc': '2026-06-01T23:00:00Z',
            'end_utc': '2026-06-02T07:00:00Z',
            'role': 'main',
        }],
        'pinned': [0],
    })
    assert draft['ok'] is True
    observed = session.observe()
    sleep = observed['sleep_and_gate']
    assert sleep['has_sleep_plan'] is True
    assert len(sleep['sleep_blocks']) == 1
    assert sleep['sleep_blocks'][0]['pinned'] is True
    assert sleep['sleep_blocks'][0]['start_utc'] == '2026-06-01T23:00:00Z'
    assert sleep['gate_passed'] is True
    assert sleep['failure_codes'] == []
    assert sleep['block_diagnostics']
    objective = observed['objective_and_fatigue']
    raw = objective['raw_metrics']
    assert set(raw) == {'w_eff', 'exceedance_hours', 'reserve_score_end'}
    assert raw['w_eff'] >= 0.0
    assert raw['exceedance_hours'] >= 0.0
    assert 0.0 <= raw['reserve_score_end'] <= 100.0
    assert isinstance(objective['severe_fatigue_periods'], list)


def test_inspect_landscape_samples_15_minute_local_window(fixture):
    session = _session(fixture)
    session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'morning-peak',
        'start_local': '2026-06-01T16:00:00',
        'end_local': '2026-06-01T20:00:00',
        'timezone': 'Asia/Shanghai',
        'target_pct': 180, 'slope': 'sharp',
    })
    # Local 15:00-17:00 Asia/Shanghai == 07:00-09:00 UTC inside the horizon.
    result = session.inspect_landscape({
        'start_local': '2026-06-01T15:00:00',
        'end_local': '2026-06-01T17:00:00',
        'timezone': 'Asia/Shanghai',
        'step_minutes': 15,
    })
    assert result['ok'] is True
    assert result['timezone'] == 'Asia/Shanghai'
    assert result['start_utc'] == '2026-06-01T07:00:00Z'
    assert result['end_utc'] == '2026-06-01T09:00:00Z'
    # 2 hours every 15 minutes including both aligned endpoints => 9 samples.
    assert result['sample_count'] == 9
    assert len(result['samples']) == 9
    assert result['samples'][0]['t_us'] == 0
    assert result['samples'][0]['t_utc'] == '2026-06-01T07:00:00Z'
    assert result['samples'][0]['local_time'].startswith(
        '2026-06-01T15:00:00')
    assert result['samples'][-1]['t_us'] == _h(2)
    assert result['samples'][-1]['t_utc'] == '2026-06-01T09:00:00Z'

    geometry = session.geometry
    expected = sample_landscape_window(
        session.landscape, geometry, 0, _h(2), step_minutes=15)
    assert len(expected) == len(result['samples'])
    for reported, sample in zip(result['samples'], expected):
        assert reported['t_us'] == sample.t_us
        assert reported['base_pct'] == pytest.approx(
            sample.base_pct, abs=1e-12)
        assert reported['composed_pct'] == pytest.approx(
            sample.composed_pct, abs=1e-12)
        assert reported['delta_pct'] == pytest.approx(
            sample.delta_pct, abs=1e-12)
        point = evaluate_waking_weight(
            sample.t_us, session.landscape, geometry)
        assert reported['composed_pct'] == pytest.approx(point, abs=1e-12)
    # The pull adds positive terrain near its midpoint (local 18:00 later).
    late = session.inspect_landscape({
        'start_local': '2026-06-01T17:00:00',
        'end_local': '2026-06-01T18:00:00',
        'timezone': 'Asia/Shanghai',
        'step_minutes': 15,
    })
    assert late['samples'][-1]['delta_pct'] > 0.0

    out_of_window = session.inspect_landscape({
        'start_utc': '2026-06-01T06:00:00Z',
        'end_utc': '2026-06-01T08:00:00Z',
        'step_minutes': 15,
    })
    assert out_of_window['ok'] is False


def test_modify_landscape_crud_slope_presets_and_conflict_rejection(fixture):
    session = _session(fixture)
    base = session.landscape
    # Sharp/medium/gentle semantic slopes map to the documented tau presets.
    for slope, tau_hours in (
            ('sharp', 0.25), ('medium', 0.50), ('gentle', 1.20)):
        result = session.modify_landscape({
            'action': 'upsert_pull', 'pull_id': f'p-{slope}',
            'start_us': _h(18), 'end_us': _h(21),
            'target_pct': 150, 'slope': slope,
        })
        assert result['ok'] is True
        assert result['written'] is True
        assert result['pull']['tau_us'] == int(round(tau_hours * HOUR_US))
        assert result['pull']['tau_hours'] == pytest.approx(tau_hours)
        assert result['pull']['slope'] == slope
    assert len(session.landscape.pulls) == 3

    # Same pull_id replaces in place; no stacked layer.
    replaced = session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'p-sharp',
        'start_us': _h(18), 'end_us': _h(22),
        'target_pct': 40, 'slope': 'gentle',
    })
    assert replaced['ok'] is True and replaced['replaced'] is True
    assert len(session.landscape.pulls) == 3
    assert next(p for p in session.landscape.pulls
                if p.pull_id == 'p-sharp').target_pct == pytest.approx(40.0)

    # Removing every pull restores the exact pure baseline terrain.
    for pull_id in ('p-sharp', 'p-medium', 'p-gentle'):
        removed = session.modify_landscape({
            'action': 'remove_pull', 'pull_id': pull_id})
        assert removed['ok'] is True
        assert removed['written'] is True
    assert session.landscape.pulls == ()
    assert session.landscape == base
    assert session.modify_landscape({
        'action': 'remove_pull', 'pull_id': 'missing'})['status'] == 'not_found'

    # Baseline changes separately from pull reset.
    baseline = session.modify_landscape({
        'action': 'set_baseline', 'baseline_mode': 'home_daytime',
        'edge_tau_hours': 0.8})
    assert baseline['ok'] is True
    assert session.landscape.baseline_mode == 'home_daytime'
    assert session.landscape.edge_tau_hours == pytest.approx(0.8)
    session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'keep',
        'start_us': _h(18), 'end_us': _h(20), 'target_pct': 120})
    reset = session.modify_landscape({
        'action': 'reset', 'baseline_mode': 'local_daytime'})
    assert reset['ok'] is True
    assert session.landscape.pulls == ()
    assert session.landscape.baseline_mode == 'local_daytime'

    # Adversarial sample: target 100% inside hard duty zone (09:00-17:00 UTC
    # on 2026-06-01; relative 02:00-10:00) must be rejected with an explicit
    # conflict diagnostic and zero silent write.
    before = session.landscape
    conflict = session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'duty-sleep',
        'start_utc': '2026-06-01T10:00:00Z',
        'end_utc': '2026-06-01T12:00:00Z',
        'target_pct': 200, 'slope': 'sharp',
    })
    assert conflict['ok'] is False
    assert conflict['status'] == 'conflict'
    assert conflict['written'] is False
    assert conflict['landscape_unchanged'] is True
    diagnostic = conflict['conflict_diagnostic']
    assert diagnostic['code'] == 'outside_personal_waking_domain'
    assert 'personal waking domain' in diagnostic['message']
    assert diagnostic['coverage_fraction'] == 1.0
    assert diagnostic['covered_us'] == _h(2)
    assert diagnostic['target_us'] == _h(2)
    assert any(span['id'] == 'steady-duty-day-1'
               for span in diagnostic['hard_spans'])
    assert session.landscape == before
    assert session.landscape.pulls == ()

    # Partial overlap is allowed (only 100%-covered targets are blocked),
    # writes the full requested window intact and reports coverage.
    partial = session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'edge-pull',
        'start_utc': '2026-06-01T08:00:00Z',
        'end_utc': '2026-06-01T10:00:00Z',
        'target_pct': 200,
    })
    assert partial['ok'] is True
    assert partial['written'] is True
    assert any(p.pull_id == 'edge-pull'
               for p in session.landscape.pulls)
    partial_diag = partial['partial_coverage_diagnostic']
    assert partial['partial_coverage'] == partial_diag
    assert partial['coverage_diagnostic'] == partial_diag
    assert partial_diag['code'] == 'partial_non_personal_overlap'
    assert partial_diag['coverage_fraction'] == pytest.approx(0.5)
    assert partial_diag['covered_us'] == _h(1)
    assert partial_diag['target_us'] == _h(2)
    assert partial_diag['uncovered_us'] == _h(1)
    assert partial_diag['truncated'] is False
    edge_pull = next(p for p in session.landscape.pulls
                     if p.pull_id == 'edge-pull')
    assert (edge_pull.start_us, edge_pull.end_us) == (_h(1), _h(3))
    assert (partial['pull']['start_us'], partial['pull']['end_us']) == (
        _h(1), _h(3))


def test_modify_landscape_allows_fixed_commitment_peak_and_valley_but_gate_blocks_sleep(
        fixture):
    fixed = {
        'id': 'fixed-evening-appointment',
        'kind': 'commitment', 'locked': True,
        'start_utc': '2026-06-01T18:00:00Z',
        'end_utc': '2026-06-01T20:00:00Z',
        'timezone': 'UTC',
    }
    session = _session_with_events(fixture, [fixed])
    observed = session.observe()
    assert any(item['id'] == 'fixed-evening-appointment'
               for item in observed['schedule']['fixed_commitments'])

    peak = session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'fixed-peak',
        'start_utc': '2026-06-01T18:00:00Z',
        'end_utc': '2026-06-01T20:00:00Z',
        'target_pct': 180, 'slope': 'medium',
    })
    assert peak['ok'] is True
    assert peak['status'] == 'created'
    assert peak['written'] is True
    valley = session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'fixed-valley',
        'start_utc': '2026-06-01T18:00:00Z',
        'end_utc': '2026-06-01T20:00:00Z',
        'target_pct': 30, 'slope': 'medium',
    })
    assert valley['ok'] is True
    assert valley['status'] == 'created'
    assert valley['written'] is True
    assert {pull.pull_id for pull in session.landscape.pulls} == {
        'fixed-peak', 'fixed-valley'}
    # Fixed Commitment remains visible in observe after landscape edits.
    assert any(
        item['id'] == 'fixed-evening-appointment'
        for item in session.observe()['schedule']['fixed_commitments'])

    # A Sleep Block in the same fixed Commitment still fails the Layer 2 gate.
    draft = session.modify_sleep({
        'blocks': [{
            'start_utc': '2026-06-01T18:00:00Z',
            'end_utc': '2026-06-01T20:00:00Z',
            'role': 'main',
        }],
    })
    assert draft['ok'] is True
    sleep = session.observe()['sleep_and_gate']
    assert sleep['has_sleep_plan'] is True
    assert sleep['gate_passed'] is False
    assert 'fixed_commitment_overlap' in sleep['failure_codes']
    direct = session.kernel.evaluate([{
        'id': 'sleep-draft-1',
        'start_utc': '2026-06-01T18:00:00Z',
        'end_utc': '2026-06-01T20:00:00Z',
        'role': 'main',
        'timezone': 'UTC',
    }])
    assert direct.gate_passed is False
    assert any('fixed_commitment_overlap' in codes
               for codes in direct.block_failure_codes)


def test_modify_landscape_rejects_duty_commute_union_atomically(fixture):
    commute = {
        'id': 'evening-commute',
        'kind': 'commute',
        'start_utc': '2026-06-01T17:00:00Z',
        'end_utc': '2026-06-01T18:00:00Z',
        'timezone': 'UTC',
    }
    session = _session_with_events(fixture, [commute])
    created = session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'existing-pull',
        'start_utc': '2026-06-01T18:00:00Z',
        'end_utc': '2026-06-01T19:00:00Z',
        'target_pct': 120, 'slope': 'medium',
    })
    assert created['ok'] is True
    before = session.landscape

    # 16:00-17:30Z is covered by the adjacent Duty [09,17) + Commute [17,18)
    # union though neither single span covers it alone. Updating an existing
    # pull_id is rejected atomically and preserves the old pull.
    rejected = session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'existing-pull',
        'start_utc': '2026-06-01T16:00:00Z',
        'end_utc': '2026-06-01T17:30:00Z',
        'target_pct': 200, 'slope': 'sharp',
    })
    assert rejected['ok'] is False
    assert rejected['status'] == 'conflict'
    assert rejected['written'] is False
    assert rejected['landscape_unchanged'] is True
    diagnostic = rejected['conflict_diagnostic']
    assert rejected['conflict'] == diagnostic
    assert diagnostic['code'] == 'outside_personal_waking_domain'
    assert diagnostic['coverage_fraction'] == 1.0
    assert diagnostic['covered_us'] == _h(1.5)
    assert diagnostic['target_us'] == _h(1.5)
    assert {span['id'] for span in diagnostic['hard_spans']} == {
        'steady-duty-day-1', 'evening-commute'}
    assert {span['hard_reason'] for span in diagnostic['hard_spans']} == {
        'duty', 'commute'}
    assert session.landscape == before
    existing = next(p for p in session.landscape.pulls
                    if p.pull_id == 'existing-pull')
    assert (existing.start_us, existing.end_us) == (_h(11), _h(12))
    assert existing.target_pct == pytest.approx(120.0)


def test_mixed_duty_and_fixed_commitment_window_is_not_rejected(fixture):
    fixed = {
        'id': 'fixed-evening',
        'kind': 'commitment', 'locked': True,
        'start_utc': '2026-06-01T17:00:00Z',
        'end_utc': '2026-06-01T19:00:00Z',
        'timezone': 'UTC',
    }
    session = _session_with_events(fixture, [fixed])
    # 16:00-18:00Z: half is Duty [09,17), half is fixed Commitment [17,19).
    # Fixed Commitment is not merged into the rejection set, so only partial
    # Duty overlap is reported and the intact window is written.
    result = session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'mixed-window',
        'start_utc': '2026-06-01T16:00:00Z',
        'end_utc': '2026-06-01T18:00:00Z',
        'target_pct': 150, 'slope': 'medium',
    })
    assert result['ok'] is True
    assert result['written'] is True
    assert result['status'] == 'created'
    partial = result['partial_coverage_diagnostic']
    assert result['partial_coverage'] == partial
    assert partial['code'] == 'partial_non_personal_overlap'
    assert partial['coverage_fraction'] == pytest.approx(0.5)
    assert partial['covered_us'] == _h(1)
    assert partial['target_us'] == _h(2)
    assert partial['uncovered_us'] == _h(1)
    assert partial['truncated'] is False
    assert {span['id'] for span in partial['hard_spans']} == {
        'steady-duty-day-1'}
    pull = next(p for p in session.landscape.pulls
                if p.pull_id == 'mixed-window')
    assert (pull.start_us, pull.end_us) == (_h(9), _h(11))
    assert result['pull']['start_us'] == _h(9)
    assert result['pull']['end_us'] == _h(11)


def test_fixed_commitment_pulls_change_intent_but_not_raw_metrics_or_gate(
        fixture):
    fixed = {
        'id': 'fixed-daytime',
        'kind': 'commitment', 'locked': True,
        'start_utc': '2026-06-01T18:00:00Z',
        'end_utc': '2026-06-01T20:00:00Z',
        'timezone': 'UTC',
    }
    session = _session_with_events(fixture, [fixed])
    raw_blocks = [{
        'id': 'sleep-draft-1',
        'start_utc': '2026-06-01T23:00:00Z',
        'end_utc': '2026-06-02T07:00:00Z',
        'role': 'main',
        'timezone': 'UTC',
    }]
    before = session.kernel.evaluate([dict(block) for block in raw_blocks])
    assert before.gate_passed is True
    raw_before = (
        float(before.w_eff),
        float(before.supra_exceedance_hours),
        float(before.reserve_score[-1]),
    )
    intent_before = intent_objective_for_evaluation(
        before, session.landscape, session.geometry)

    fixed_start, fixed_end = _h(11), _h(13)
    positive_q_samples = []
    for start, end, rt in zip(
            before.sample_starts_us, before.sample_ends_us,
            before.sample_rt_ms):
        if max(int(start), fixed_start) < min(int(end), fixed_end):
            sample = WakingSample(
                start_us=int(start), end_us=int(end), rt_ms=float(rt))
            if sample.preference_weight > 0.0:
                positive_q_samples.append(sample.preference_weight)
    assert positive_q_samples

    peak = session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'fixed-shift',
        'start_utc': '2026-06-01T18:00:00Z',
        'end_utc': '2026-06-01T20:00:00Z',
        'target_pct': 190, 'slope': 'medium',
    })
    assert peak['ok'] is True
    after_peak = session.kernel.evaluate([dict(block) for block in raw_blocks])
    assert after_peak.gate_passed == before.gate_passed
    assert after_peak.gate_criteria == before.gate_criteria
    assert after_peak.block_failure_codes == before.block_failure_codes
    assert after_peak.w_eff == pytest.approx(before.w_eff, abs=1e-12)
    assert after_peak.supra_exceedance_hours == pytest.approx(
        before.supra_exceedance_hours, abs=1e-12)
    assert after_peak.supra_auc_ms_hours == pytest.approx(
        before.supra_auc_ms_hours, abs=1e-12)
    assert list(after_peak.reserve_score) == pytest.approx(
        list(before.reserve_score), abs=1e-12)
    assert list(after_peak.sample_rt_ms) == pytest.approx(
        list(before.sample_rt_ms), abs=1e-12)
    assert (
        float(after_peak.w_eff),
        float(after_peak.supra_exceedance_hours),
        float(after_peak.reserve_score[-1]),
    ) == pytest.approx(raw_before, abs=1e-12)
    intent_peak = intent_objective_for_evaluation(
        after_peak, session.landscape, session.geometry)
    assert intent_peak[1:] == pytest.approx(intent_before[1:], abs=1e-12)
    assert intent_peak[0] > intent_before[0]

    valley = session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'fixed-shift',
        'start_utc': '2026-06-01T18:00:00Z',
        'end_utc': '2026-06-01T20:00:00Z',
        'target_pct': 30, 'slope': 'medium',
    })
    assert valley['ok'] is True
    assert valley['replaced'] is True
    after_valley = session.kernel.evaluate([dict(block) for block in raw_blocks])
    assert after_valley.gate_passed == before.gate_passed
    assert after_valley.gate_criteria == before.gate_criteria
    assert after_valley.block_failure_codes == before.block_failure_codes
    assert after_valley.w_eff == pytest.approx(before.w_eff, abs=1e-12)
    assert after_valley.supra_exceedance_hours == pytest.approx(
        before.supra_exceedance_hours, abs=1e-12)
    assert list(after_valley.reserve_score) == pytest.approx(
        list(before.reserve_score), abs=1e-12)
    intent_valley = intent_objective_for_evaluation(
        after_valley, session.landscape, session.geometry)
    assert intent_valley[1:] == pytest.approx(intent_before[1:], abs=1e-12)
    assert intent_valley[0] < intent_before[0]


def test_modify_sleep_sets_draft_and_pins_without_touching_landscape(fixture):
    session = _session(fixture)
    before = session.landscape
    result = session.modify_sleep({
        'blocks': [
            {'start_utc': '2026-06-01T23:00:00Z',
             'end_utc': '2026-06-02T07:00:00Z', 'role': 'main'},
            {'start_utc': '2026-06-02T12:00:00Z',
             'end_utc': '2026-06-02T12:30:00Z', 'role': 'nap'},
        ],
        'pinned': [0],
        'source': 'model_draft',
    })
    assert result['ok'] is True
    assert result['optimization_seed_only'] is True
    assert result['landscape_modified'] is False
    assert result['landscape_unchanged'] is True
    assert result['pinned_block_indices'] == [0]
    assert result['authority']['allow_shift'] is True
    assert session.landscape == before
    assert session.sleep_draft is not None
    assert session.sleep_draft.pinned_block_indices == (0,)

    # Updating the draft again also leaves landscape untouched.
    updated = session.modify_sleep({
        'blocks': [{
            'start_local': '2026-06-01T23:00:00',
            'end_local': '2026-06-02T07:00:00',
            'timezone': 'UTC', 'role': 'main'}],
        'pinned_block_indices': [],
    })
    assert updated['ok'] is True
    assert session.landscape == before
    assert len(session.sleep_draft.blocks) == 1

    invalid = session.modify_sleep({
        'blocks': [{'start_utc': '2026-06-01T07:00:00Z',
                    'end_utc': '2026-06-01T06:00:00Z'}]})
    assert invalid['ok'] is False
    assert invalid['landscape_unchanged'] is True
    assert session.landscape == before


def _verify_dual_metrics(session, payload):
    fresh = session.kernel.evaluate([dict(block) for block in payload['blocks']])
    assert fresh.gate_passed is True
    raw = payload['objective']
    intent = payload['intent']
    assert raw['w_eff'] == pytest.approx(fresh.w_eff, abs=1e-12)
    assert raw['exceedance_hours'] == pytest.approx(
        fresh.supra_exceedance_hours, abs=1e-12)
    assert raw['reserve_score_end'] == pytest.approx(
        fresh.reserve_score[-1], abs=1e-12)
    expected_intent = intent_objective_for_evaluation(
        fresh, session.landscape, session.geometry)
    assert intent['intent_weighted_waking_hours'] == pytest.approx(
        expected_intent[0], abs=1e-9)
    assert intent['exceedance_hours'] == pytest.approx(
        expected_intent[1] * -1.0, abs=1e-12)
    assert intent['reserve_score_end'] == pytest.approx(
        expected_intent[2], abs=1e-12)
    assert payload['objective'] == payload['raw_metrics']
    assert payload['intent'] == payload['intent_metrics']
    assert payload['raw_objective'][0] == pytest.approx(raw['w_eff'])
    assert payload['intent_objective'][0] == pytest.approx(
        intent['intent_weighted_waking_hours'])


def test_search_cold_start_warm_start_modes_and_pinned_draft(fixture):
    session = _session(fixture)
    # No sleep arrangement yet => enhanced cold start automatically.
    cold = session.search({'max_evaluations': 20})
    assert cold['ok'] is True
    assert cold['mode'] == 'cold'
    assert cold['warm_started'] is False
    assert cold['cold_start'] is True
    assert cold['landscape_guided'] is True
    assert cold['main'] is not None
    assert cold['main']['plan']
    assert cold['evaluations'] <= 20
    assert set(cold['lifestyle_picks']) == {
        'more_daytime', 'less_fatigue', 'reserve_first'}
    _verify_dual_metrics(session, cold['main'])
    # Alternatives are deduplicated and never repeat the main plan.
    alternative_plans = [
        tuple(tuple(span) for span in item['plan'])
        for item in cold['alternatives']]
    main_plan = tuple(tuple(span) for span in cold['main']['plan'])
    assert len(alternative_plans) == len(set(alternative_plans))
    assert main_plan not in alternative_plans
    for item in cold['alternatives']:
        _verify_dual_metrics(session, item)

    # A current sleep arrangement now exists => default search warm-starts.
    warm = session.search({
        'max_evaluations': 20, 'refine_evaluations': 4})
    assert warm['ok'] is True
    assert warm['mode'] == 'warm'
    assert warm['warm_started'] is True
    assert warm['cold_start'] is False
    assert warm['polish'] is not None
    assert warm['polish']['evaluations'] <= 4
    assert warm['main'] is not None
    _verify_dual_metrics(session, warm['main'])

    # Explicit cold_start=True overrides the existing arrangement.
    forced_cold = session.search({
        'max_evaluations': 16, 'cold_start': True})
    assert forced_cold['mode'] == 'cold'
    assert forced_cold['cold_start'] is True
    assert forced_cold['cold_start_requested'] is True
    assert forced_cold['warm_started'] is False

    # Pinned draft block remains literally fixed through warm search/polish.
    draft_blocks = deepcopy(warm['main']['blocks'])
    draft_plan = tuple(sorted(
        (
            int(round((dt(block['start_utc']) - session.kernel.t0)
                      .total_seconds() * 1_000_000)),
            int(round((dt(block['end_utc']) - session.kernel.t0)
                      .total_seconds() * 1_000_000)),
        )
        for block in draft_blocks))
    draft = session.modify_sleep({
        'blocks': draft_blocks, 'pinned': [0]})
    assert draft['ok'] is True
    pinned_search = session.search({
        'max_evaluations': 20, 'refine_evaluations': 4})
    assert pinned_search['mode'] == 'warm'
    assert pinned_search['main'] is not None
    pinned_plan = tuple(tuple(span) for span in pinned_search['main']['plan'])
    assert pinned_plan[0] == draft_plan[0]


def test_search_consumes_landscape_and_keeps_dual_columns_consistent(fixture):
    session = _session(fixture)
    session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'evening-walk',
        'start_local': '2026-06-01T19:00:00',
        'end_local': '2026-06-01T22:00:00',
        'timezone': 'UTC', 'target_pct': 200, 'slope': 'sharp'})
    landscape_before = session.landscape
    draft = session.modify_sleep({
        'blocks': [{
            'start_utc': '2026-06-01T23:00:00Z',
            'end_utc': '2026-06-02T07:00:00Z', 'role': 'main'}],
        'allow_shift': True, 'allow_resize': True})
    assert draft['ok'] is True
    result = session.search({
        'max_evaluations': 24, 'refine_evaluations': 5})
    assert result['ok'] is True
    assert result['mode'] == 'warm'
    assert result['landscape_guided'] is True
    assert session.landscape == landscape_before
    assert result['main'] is not None
    _verify_dual_metrics(session, result['main'])
    assert result['lifestyle_picks']['more_daytime'] is not None
    assert result['lifestyle_picks']['less_fatigue'] is not None
    assert result['lifestyle_picks']['reserve_first'] is not None
    for item in result['lifestyle_picks'].values():
        _verify_dual_metrics(session, item)
    # Dual columns are distinct concepts (smooth baseline/pulls affect intent).
    main_raw = result['main']['raw_objective'][0]
    main_intent = result['main']['intent_objective'][0]
    assert main_raw != main_intent

    # Error paths are structured, deterministic diagnostics.
    with pytest.raises(ValueError):
        session.execute('not_a_tool', {})
    assert session.modify_landscape({'action': 'bogus'})['ok'] is False
    assert session.modify_sleep({})['ok'] is False

    # No LLM / instinctive simulator dependency in the tool layer.
    import app.planner.tools as tools_module
    assert 'simulate_instinctive_schedule' not in inspect.getsource(
        tools_module.PlannerToolSession)
