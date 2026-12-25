"""Fast seam tests for wiring ``app.planner`` into ``rooster_full`` (#60).

Uses the ``fast_ablation`` deterministic fake-physics seam (no real ODE solves,
fail-fast ODE guard active) plus a minimal synthetic Eva-schema fixture.
Proves the mechanism: ``rooster_full`` runs the deterministic ``app.planner``
``balanced`` policy with zero LLM calls, replicates across samples, produces
valid ``report.json`` / ``report.md``, and exports cleanly to
``rooster-panel-v1`` alongside the Instinctive baseline. Never asserts
empirical win rates.
"""
from copy import deepcopy
import json

import pytest

from app.planner import (PlannerCandidate, PlannerMetrics, PlannerResult, PlannerStats)

import rooster_eval.ablation.arms as arms_module
import rooster_eval.ablation.runner as runner_module
from rooster_eval.ablation import (PANEL_SCHEMA_VERSION, RunConfig, export_panel_data,
                                   run_ablation, write_panel_data)
from rooster_eval.ablation.arms import ArmRequest, RoosterFullArm, default_registry
from rooster_eval.ablation.extractor import fixture_fingerprint
from rooster_eval.ablation.fixtures import load_scenario
from rooster_eval.ablation.provider import MockLLMProvider

pytestmark = pytest.mark.usefixtures('fast_ablation')

SCENARIO_ID = 'synthetic-wiring-20260101T0000Z'


def _minimal_fixture():
    fixture = {
        'schema_version': 'rooster-eval-scenario-v1',
        'scenario_id': SCENARIO_ID,
        'reference_time_utc': '2026-01-01T00:00:00Z',
        'horizon_hours': 120.0,
        'tail_extension_hours': 24.0,
        'route_family': 'SYNTHETIC',
        'frozen_moment': 'S',
        'description': 'Minimal synthetic 120 h wiring fixture.',
        'profile': {
            'home_timezone': 'UTC',
            'preferred_sleep_start_hour': 23,
            'habit_wake_local': '07:00',
            'sleep_need_hours': 8,
        },
        'history': [
            {'id': 'sleep-1', 'kind': 'sleep_actual', 'role': 'main',
             'source': 'synthetic_observation', 'timezone': 'UTC',
             'start_utc': '2025-12-30T15:00:00Z', 'end_utc': '2025-12-30T23:00:00Z'},
            {'id': 'sleep-2', 'kind': 'sleep_actual', 'role': 'main',
             'source': 'synthetic_observation', 'timezone': 'UTC',
             'start_utc': '2025-12-31T15:00:00Z', 'end_utc': '2025-12-31T23:00:00Z'},
        ],
        'duties': [
            {'id': 'duty-1', 'kind': 'duty', 'timezone': 'UTC',
             'start_utc': '2026-01-01T02:00:00Z', 'end_utc': '2026-01-01T06:00:00Z'},
        ],
        'tail_window': {
            'start_utc': '2026-01-06T00:00:00Z',
            'end_utc': '2026-01-07T00:00:00Z',
            'duties': [
                {'id': 'tail-duty-1', 'kind': 'duty', 'timezone': 'UTC',
                 'start_utc': '2026-01-06T12:00:00Z',
                 'end_utc': '2026-01-06T16:00:00Z'},
            ],
        },
        'provenance': {'history_event_count': 2, 'history_gap_hours_before_t0': 1.0},
        'source': {'db_name': 'synthetic-wiring', 'db_sha256': '0' * 64},
        'user_id': 'Eva',
    }
    fixture['fixture_sha256'] = fixture_fingerprint(fixture)
    return fixture


def _write_fixture_dir(tmp_path):
    directory = tmp_path / 'scenarios'
    directory.mkdir()
    fixture = _minimal_fixture()
    path = directory / f'{SCENARIO_ID}.json'
    path.write_text(json.dumps(fixture, sort_keys=True, separators=(',', ':'),
                               ensure_ascii=False), encoding='utf-8')
    return directory, path


def _zero_stats():
    return PlannerStats(
        free_window_count=1, stage1_expanded_count=2, stage1_terminal_count=2,
        refinement_proposals=0, refinement_accepted=0, refined_candidate_count=0,
        deduplicated_candidates=2, evaluated_candidates=2, stage3_truncated_count=0,
        invalid_candidates=0, valid_candidates=2, frontier_size=2, beam_width=6,
        scan_step_minutes=30.0, refine_top_k=3, refine_rounds=2,
        max_evaluated_candidates=8)


class _NoLLMProvider:
    name = 'forbidden'

    def complete(self, messages, *, key):
        raise AssertionError('deterministic rooster_full must not call any LLM provider')


def test_default_registry_rooster_full_is_deterministic_planner(tmp_path):
    registry = default_registry()
    assert registry.names() == ['instinctive', 'rooster_full', 'vanilla_llm']
    arm = registry.create('rooster_full')
    assert isinstance(arm, RoosterFullArm)

    directory, _ = _write_fixture_dir(tmp_path)
    scenario = load_scenario(directory / f'{SCENARIO_ID}.json')
    first = arm.plan(ArmRequest(scenario=scenario, sample_index=0, provider=_NoLLMProvider()),
                     None)
    second = arm.plan(ArmRequest(scenario=scenario, sample_index=1, provider=_NoLLMProvider()),
                      None)
    assert first.arm == 'rooster_full' and first.failure_kind is None
    assert first.final_blocks and first.final_blocks == second.final_blocks
    assert first.rounds[0].kind == 'generator'
    tool_call = first.rounds[0].tool_calls[0]
    assert tool_call['name'] == 'plan_sleep_schedules'
    assert tool_call['result']['policy'] == 'balanced'
    assert tool_call['result']['balanced_found'] is True
    assert set(tool_call['result']) >= {
        'policy_selection', 'search_backend', 'more_daytime_found',
        'less_fatigue_found', 'reserve_first_found'}


def test_rooster_full_submits_the_balanced_pick(tmp_path, monkeypatch):
    directory, _ = _write_fixture_dir(tmp_path)
    scenario = load_scenario(directory / f'{SCENARIO_ID}.json')
    balanced_blocks = ({'id': 'balanced-0', 'start_utc': '2026-01-01T06:30:00Z',
                        'end_utc': '2026-01-01T14:30:00Z', 'role': 'main',
                        'timezone': 'UTC'},)
    other_blocks = ({'id': 'other-0', 'start_utc': '2026-01-01T18:00:00Z',
                     'end_utc': '2026-01-02T02:00:00Z', 'role': 'main',
                     'timezone': 'UTC'},)
    metrics = PlannerMetrics(off_duty_waking_quality=1.0, reserve_score=2.0,
                             cpd_mean_hours=3.0, habit_commitment_alignment=4.0)
    balanced = PlannerCandidate(blocks=balanced_blocks, report=None, metrics=metrics,
                                normalized_metrics=(1.0, 1.0, 1.0, 1.0),
                                utopia_distance=0.0, source='stage1')
    other = PlannerCandidate(blocks=other_blocks, report=None, metrics=metrics,
                             normalized_metrics=(0.0, 0.0, 0.0, 0.0),
                             utopia_distance=2.0, source='stage1')
    captured = {}

    def stub_planner(snapshot, *, reference_time_utc, horizon_hours=120.0, **_kwargs):
        captured.update(snapshot=snapshot, reference_time_utc=reference_time_utc,
                        horizon_hours=horizon_hours)
        return PlannerResult(
            reference_time_utc=reference_time_utc, horizon_hours=float(horizon_hours),
            candidates=(other, balanced), balanced=balanced, waking_first=other,
            recovery_first=other, habit_aligned=other, stats=_zero_stats(), metadata={})

    monkeypatch.setattr(arms_module, 'plan_sleep_schedules', stub_planner)
    result = RoosterFullArm().plan(ArmRequest(scenario=scenario, sample_index=0), None)
    assert result.final_blocks == list(balanced_blocks)
    assert result.final_round_index == 0 and result.failure_kind is None
    tool_result = result.rounds[0].tool_calls[0]['result']
    assert tool_result['candidate_count'] == 2
    assert tool_result['balanced_blocks'] == list(balanced_blocks)
    # planner receives the frozen planner view (never the tail roster)
    assert captured['snapshot'] == scenario.planner_snapshot()
    snapshot_event_ids = {event['id'] for event in captured['snapshot']['events']}
    assert 'tail-duty-1' not in snapshot_event_ids
    assert captured['reference_time_utc'] == scenario.reference_time_utc
    assert captured['horizon_hours'] == scenario.horizon_hours


def test_run_ablation_outputs_report_and_panel_export_with_zero_llm(tmp_path, monkeypatch):
    directory, _ = _write_fixture_dir(tmp_path)
    calls = []
    real_planner = arms_module.plan_sleep_schedules

    def spy_planner(snapshot, **kwargs):
        calls.append((deepcopy(snapshot), dict(kwargs)))
        return real_planner(snapshot, **kwargs)

    class ForbiddenMockProvider(MockLLMProvider):
        def complete(self, messages, *, key):
            raise AssertionError('zero LLM calls expected for instinctive + rooster_full')

    monkeypatch.setattr(arms_module, 'plan_sleep_schedules', spy_planner)
    monkeypatch.setattr(runner_module, 'MockLLMProvider', ForbiddenMockProvider)

    out = tmp_path / 'out'
    bundle = run_ablation(RunConfig(
        mode='mock', arms=('instinctive', 'rooster_full'), samples=2,
        fixture_dir=str(directory), scenario_ids=(SCENARIO_ID,),
        output_dir=str(out), concurrency=2))

    # deterministic solver solved once per scenario and replicated across samples
    assert len(calls) == 1
    snapshot, kwargs = calls[0]
    assert 'tail-duty-1' not in {event['id'] for event in snapshot['events']}
    assert kwargs['reference_time_utc'] == '2026-01-01T00:00:00Z'
    assert kwargs['horizon_hours'] == 120.0

    for name in ('traces.jsonl', 'report.json', 'report.md', 'progress.json'):
        assert (out / name).exists(), name
    lines = [json.loads(line) for line in
             (out / 'traces.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    assert len(lines) == 4                           # 2 arms x 2 samples
    rooster = [line for line in lines if line['arm'] == 'rooster_full']
    assert len(rooster) == 2
    for line in rooster:
        assert line['final']['native_valid'] is True
        assert line['final']['used_fallback'] is False
        assert line['final']['native_blocks']
        assert line['rounds'][0]['kind'] == 'generator'
        assert line['rounds'][0]['tool_calls'][0]['name'] == 'plan_sleep_schedules'
        assert line['rounds'][0]['tool_calls'][0]['result']['policy'] == 'balanced'
        assert line['usage_totals'] is None and line['latency_totals_ms'] is None
    assert rooster[0]['final']['native_blocks'] == rooster[1]['final']['native_blocks']

    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert report['schema_version'] == 'rooster-eval-ablation-report-v1'
    assert set(report['views']) == {
        'gate_raw_pass_rate', 'full_suite_instinctive_fallback', 'common_valid_subset',
        'realized_sleep_sensitivity', 'tail_extension_24h',
        'duty_adjacent_short_main_sleep_fragments'}
    gate = report['views']['gate_raw_pass_rate']
    assert gate['rooster_full']['passed'] == 2 and gate['rooster_full']['total'] == 2
    assert gate['instinctive']['passed'] == 2
    assert report['views']['full_suite_instinctive_fallback']['arms']['rooster_full'][
        'fallback_used'] == 0
    markdown = (out / 'report.md').read_text(encoding='utf-8')
    for header in ('View 1', 'View 2', 'View 3', 'View 4', 'View 5', 'View 6'):
        assert header in markdown, header

    payload = export_panel_data(trace_path=out / 'traces.jsonl', fixture_dir=str(directory))
    assert payload['schema_version'] == PANEL_SCHEMA_VERSION
    assert payload['source']['arms'] == ['instinctive', 'rooster_full']
    assert payload['source']['unit_count'] == 4
    assert payload['arms']['rooster_full'] == {'label': 'Rooster Full', 'role': 'comparison'}
    scenario = payload['scenarios'][0]
    assert scenario['scenario_id'] == SCENARIO_ID
    assert set(scenario['runs']) == {'instinctive', 'rooster_full'}
    assert len(scenario['runs']['rooster_full']) == 2
    for run in scenario['runs']['rooster_full']:
        assert run['native_valid'] is True and run['used_fallback'] is False
        assert run['effective']['kpis']['gate_passed'] is True
        assert run['effective']['comparison'] is not None
        assert run['effective']['comparison']['delta_w_eff'] is not None
        assert run['effective']['realized'] is not None
        assert run['effective']['grid_id'] < len(payload['grids'])
    written = write_panel_data(payload, tmp_path / 'panel-data.json')
    assert written.exists() and json.loads(written.read_text(encoding='utf-8')) == payload
