"""Seam tests for the read-only ``rooster-panel-v1`` exporter (Issue #31, ADR-0004).

Covers: export determinism + schema completeness, exact 15-minute grid
alignment across all Layer 1/2 curves with zero NaN/drift and zero-jump
continuity at the Reference Time and the tail junction, exact agreement of
``kpis`` / ``compare_sleep_plans`` deltas with the Layer 2 facade,
``awake_off_duty | duty | sleep`` label accuracy, multi-sample /
Raw-vs-Effective / Realized / Tail coverage, registry-agnostic arms, volume
deduplication, the fail-closed sanitization regression (forged prompt /
raw_response / key / ``.db`` path injections never reach the JSON) and the
``export-panel-data`` CLI.
"""
import json
import math
from copy import deepcopy
from pathlib import Path

import pytest

from app.evaluation import compare_sleep_plans, evaluate_sleep_plan
from app.evaluation.constants import D_4H
from app.sleep_model.literature import D_MEAN_HABITUAL_BPRIME

from rooster_eval.ablation.cli import main as cli_main
from rooster_eval.ablation.fixtures import load_scenario
from rooster_eval.ablation.panel_export import (PANEL_SCHEMA_VERSION, ROUND_DIM, ROUND_HOURS,
                                                ROUND_MS, ROUND_SCORE, _GridBuilder,
                                                export_panel_data, write_panel_data,
                                                _report_from_dict, PanelExportError)
from rooster_eval.ablation.runner import RunConfig, run_ablation

SCENARIO_A = 'eva-a-lhr-outbound-20261112T1300Z'
ARMS = ('instinctive', 'vanilla_llm')

ALLOWED_STATES = {'awake_off_duty', 'duty', 'sleep'}
LEAK_MARKERS = ('prompt', 'raw_response', 'raw_output', 'sk-secret-key',
                'kernel.db', 'c:/secret', 'minimax_api_key')

GRID_ARRAYS = ('state', 'p_ms', 's_ms', 't_ms', 'd', 'delta_phi_h', 'sol_min',
               'spontaneous_duration_h', 'd_bar', 'reserve_score',
               'local_offset_minutes')


@pytest.fixture(scope='module')
def mock_bundle():
    """One deterministic mock ablation over scenario A (3 samples, 2 arms)."""
    return run_ablation(RunConfig(mode='mock', samples=3, scenario_ids=(SCENARIO_A,),
                                  arms=ARMS))


@pytest.fixture(scope='module')
def short_lines(mock_bundle):
    """A two-unit slice (instinctive s0 + a vanilla sample) for cheap tests."""
    lines = mock_bundle['trace_lines']
    instinctive = next(line for line in lines if line['arm'] == 'instinctive')
    vanilla = next(line for line in lines if line['arm'] == 'vanilla_llm'
                   and line['final']['native_valid'])
    return [instinctive, vanilla]


@pytest.fixture(scope='module')
def payload(mock_bundle):
    return export_panel_data(trace_lines=mock_bundle['trace_lines'])


def _canonical_text(payload) -> str:
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def _find_run(payload, arm, sample_index=0):
    scenario = payload['scenarios'][0]
    return next(run for run in scenario['runs'][arm] if run['sample_index'] == sample_index)


def _grid_of(payload, view):
    return payload['grids'][view['grid_id']]


def _round_like(value, digits):
    return None if value is None else round(value, digits)


# ---------------------------------------------------------------------------
# Schema completeness + determinism
# ---------------------------------------------------------------------------

def test_export_is_deterministic(short_lines):
    first = _canonical_text(export_panel_data(trace_lines=short_lines))
    second = _canonical_text(export_panel_data(trace_lines=short_lines))
    assert first == second


def test_top_level_schema(payload):
    assert payload['schema_version'] == PANEL_SCHEMA_VERSION
    for key in ('source', 'grid', 'arms', 'grids', 'scenarios'):
        assert key in payload
    source = payload['source']
    assert source['kind'] == 'ablation-traces'
    assert source['arms'] == ['instinctive', 'vanilla_llm']
    assert source['unit_count'] == 6
    assert source['samples_per_arm'] == 3
    assert payload['arms']['instinctive']['label'] == 'Instinctive Sleeper'
    assert payload['arms']['instinctive']['role'] == 'baseline'


def test_scenario_context_fields(payload):
    scenario = payload['scenarios'][0]
    assert scenario['scenario_id'] == SCENARIO_A
    assert scenario['name'] == 'Eva A'
    assert scenario['reference_time_utc'] == '2026-11-12T13:00:00Z'
    assert scenario['horizon_hours'] == 120.0
    assert scenario['home_timezone'] == 'Asia/Shanghai'
    assert scenario['habits']['bed_local_hour'] == 23
    outbound = next(duty for duty in scenario['duties']
                    if duty['kind'] == 'flight' and duty['destination'] == 'LHR')
    assert outbound['label'] == 'HKG → LHR'
    assert outbound['window'] == 'planning'
    assert any(duty['kind'] == 'commute' and duty['label'] == 'commute'
               for duty in scenario['duties'])
    assert scenario['tail_window']['hours'] == 24.0
    # actual sleep history clipped to [t0 - 48 h, t0]
    for span in scenario['actual_sleep_history']:
        assert span['start_offset_hours'] >= -48.0
        assert span['end_offset_hours'] <= 0.0
    # local daytime windows cover the full grid span
    assert scenario['local_daytime_windows']
    assert scenario['local_daytime_windows'][0]['start_offset_hours'] <= -47.0
    # bilingual insight placeholders are populated
    assert scenario['insight']['en'] and scenario['insight']['zh']


# ---------------------------------------------------------------------------
# Unified 15-min grid: alignment, continuity, no NaN/drift
# ---------------------------------------------------------------------------

def test_grid_geometry_exact(payload):
    grid_meta = payload['grid']
    assert grid_meta['step_minutes'] == 15
    assert grid_meta['start_offset_hours'] == -48.0
    assert grid_meta['horizon_end_offset_hours'] == 120.0
    assert grid_meta['tail_end_offset_hours'] == 144.0
    assert grid_meta['reference_index'] == 192
    assert grid_meta['horizon_end_index'] == 672
    assert grid_meta['point_count_core'] == 673
    assert grid_meta['point_count_full'] == 769
    offsets = grid_meta['offset_hours']
    assert len(offsets) == 769
    assert offsets[0] == -48.0 and offsets[-1] == 144.0
    assert offsets == [round(-48.0 + 0.25 * index, 4) for index in range(769)]
    assert offsets[grid_meta['reference_index']] == 0.0
    assert offsets[grid_meta['horizon_end_index']] == 120.0


def test_grid_arrays_equal_length_and_finite(payload):
    grid_meta = payload['grid']
    for grid in payload['grids']:
        expected = grid_meta['point_count_full'] if grid['covers_tail'] \
            else grid_meta['point_count_core']
        assert grid['point_count'] == expected
        for name in GRID_ARRAYS:
            assert len(grid[name]) == expected, name
        for name in GRID_ARRAYS[1:]:
            for value in grid[name]:
                assert value is None or math.isfinite(value), (name, value)
        # the causal curve and its display mapping are never null
        for d_bar, score in zip(grid['d_bar'], grid['reserve_score']):
            assert d_bar is not None and score is not None
            assert score == pytest.approx(100.0 * math.exp(-max(0.0, d_bar) / D_4H),
                                          abs=0.05)


def test_slow_debt_pointwise_consistency(payload):
    """The 24 h causal curve agrees with the pointwise ``d`` lattice (no drift)."""
    run = _find_run(payload, 'instinctive')
    grid = _grid_of(payload, run['effective'])
    for index in range(240, 673, 97):
        window = grid['d'][index - 96: index + 1]        # 24 h of 15-min points
        pointwise = sum(window) / len(window) - D_MEAN_HABITUAL_BPRIME
        assert grid['d_bar'][index] == pytest.approx(pointwise, abs=0.02)


def test_zero_jump_continuity_at_reference_time_and_tail(payload, mock_bundle):
    """History and plan meet at the Reference Time with zero jump; the 144 h
    tail joins +120 h with zero jump and the exported curve reproduces the
    evaluator's stored recovery curves exactly."""
    run = _find_run(payload, 'instinctive')
    grid = _grid_of(payload, run['effective'])
    reference = payload['grid']['reference_index']
    horizon_end = payload['grid']['horizon_end_index']
    # d_bar is causal: adjacent 15-min steps differ by at most the 24 h window
    # shift over one step; a fork jump would show as a discontinuity above it.
    for index in (reference, horizon_end):
        assert abs(grid['d_bar'][index] - grid['d_bar'][index - 1]) < 0.02
    line = next(line for line in mock_bundle['trace_lines']
                if line['arm'] == 'instinctive' and line['sample_index'] == 0)
    stored_120 = line['evaluation_120h']['recovery_curve']['d_bar']
    stored_144 = line['evaluation_144h']['recovery_curve']['d_bar']
    for index in range(673):
        assert grid['d_bar'][index] == pytest.approx(_round_like(stored_120[index], ROUND_DIM),
                                                     abs=10 ** -(ROUND_DIM + 1))
    # the 144 h combined replay shares the causal mask up to the horizon end:
    # the junction value must agree exactly (zero jump into the tail)
    assert stored_144[horizon_end] == pytest.approx(stored_120[horizon_end], abs=1e-9)
    assert grid['d_bar'][horizon_end] == pytest.approx(_round_like(stored_144[horizon_end],
                                                                   ROUND_DIM),
                                                       abs=10 ** -(ROUND_DIM + 1))


# ---------------------------------------------------------------------------
# State labels (ADR-0001 duty / off-duty separation)
# ---------------------------------------------------------------------------

def test_state_labels_accurate(payload):
    scenario = payload['scenarios'][0]
    run = _find_run(payload, 'instinctive')
    grid = _grid_of(payload, run['effective'])
    reference = payload['grid']['reference_index']

    def state_at(offset_hours):
        return grid['state'][reference + int(round(offset_hours / 0.25))]

    for grid_entry in payload['grids']:
        for label in grid_entry['state']:
            assert label in ALLOWED_STATES
    # inside the first flight (HKG -> LHR): duty
    flight = next(duty for duty in scenario['duties']
                  if duty['kind'] == 'flight' and duty['destination'] == 'LHR')
    assert state_at((flight['start_offset_hours'] + flight['end_offset_hours']) / 2.0) == 'duty'
    assert state_at(flight['start_offset_hours'] + 0.25) == 'duty'
    # commute is work-adjacent duty-equivalent, excluded from off-duty awake M
    commute = next(duty for duty in scenario['duties'] if duty['kind'] == 'commute')
    assert state_at((commute['start_offset_hours'] + commute['end_offset_hours']) / 2.0) == 'duty'
    # planned sleep blocks: sleep
    block = run['effective']['blocks'][0]
    assert state_at((block['start_offset_hours'] + block['end_offset_hours']) / 2.0) == 'sleep'
    # observed history sleep (inside [t0-48h, t0]): sleep
    history = scenario['actual_sleep_history'][-1]
    history_index = reference + int(round(
        (history['start_offset_hours'] + history['end_offset_hours']) / 0.5))
    assert grid['state'][history_index] == 'sleep'
    # awake and off duty elsewhere in the planning window
    assert 'awake_off_duty' in grid['state']
    # every in-duty grid point of the planning window is labelled duty
    for duty in scenario['duties']:
        first = reference + int(round(duty['start_offset_hours'] / 0.25)) + 1
        last = reference + int(round(duty['end_offset_hours'] / 0.25))
        for offset in range(first, last):
            assert grid['state'][offset] == 'duty'


# ---------------------------------------------------------------------------
# KPIs and comparisons agree with the Layer 2 facade exactly
# ---------------------------------------------------------------------------

def test_kpis_match_evaluate_sleep_plan_exactly(payload, mock_bundle):
    scenario_fixture = load_scenario(f'rooster_eval/scenarios/{SCENARIO_A}.json')
    line = next(line for line in mock_bundle['trace_lines']
                if line['arm'] == 'instinctive' and line['sample_index'] == 0)
    blocks = line['final']['evaluated_blocks']
    fresh = evaluate_sleep_plan(scenario_fixture.planner_snapshot(), deepcopy(blocks),
                                reference_time_utc=scenario_fixture.reference_time_utc,
                                horizon_hours=120.0, realized_sensitivity=True)
    kpis = _find_run(payload, 'instinctive')['effective']['kpis']
    quality = fresh.waking_quality
    curve = fresh.recovery_curve
    expected = {
        'w_eff': _round_like(quality.w_eff, ROUND_HOURS),
        'd_bar_end': _round_like(curve.d_bar_end, ROUND_DIM),
        'd_instant_end': _round_like(curve.d_instant_end, ROUND_DIM),
        'reserve_score_end': _round_like(curve.reserve_score[-1], ROUND_SCORE),
        'exceedance_340ms_h': _round_like(quality.supra_exceedance_hours, ROUND_HOURS),
        'supra_auc_ms_hours': _round_like(quality.supra_auc_ms_hours, ROUND_MS),
        'pvt_mean_ms': _round_like(quality.pvt_mean_rt_ms, ROUND_MS),
        'pvt_p95_ms': _round_like(quality.pvt_p95_rt_ms, ROUND_MS),
        'pvt_max_ms': _round_like(quality.pvt_max_rt_ms, ROUND_MS),
        'off_duty_awake_h': _round_like(quality.non_duty_awake_hours, ROUND_HOURS),
        'cpd_mean_h': _round_like(fresh.circadian_alignment.mean_cpd_hours, ROUND_DIM),
    }
    for key, value in expected.items():
        assert kpis[key] == value, key
    assert kpis['total_sleep_h'] == _round_like(
        sum(block.planned_hours for block in fresh.per_block_diagnostics), ROUND_HOURS)
    assert kpis['block_count'] == len(fresh.per_block_diagnostics)
    assert kpis['gate_passed'] == fresh.validity_gate.passed


def test_comparison_matches_compare_sleep_plans_exactly(payload, mock_bundle):
    scenario_fixture = load_scenario(f'rooster_eval/scenarios/{SCENARIO_A}.json')
    instinctive_line = next(line for line in mock_bundle['trace_lines']
                            if line['arm'] == 'instinctive' and line['sample_index'] == 0)
    passing_vanilla = next(line for line in mock_bundle['trace_lines']
                           if line['arm'] == 'vanilla_llm' and line['final']['native_valid'])
    baseline = _report_from_dict(instinctive_line['evaluation_120h'])
    candidate = _report_from_dict(passing_vanilla['evaluation_120h'])
    assert baseline.timeline_identity == candidate.timeline_identity
    comparison = compare_sleep_plans(baseline, candidate)

    run = _find_run(payload, 'vanilla_llm', passing_vanilla['sample_index'])
    exported = run['effective']['comparison']
    assert exported['delta_w_eff'] == _round_like(comparison.delta_w_eff, ROUND_HOURS)
    assert exported['delta_d_bar_end'] == _round_like(comparison.delta_d_bar_end, ROUND_DIM)
    assert exported['delta_d_instant_end'] == _round_like(
        comparison.delta_d_instant_end, ROUND_DIM)
    for key, value in comparison.waking_quality_deltas.items():
        digits = ROUND_HOURS if key.endswith('hours') else ROUND_DIM
        assert exported['waking_quality_deltas'][key] == _round_like(value, digits), key
    assert exported['common_awake_delta_rt_ms'] == _round_like(
        comparison.common_awake_delta_rt_ms, ROUND_MS)
    # the baseline arm itself carries no comparison
    assert _find_run(payload, 'instinctive')['effective']['comparison'] is None


def test_per_block_diagnostics_match_gate(payload, mock_bundle):
    line = next(line for line in mock_bundle['trace_lines']
                if line['arm'] == 'instinctive' and line['sample_index'] == 0)
    stored = line['evaluation_120h']['per_block_diagnostics']
    exported = _find_run(payload, 'instinctive')['effective']['sleep_blocks']
    assert len(exported) == len(stored)
    for stored_block, exported_block in zip(stored, exported):
        assert exported_block['block_id'] == stored_block['block_id']
        assert exported_block['sol_minutes'] == _round_like(stored_block['sol_minutes'],
                                                            ROUND_MS)
        assert exported_block['sleep_efficiency'] == _round_like(
            stored_block['sleep_efficiency'], ROUND_DIM)
        assert exported_block['passed'] == stored_block['passed']
        assert exported_block['track'] == stored_block['track']


# ---------------------------------------------------------------------------
# Multi-sample, Raw vs Effective vs Realized, tail, registry-agnostic arms
# ---------------------------------------------------------------------------

def test_multi_sample_runs_with_gate_badges(payload):
    scenario = payload['scenarios'][0]
    for _arm, runs in scenario['runs'].items():
        assert [run['sample_index'] for run in runs] == [0, 1, 2]
        for run in runs:
            assert isinstance(run['native_valid'], bool)
            if run['native_valid']:
                assert run['failure_kind'] is None
            else:
                assert run['failure_kind'] == 'gate_failure'
                assert run['failure_reasons']


def test_failing_sample_uses_baseline_fallback_and_keeps_raw(payload):
    scenario = payload['scenarios'][0]
    failing = [run for run in scenario['runs']['vanilla_llm'] if not run['native_valid']]
    assert failing, 'mock bundle must contain at least one gate-failing sample'
    for run in failing:
        assert run['used_fallback'] is True
        assert run['effective_source'] == 'baseline_fallback'
        # the effective view is the baseline plan (deduplicated grid + same KPIs)
        baseline = _find_run(payload, 'instinctive', run['sample_index'])
        assert run['effective']['grid_id'] == baseline['effective']['grid_id']
        assert run['effective']['kpis'] == baseline['effective']['kpis']
        assert run['effective']['blocks'] == baseline['effective']['blocks']
        # the raw view preserves the violations on its own grid
        assert run['raw'] is not None
        assert run['raw']['grid_id'] != run['effective']['grid_id']
        assert run['raw']['validity_gate']['passed'] is False
        assert run['raw']['validity_gate']['failure_reasons']
        assert run['raw']['kpis']['gate_passed'] is False
    for run in scenario['runs']['vanilla_llm']:
        if run['native_valid']:
            assert run['effective_source'] == 'raw'
            assert run['raw']['grid_id'] == run['effective']['grid_id']


def test_realized_sensitivity_view(payload):
    scenario = payload['scenarios'][0]
    for _arm, runs in scenario['runs'].items():
        for run in runs:
            realized = run['effective']['realized']
            assert realized is not None
            assert realized['blocks']
            assert realized['grid_id'] != run['effective']['grid_id']
            for block in realized['blocks']:
                assert block['realized_start_utc'] and block['realized_end_utc']
                assert block['realized_sleep_h'] >= 0.0
            realized_grid = payload['grids'][realized['grid_id']]
            assert realized_grid['point_count'] == payload['grid']['point_count_core']
            assert realized_grid['covers_tail'] is False


def test_kpi_144h_tail_view(payload):
    run = _find_run(payload, 'instinctive')
    kpi_144 = run['effective']['kpi_144h']
    assert kpi_144 is not None
    grid = _grid_of(payload, run['effective'])
    # the 144 h endpoints are the last tail points of the same grid
    assert kpi_144['d_bar_end'] == grid['d_bar'][-1]
    assert kpi_144['reserve_score_end'] == grid['reserve_score'][-1]


def test_dual_gate_windows_match_thresholds(payload):
    run = _find_run(payload, 'instinctive')
    grid = _grid_of(payload, run['effective'])
    windows = grid['dual_gate_windows']
    assert windows
    for window in windows:
        # window offsets are relative to the Reference Time; the absolute grid
        # index of an offset is (offset + 48 h) / step
        first = int(round((window['start_offset_hours'] + 48.0) / 0.25))
        last = int(round((window['end_offset_hours'] + 48.0) / 0.25)) - 1
        assert first < last
        for index in range(first, last + 1):
            sol = grid['sol_min'][index]
            natural = grid['spontaneous_duration_h'][index]
            assert sol is not None and sol <= 30.0
            assert natural is not None and natural > 6.0


def test_volume_dedup_grids_shared(payload):
    """Content-identical trajectories share one grid entry (volume control)."""
    scenario = payload['scenarios'][0]
    baseline = _find_run(payload, 'instinctive')
    grid_ids = [run['effective']['grid_id'] for run in scenario['runs']['instinctive']]
    assert len(set(grid_ids)) == 1                    # replicated baseline: one grid
    failing = next(run for run in scenario['runs']['vanilla_llm']
                   if not run['native_valid'])
    assert failing['effective']['grid_id'] == baseline['effective']['grid_id']
    assert failing['effective']['realized']['grid_id'] \
        == baseline['effective']['realized']['grid_id']
    # dedup keeps the total far below the (unit x view) grid count
    assert len(payload['grids']) < 12


def test_registry_agnostic_arm_export(short_lines):
    lines = deepcopy(short_lines)
    for line in lines:
        if line['arm'] == 'vanilla_llm':
            line['arm'] = 'rooster_full'
    payload = export_panel_data(trace_lines=lines)
    assert payload['source']['arms'] == ['instinctive', 'rooster_full']
    scenario = payload['scenarios'][0]
    assert [run['sample_index'] for run in scenario['runs']['rooster_full']] == [0]
    assert payload['arms']['rooster_full']['label'] == 'Rooster Full'
    assert payload['arms']['rooster_full']['role'] == 'comparison'


def test_scenario_arm_and_sample_filters(mock_bundle):
    lines = mock_bundle['trace_lines']
    payload = export_panel_data(trace_lines=lines, arms=('vanilla_llm',), samples=(0,))
    assert payload['source']['arms'] == ['vanilla_llm']
    assert payload['source']['unit_count'] == 1
    scenario = payload['scenarios'][0]
    assert list(scenario['runs'].keys()) == ['vanilla_llm']
    assert len(scenario['runs']['vanilla_llm']) == 1
    # without a baseline in scope the comparison stays null
    assert scenario['runs']['vanilla_llm'][0]['effective']['comparison'] is None


def test_no_tail_export(short_lines):
    payload = export_panel_data(trace_lines=short_lines, include_tail=False)
    assert payload['grid']['point_count_full'] == 673
    assert payload['grid']['tail_end_offset_hours'] == 120.0
    assert payload['grid']['offset_hours'][-1] == 120.0
    for grid in payload['grids']:
        assert grid['covers_tail'] is False
        assert grid['point_count'] == 673
        assert len(grid['d_bar']) == 673


# ---------------------------------------------------------------------------
# Fail-closed sanitization
# ---------------------------------------------------------------------------

def test_sanitization_zero_leakage(short_lines, tmp_path):
    lines = deepcopy(short_lines)
    forged = deepcopy(lines[0])
    forged['prompt'] = 'you are a scheduler; MINIMAX_API_KEY=sk-secret-key'
    forged['rounds'] = [{'messages': [{'role': 'user', 'content': 'raw prompt text'}],
                         'raw_output': '{"sleep_blocks": []} -- raw model output'}]
    forged['final']['native_blocks'] = [dict(forged['final']['evaluated_blocks'][0],
                                             id='C:/secret/kernel.db')]
    forged['final']['evaluated_blocks'] = forged['final']['native_blocks']
    forged['evaluation_120h']['prompt'] = 'injected prompt'
    forged['evaluation_120h']['raw_response'] = 'injected raw response'
    forged['evaluation_120h']['waking_quality']['leak'] = 'sk-secret-key'
    forged['evaluation_120h']['per_block_diagnostics'][0]['block_id'] = 'D:/db/secret.db'
    forged['evaluation_120h']['recovery_curve']['grid_start_utc'] = 'c:/secret/kernel.db'
    payload = export_panel_data(trace_lines=[forged] + lines[1:])
    text = _canonical_text(payload)
    lowered = text.lower()
    for marker in LEAK_MARKERS:
        assert marker not in lowered, marker
    output = tmp_path / 'leak-scan.json'
    write_panel_data(payload, output)
    written = output.read_text(encoding='utf-8').lower()
    for marker in LEAK_MARKERS:
        assert marker not in written, marker


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_export_panel_data(mock_bundle, tmp_path):
    traces = tmp_path / 'traces.jsonl'
    with traces.open('w', encoding='utf-8', newline='\n') as handle:
        for line in mock_bundle['trace_lines']:
            handle.write(json.dumps(line, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False) + '\n')
    output = tmp_path / 'panel-data.json'
    code = cli_main(['export-panel-data', '--traces', str(traces),
                     '--fixture-dir', 'rooster_eval/scenarios',
                     '--output', str(output), '--samples', '2'])
    assert code == 0
    assert output.exists()
    payload = json.loads(output.read_text(encoding='utf-8'))
    assert payload['schema_version'] == PANEL_SCHEMA_VERSION
    assert payload['source']['unit_count'] == 4          # 2 arms x 2 samples
    lowered = output.read_text(encoding='utf-8').lower()
    for marker in LEAK_MARKERS:
        assert marker not in lowered, marker


def test_cli_rejects_incomplete_trace_lines(tmp_path):
    traces = tmp_path / 'broken.jsonl'
    traces.write_text('{"scenario_id": "x"}\n', encoding='utf-8')
    with pytest.raises(ValueError):
        cli_main(['export-panel-data', '--traces', str(traces),
                  '--output', str(tmp_path / 'out.json')])


# ---------------------------------------------------------------------------
# Fix 1 (PR #33 R1 review): robustness + precedence + sanitization width
# ---------------------------------------------------------------------------

def test_raw_plan_sleep_over_duty_keeps_duty_label(payload):
    """Spec NB3: Duty wins over the replay's asleep flag — a violating Raw
    Sleep Block overlapping a flight can never relabel a duty span as
    'sleep' (no effect on compliant plans, which never overlap Duty)."""
    scenario = payload['scenarios'][0]
    failing = next(run for run in scenario['runs']['vanilla_llm']
                   if not run['native_valid'])
    assert failing['raw'] is not None
    grid = _grid_of(payload, failing['raw'])
    overlapping = 0
    for index, offset in enumerate(payload['grid']['offset_hours'][:grid['point_count']]):
        in_duty = any(duty['start_offset_hours'] <= offset < duty['end_offset_hours']
                      for duty in scenario['duties'])
        if in_duty:
            assert grid['state'][index] == 'duty', (index, offset)
            if any(block['start_offset_hours'] <= offset < block['end_offset_hours']
                   for block in failing['raw']['blocks']):
                overlapping += 1
    assert overlapping > 0, 'fixture must exercise a Raw block overlapping Duty'


def test_build_grid_tail_without_curve_fails_closed(short_lines):
    """Standards NB4: include_tail with a missing 144 h curve raises a clear
    PanelExportError instead of an uncaught AttributeError."""
    from app.contracts.time import dt as to_dt
    scenario = load_scenario(f'rooster_eval/scenarios/{SCENARIO_A}.json')
    builder = _GridBuilder()
    builder.t0 = to_dt(scenario.reference_time_utc)
    with pytest.raises(PanelExportError, match='curve_tail'):
        builder.build_grid(scenario=scenario,
                           blocks=short_lines[0]['final']['evaluated_blocks'],
                           tail_blocks=[], curve_main=None, curve_tail=None,
                           duty_spans_all=[], include_tail=True)


def test_sanitization_wider_absolute_paths(short_lines):
    """Spec NB4: any Windows drive-letter path and POSIX home paths are
    redacted and scanned, not just c:/ and d:/."""
    lines = deepcopy(short_lines)
    forged = deepcopy(lines[0])
    forged['final']['evaluated_blocks'] = [
        dict(forged['final']['evaluated_blocks'][0], id='E:/secret/foo.db')]
    forged['evaluation_120h']['per_block_diagnostics'][0]['block_id'] = \
        '/home/hans/secret.db'
    payload = export_panel_data(trace_lines=[forged] + lines[1:])
    text = _canonical_text(payload).lower()
    for marker in ('e:/secret', '/home/hans', '.db', 'foo.db'):
        assert marker not in text, marker
    # and the export itself still succeeds on clean inputs
    clean = export_panel_data(trace_lines=short_lines)
    assert clean['schema_version'] == PANEL_SCHEMA_VERSION
