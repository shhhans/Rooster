"""Single minimal real-physics comparison for the ``rooster-panel-v1`` exporter.

``tests/test_panel_export.py`` covers schema/contract/sanitization/determinism
on the module-scoped ``fast_ablation_module`` seam. This module keeps exactly
one minimal single-sample real Layer 1/2 numeric consistency check so the
exporter's grid curves and KPIs stay pinned to the real evaluator.
"""
import pytest

from app.evaluation import evaluate_sleep_plan
from app.sleep_model.literature import D_MEAN_HABITUAL_BPRIME

from rooster_eval.ablation.fixtures import load_scenario
from rooster_eval.ablation.panel_export import (ROUND_DIM, ROUND_HOURS, ROUND_MS,
                                                ROUND_SCORE, export_panel_data)
from rooster_eval.ablation.provider import mock_blocks

SCENARIO_A = 'eva-a-lhr-outbound-20261112T1300Z'


def _round_like(value, digits):
    return None if value is None else round(value, digits)


def test_real_physics_single_sample_grid_and_kpis_match_evaluator():
    """One sample: exported KPIs and grid curves agree with the real evaluator."""
    scenario = load_scenario(f'rooster_eval/scenarios/{SCENARIO_A}.json')
    snapshot = scenario.planner_snapshot()
    blocks = mock_blocks(scenario, 'vanilla_llm', 0, 0)
    report = evaluate_sleep_plan(
        snapshot, blocks, reference_time_utc=scenario.reference_time_utc,
        horizon_hours=scenario.horizon_hours)
    assert report.validity_gate.passed
    trace_line = {
        'scenario_id': scenario.scenario_id,
        'arm': 'vanilla_llm',
        'sample_index': 0,
        'final': {'native_blocks': blocks, 'evaluated_blocks': blocks,
                  'native_valid': True, 'used_fallback': False,
                  'failure_kind': None, 'failure_reasons': []},
        'evaluation_120h': report.to_dict(),
    }
    payload = export_panel_data(trace_lines=[trace_line], include_tail=False)
    run = payload['scenarios'][0]['runs']['vanilla_llm'][0]
    grid = payload['grids'][run['effective']['grid_id']]
    kpis = run['effective']['kpis']

    quality = report.waking_quality
    curve = report.recovery_curve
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
        'cpd_mean_h': _round_like(report.circadian_alignment.mean_cpd_hours, ROUND_DIM),
    }
    for key, value in expected.items():
        assert kpis[key] == value, key
    assert kpis['total_sleep_h'] == _round_like(
        sum(block.planned_hours for block in report.per_block_diagnostics), ROUND_HOURS)
    assert kpis['block_count'] == len(report.per_block_diagnostics)
    assert kpis['gate_passed'] == report.validity_gate.passed

    # The exported 120 h grid curve reproduces the stored real recovery curve.
    for index, stored in enumerate(curve.d_bar):
        assert grid['d_bar'][index] == _round_like(stored, ROUND_DIM), index
    # The 24 h causal curve agrees with the pointwise ``d`` lattice (no drift).
    for index in range(240, 673, 97):
        window = grid['d'][index - 96: index + 1]        # 24 h of 15-min points
        pointwise = sum(window) / len(window) - D_MEAN_HABITUAL_BPRIME
        assert grid['d_bar'][index] == pytest.approx(pointwise, abs=0.02)
