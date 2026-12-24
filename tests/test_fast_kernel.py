"""Alignment contracts for the pure-numeric 6D minute kernel.

Numeric & Integration tier: on the canonical 48 h ``steady_day`` fixture the
kernel is compared pointwise with the official
``evaluate_sleep_plan(..., enable_sleep_inertia=True)`` report and the official
Layer 1 ``api.compute(..., enable_sleep_inertia=True)`` trace. The 48 h
single-timezone fixture is the shortest valid window that exercises both
habitual nights, two Duty days and the sleep-inertia overlay; no 120 h Eva
scenario is repeated here (those stay in the offline benchmark and scientific
regression lane). No database is read or written.

Tolerances are physically justified continuous-comparison bounds, never
bit-exact cross-BLAS equality: the kernel's closed-form UMP branch and 1-min
RK4 circadian step agree with the official DOP853 dense solve to ~1e-10 in
x/x_c/n and ~1e-11 in the accumulated metrics on this fixture. The bounds
below (1e-7 on trace states, 1e-8 on the primary Layer 2 scalars, 1e-6 ms on
RT intermediates) leave several orders of magnitude headroom for solver and
platform drift while still catching any real equation regression.
"""
from copy import deepcopy
from datetime import timedelta

import numpy as np
import pytest

from app.contracts.time import dt
from app.evaluation import (
    PVT_IMPAIRMENT_RT_MS,
    evaluate_sleep_plan,
    simulate_instinctive_schedule,
)
from app.planner.fast_kernel import FastKernel
from app.sleep_model import api

from tests.helpers.scenario_fixtures import STEADY_DAY, load_scenario_fixture, planner_view

UTC_SOURCE = STEADY_DAY
TRACE_ATOL = 1e-7
SAMPLE_RT_ATOL_MS = 1e-6
AUX_AUC_ATOL = 1e-6


def _relative_us(value, origin):
    delta = dt(value) - origin
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def _fast_failure_codes(evaluation):
    return [tuple(sorted(codes)) for codes in evaluation.block_failure_codes]


def _official_failure_codes(report):
    return [tuple(sorted({reason.code for reason in diagnostic.failure_reasons}))
            for diagnostic in report.per_block_diagnostics]


def _trace_errors(official_trace, fast_evaluation, t0):
    """Max absolute error of every trace state plus row-grid accounting."""
    fast_times = fast_evaluation.trace_times_us.tolist()
    index = {int(us): i for i, us in enumerate(fast_times)}
    errors = {key: 0.0 for key in ('x', 'xc', 'n', 'S_ms', 'd', 'h',
                                   'RT_eff', 'phase_offset')}
    missing = 0
    for row in official_trace:
        position = index.get(_relative_us(row['time_utc'], t0))
        if position is None:
            missing += 1
            continue
        pairs = (
            ('x', fast_evaluation.x[position], row['x']),
            ('xc', fast_evaluation.xc[position], row['xc']),
            ('n', fast_evaluation.n[position], row['n']),
            ('S_ms', fast_evaluation.S_ms[position], row['ump_S_ms']),
            ('d', fast_evaluation.d[position], row['ump_debt']),
            ('h', fast_evaluation.h[position], row['ump_sleep_inertia_h']),
            ('RT_eff', fast_evaluation.RT_eff[position], row['ump_RT_eff_ms']),
            ('phase_offset', fast_evaluation.phase_offset_hours[position],
             row.get('ump_phase_offset_hours') or 0.0),
        )
        for key, fast_value, official_value in pairs:
            difference = abs(float(fast_value) - float(official_value))
            if difference > errors[key]:
                errors[key] = difference
    return errors, missing


@pytest.fixture(scope='module')
def steady_case():
    fixture = load_scenario_fixture(UTC_SOURCE)
    snapshot = planner_view(fixture)
    t0 = snapshot['now_utc']
    horizon = float(fixture['horizon_hours'])
    kernel = FastKernel(
        deepcopy(snapshot), reference_time_utc=t0, horizon_hours=horizon,
        enable_sleep_inertia=True)
    instinctive = simulate_instinctive_schedule(
        deepcopy(snapshot), reference_time_utc=t0, horizon_hours=horizon)
    baseline = [dict(block) for block in instinctive.sleep_blocks]
    assert baseline, 'canonical steady_day fixture must provide an instinctive plan'
    return {
        'fixture': fixture,
        'snapshot': snapshot,
        't0': t0,
        'horizon': horizon,
        'kernel': kernel,
        'baseline': baseline,
    }


def test_baseline_metrics_trace_and_gate_align_with_official_evaluation(steady_case):
    snapshot = steady_case['snapshot']
    t0 = steady_case['t0']
    horizon = steady_case['horizon']
    blocks = steady_case['baseline']

    official = evaluate_sleep_plan(
        deepcopy(snapshot), deepcopy(blocks), reference_time_utc=t0,
        horizon_hours=horizon, enable_sleep_inertia=True)
    fast = steady_case['kernel'].evaluate(blocks)
    quality = official.waking_quality

    # Gate verdict, criterion map and per-block failure code attribution.
    assert fast.gate_passed is True
    assert fast.gate_passed == official.validity_gate.passed
    assert fast.gate_criteria == official.validity_gate.criteria
    assert _fast_failure_codes(fast) == _official_failure_codes(official)

    # Primary continuous Layer 2 scalars.
    assert fast.w_eff == pytest.approx(quality.w_eff, abs=1e-8)
    assert fast.supra_exceedance_hours == pytest.approx(
        quality.supra_exceedance_hours, abs=1e-9)
    assert fast.supra_auc_ms_hours == pytest.approx(
        quality.supra_auc_ms_hours, abs=AUX_AUC_ATOL)
    for attribute, official_value in (
            ('pvt_mean_rt_ms', quality.pvt_mean_rt_ms),
            ('pvt_p95_rt_ms', quality.pvt_p95_rt_ms),
            ('pvt_max_rt_ms', quality.pvt_max_rt_ms),
            ('mean_reciprocal_rt_per_s', quality.mean_reciprocal_rt_per_s)):
        if official_value is None:
            assert getattr(fast, attribute) is None
        else:
            assert getattr(fast, attribute) == pytest.approx(
                official_value, abs=SAMPLE_RT_ATOL_MS)
    assert fast.non_duty_awake_hours == pytest.approx(
        quality.non_duty_awake_hours, abs=1e-8)
    assert fast.local_daytime_coverage_hours == pytest.approx(
        quality.local_daytime_coverage_hours, abs=1e-8)
    assert fast.local_daytime_coverage_fraction == pytest.approx(
        quality.local_daytime_coverage_fraction, abs=1e-9)
    assert fast.flexible_commitment_overlap_hours == pytest.approx(
        quality.flexible_commitment_overlap_hours, abs=1e-8)
    assert fast.habit_deviation_hours == pytest.approx(
        quality.habit_deviation_hours, abs=1e-8)

    # Recovery curve on the shared 15 min grid and endpoint state.
    official_d_bar = np.asarray(official.recovery_curve.d_bar, dtype=np.float64)
    official_reserve = np.asarray(official.recovery_curve.reserve_score, dtype=np.float64)
    assert len(fast.d_bar) == len(official_d_bar)
    assert len(fast.reserve_score) == len(official_reserve)
    np.testing.assert_allclose(fast.d_bar, official_d_bar, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(fast.reserve_score, official_reserve, rtol=0.0, atol=1e-8)
    assert fast.d_bar_end == pytest.approx(official.recovery_curve.d_bar_end, abs=1e-8)
    assert fast.d_instant_end == pytest.approx(
        official.recovery_curve.d_instant_end, abs=1e-9)
    assert 0.0 < float(fast.reserve_score[-1]) <= 100.0

    # Circadian internal-phase CPD daily trajectory.
    official_days = official.circadian_alignment.days
    assert len(fast.cpd_hours) == len(official_days)
    assert fast.cpd_hours == pytest.approx(
        [day.cpd_hours for day in official_days], abs=1e-7)
    assert fast.cpd_x_hours == pytest.approx(
        [day.x_hours for day in official_days], abs=1e-7)
    assert fast.cpd_y_hours == pytest.approx(
        [day.y_hours for day in official_days], abs=1e-7)
    assert fast.mean_cpd_hours == pytest.approx(
        official.circadian_alignment.mean_cpd_hours, abs=1e-7)
    assert fast.max_cpd_hours == pytest.approx(
        official.circadian_alignment.max_cpd_hours, abs=1e-7)

    # Waking-quality sample lattice: exact discrete boundaries and >340 ms
    # threshold crossings, continuous RT values within tolerance.
    official_samples = quality.awake_rt_samples
    official_starts = np.array(
        [_relative_us(sample.start_utc, dt(t0)) for sample in official_samples],
        dtype=np.int64)
    official_ends = np.array(
        [_relative_us(sample.end_utc, dt(t0)) for sample in official_samples],
        dtype=np.int64)
    assert np.array_equal(fast.sample_starts_us, official_starts)
    assert np.array_equal(fast.sample_ends_us, official_ends)
    official_rt = np.array([sample.rt_ms for sample in official_samples], dtype=np.float64)
    assert len(fast.sample_rt_ms) == len(official_rt)
    np.testing.assert_allclose(fast.sample_rt_ms, official_rt, rtol=0.0,
                               atol=SAMPLE_RT_ATOL_MS)
    assert np.array_equal(official_rt > PVT_IMPAIRMENT_RT_MS,
                          fast.sample_rt_ms > PVT_IMPAIRMENT_RT_MS)

    # Trace-state alignment against the official Layer 1 api seam.
    official_trace = api.compute(
        deepcopy(snapshot), deepcopy(blocks), start_utc=t0,
        end_utc=(dt(t0) + timedelta(hours=horizon)).isoformat().replace('+00:00', 'Z'),
        mode='forecast', enable_sleep_inertia=True)['trace']
    errors, missing = _trace_errors(official_trace, fast, dt(t0))
    assert missing == 0, 'fast kernel row lattice must cover every official trace row'
    assert len(fast.trace_times_us) == len(official_trace)
    for state, error in errors.items():
        assert error <= TRACE_ATOL, f'{state} trace deviation {error:.3e} > {TRACE_ATOL:.1e}'
    # Issue #74 Eq (7)+(9) sleep-inertia overlay: the kernel must exercise a
    # non-trivial h(t) and stay within 1e-6 ms of the official Layer 1 trace.
    assert float(np.max(fast.h)) > 0.0
    assert errors['h'] <= SAMPLE_RT_ATOL_MS
    assert errors['RT_eff'] <= SAMPLE_RT_ATOL_MS


@pytest.mark.parametrize('plan_name, expected_passed, expected_codes', [
    ('empty', True, []),
    ('duty-nap-buffer', False, [('duty_overlap',)]),
])
def test_gate_verdict_and_failure_codes_align_for_boundary_plans(
        steady_case, plan_name, expected_passed, expected_codes):
    snapshot = steady_case['snapshot']
    t0 = steady_case['t0']
    horizon = steady_case['horizon']
    if plan_name == 'empty':
        blocks = []
    else:
        # 11:00-11:30 UTC on day 1 overlaps the canonical 09:00-17:00 Duty;
        # the block is a strategic-nap diagnostic track, and the single-track
        # gate emits only the geometric duty_overlap (no inertia buffer).
        blocks = [{
            'id': 'steady-nap',
            'start_utc': '2026-06-01T11:00:00Z',
            'end_utc': '2026-06-01T11:30:00Z',
            'role': 'strategic_nap',
        }]

    official = evaluate_sleep_plan(
        deepcopy(snapshot), deepcopy(blocks), reference_time_utc=t0,
        horizon_hours=horizon, enable_sleep_inertia=True)
    fast = steady_case['kernel'].evaluate(blocks)

    assert fast.gate_passed is expected_passed
    assert fast.gate_passed == official.validity_gate.passed
    assert fast.gate_criteria == official.validity_gate.criteria
    assert _fast_failure_codes(fast) == expected_codes
    assert _official_failure_codes(official) == expected_codes


def test_fast_kernel_defaults_to_enabled_sleep_inertia(steady_case):
    kernel = FastKernel(deepcopy(steady_case['snapshot']),
                        reference_time_utc=steady_case['t0'],
                        horizon_hours=steady_case['horizon'])
    assert kernel.enable_sleep_inertia is True
    disabled = FastKernel(deepcopy(steady_case['snapshot']),
                          reference_time_utc=steady_case['t0'],
                          horizon_hours=steady_case['horizon'],
                          enable_sleep_inertia=False)
    assert disabled.enable_sleep_inertia is False
    configured_off = FastKernel(
        deepcopy(steady_case['snapshot']), reference_time_utc=steady_case['t0'],
        horizon_hours=steady_case['horizon'],
        physiology_config={'enable_sleep_inertia': False})
    assert configured_off.enable_sleep_inertia is False


def test_evaluate_rejects_invalid_block_inputs(steady_case):
    kernel = steady_case['kernel']
    t0 = dt(steady_case['t0'])
    first = {
        'id': 'a',
        'start_utc': (t0 + timedelta(hours=1)).isoformat().replace('+00:00', 'Z'),
        'end_utc': (t0 + timedelta(hours=3)).isoformat().replace('+00:00', 'Z'),
    }
    overlap = {
        'id': 'b',
        'start_utc': (t0 + timedelta(hours=2)).isoformat().replace('+00:00', 'Z'),
        'end_utc': (t0 + timedelta(hours=4)).isoformat().replace('+00:00', 'Z'),
    }
    outside = {
        'id': 'c',
        'start_utc': (t0 + timedelta(hours=steady_case['horizon'] - 1)).isoformat()
                     .replace('+00:00', 'Z'),
        'end_utc': (t0 + timedelta(hours=steady_case['horizon'] + 1)).isoformat()
                   .replace('+00:00', 'Z'),
    }
    with pytest.raises(ValueError, match='must not overlap'):
        kernel.evaluate([first, overlap])
    with pytest.raises(ValueError, match='outside the evaluation horizon'):
        kernel.evaluate([outside])
    with pytest.raises(ValueError, match='list of block dicts'):
        kernel.evaluate(['not-a-block'])
    with pytest.raises(ValueError, match='non-empty string'):
        kernel.evaluate([{'start_utc': first['start_utc'], 'end_utc': first['end_utc']}])
