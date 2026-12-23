"""Alignment and hot-path benchmark for the pure-numeric 6D minute kernel.

Run from the repository root with the 205agent interpreter::

    python -m benchmarks.verify_fast_kernel

The script compares :class:`app.planner.fast_kernel.FastKernel` pointwise
against the original Layer 1 trace and Layer 2 report produced by
``evaluate_sleep_plan(..., enable_sleep_inertia=True)`` on:

1. the three eva-e plans used in the earlier DP experiment:
   - the original 9-block DP plan (6.0 h + 2.25 h split),
   - the start-anchored 5 x 8.25 h merged plan,
   - the center-anchored 5 x 8.25 h merged plan;
2. baseline/boundary samples for all six committed Eva scenarios:
   - the habitual-night baseline clipped to free spans,
   - an empty (all-awake) plan,
   - the duty-overlap/fragment gate-failing boundary plan.

Everything is read-only against the committed JSON fixtures: no database file
is read or written, and no existing module is modified.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import math
import statistics
import time

import numpy as np

from app.contracts.time import dt, interval, stamp
from app.evaluation import evaluate_sleep_plan
from app.evaluation.constants import PVT_IMPAIRMENT_RT_MS
from app.planner.fast_kernel import FastKernel, _to_us
from app.sleep_model import api
from rooster_eval.ablation.fixtures import load_scenarios
from rooster_eval.ablation.provider import mock_blocks, mock_valid_blocks

UTC = timezone.utc

# ---------------------------------------------------------------------------
# eva-e split/merged plans (from the earlier DP inertia experiment)
# ---------------------------------------------------------------------------
EVA_E_ORIGINAL_BLOCKS = [
    {'id': 'verify-main-1', 'start_utc': '2026-11-20T20:30:00Z',
     'end_utc': '2026-11-21T02:00:00Z', 'role': 'main'},
    {'id': 'verify-main-2', 'start_utc': '2026-11-21T13:45:00Z',
     'end_utc': '2026-11-21T19:45:00Z', 'role': 'main'},
    {'id': 'verify-main-3', 'start_utc': '2026-11-21T20:45:00Z',
     'end_utc': '2026-11-21T23:00:00Z', 'role': 'main'},
    {'id': 'verify-main-4', 'start_utc': '2026-11-22T13:30:00Z',
     'end_utc': '2026-11-22T19:30:00Z', 'role': 'main'},
    {'id': 'verify-main-5', 'start_utc': '2026-11-22T20:30:00Z',
     'end_utc': '2026-11-22T22:45:00Z', 'role': 'main'},
    {'id': 'verify-main-6', 'start_utc': '2026-11-23T13:15:00Z',
     'end_utc': '2026-11-23T19:15:00Z', 'role': 'main'},
    {'id': 'verify-main-7', 'start_utc': '2026-11-23T20:15:00Z',
     'end_utc': '2026-11-23T22:30:00Z', 'role': 'main'},
    {'id': 'verify-main-8', 'start_utc': '2026-11-24T13:00:00Z',
     'end_utc': '2026-11-24T19:15:00Z', 'role': 'main'},
    {'id': 'verify-main-9', 'start_utc': '2026-11-24T20:45:00Z',
     'end_utc': '2026-11-24T22:45:00Z', 'role': 'main'},
]
EVA_E_ID = 'eva-e-syd-return-recovery-20261120T1200Z'


def _parse(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(UTC)


def _stamp(value):
    return value.astimezone(UTC).isoformat().replace('+00:00', 'Z')


def _duration_hours(block):
    return (_parse(block['end_utc']) - _parse(block['start_utc'])).total_seconds() / 3600.0


def _horizontal_blocks(raw_blocks):
    out = []
    for index, block in enumerate(sorted(raw_blocks, key=lambda item: item['start_utc'])):
        role = 'strategic_nap' if _duration_hours(block) <= 40.0 / 60.0 + 1e-9 else 'main'
        out.append({
            'id': f'verify-{role}-{index + 1}',
            'start_utc': block['start_utc'], 'end_utc': block['end_utc'], 'role': role,
        })
    return out


def _eva_e_merged_plans(blocks):
    ordered = sorted(blocks, key=lambda item: item['start_utc'])
    result = {
        'start_anchored_8_25h': [dict(ordered[0])],
        'center_anchored_8_25h': [dict(ordered[0])],
    }
    for left_index in (1, 3, 5, 7):
        left = ordered[left_index]
        right = ordered[left_index + 1]
        start = _parse(left['start_utc'])
        end = _parse(right['end_utc'])
        gap = _parse(right['start_utc']) - _parse(left['end_utc'])
        variants = {
            'start_anchored_8_25h': (start, start + timedelta(hours=8.25)),
            'center_anchored_8_25h': (start + gap / 2, end - gap / 2),
        }
        for key, (new_start, new_end) in variants.items():
            result[key].append({'start_utc': _stamp(new_start), 'end_utc': _stamp(new_end),
                                'role': 'main'})
    return {key: _horizontal_blocks(value) for key, value in result.items()}


def _percentile(values, fraction):
    ordered = sorted(values)
    rank = fraction * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _trace_errors(original_trace, fast_eval, t0):
    """Pointwise max absolute errors on the original trace grid."""
    fast_times = fast_eval.trace_times_us.tolist()
    index = {us: i for i, us in enumerate(fast_times)}
    errors = {key: 0.0 for key in ('x', 'xc', 'n', 'S_ms', 'd', 'h', 'RT_eff',
                                   'phase_offset')}
    missing = 0
    extra_seen = set()
    for row in original_trace:
        rel_us = _to_us(dt(row['time_utc']), t0)
        i = index.get(rel_us)
        if i is None:
            missing += 1
            continue
        extra_seen.add(rel_us)
        pairs = (
            ('x', fast_eval.x[i], row['x']),
            ('xc', fast_eval.xc[i], row['xc']),
            ('n', fast_eval.n[i], row['n']),
            ('S_ms', fast_eval.S_ms[i], row['ump_S_ms']),
            ('d', fast_eval.d[i], row['ump_debt']),
            ('h', fast_eval.h[i], row['ump_sleep_inertia_h']),
            ('RT_eff', fast_eval.RT_eff[i], row['ump_RT_eff_ms']),
            ('phase_offset', fast_eval.phase_offset_hours[i],
             row.get('ump_phase_offset_hours') or 0.0),
        )
        for key, a, b in pairs:
            diff = abs(float(a) - float(b))
            if diff > errors[key]:
                errors[key] = diff
    errors['missing_rows'] = missing
    errors['extra_rows'] = len(fast_times) - len(extra_seen)
    return errors


def _compare_case(name, kernel, scenario, blocks, rounds):
    snapshot = scenario.planner_snapshot()
    t0 = dt(scenario.reference_time_utc)
    horizon = scenario.horizon_hours

    ref = evaluate_sleep_plan(
        deepcopy(snapshot), deepcopy(blocks),
        reference_time_utc=scenario.reference_time_utc,
        horizon_hours=horizon, enable_sleep_inertia=True)
    original_trace = api.compute(
        deepcopy(snapshot), deepcopy(blocks),
        start_utc=scenario.reference_time_utc,
        end_utc=stamp(t0 + timedelta(hours=horizon)),
        mode='forecast', enable_sleep_inertia=True)['trace']
    fast = kernel.evaluate(blocks)

    trace_err = _trace_errors(original_trace, fast, t0)

    # Waking quality / >340 ms.
    original_samples = ref.waking_quality.awake_rt_samples
    orig_starts = np.array([_to_us(dt(s.start_utc), t0) for s in original_samples],
                           dtype=np.int64)
    orig_ends = np.array([_to_us(dt(s.end_utc), t0) for s in original_samples],
                         dtype=np.int64)
    orig_rt = np.array([s.rt_ms for s in original_samples], dtype=np.float64)
    sample_times_match = (len(orig_starts) == len(fast.sample_starts_us)
                          and np.array_equal(orig_starts, fast.sample_starts_us)
                          and np.array_equal(orig_ends, fast.sample_ends_us))
    if len(orig_rt) == len(fast.sample_rt_ms):
        rt_mid_max = float(np.max(np.abs(orig_rt - fast.sample_rt_ms))) \
            if len(orig_rt) else 0.0
        orig_cross = orig_rt > PVT_IMPAIRMENT_RT_MS
        fast_cross = fast.sample_rt_ms > PVT_IMPAIRMENT_RT_MS
        crossing_mismatch = int(np.count_nonzero(orig_cross != fast_cross))
    else:
        rt_mid_max = float('nan')
        crossing_mismatch = -1
    crossing_match = crossing_mismatch == 0

    w_eff_err = abs(fast.w_eff - ref.waking_quality.w_eff)
    exceed_h_err = abs(fast.supra_exceedance_hours
                       - ref.waking_quality.supra_exceedance_hours)
    auc_err = abs(fast.supra_auc_ms_hours - ref.waking_quality.supra_auc_ms_hours)
    pvt_mean_err = abs(fast.pvt_mean_rt_ms - ref.waking_quality.pvt_mean_rt_ms)
    pvt_p95_err = abs(fast.pvt_p95_rt_ms - ref.waking_quality.pvt_p95_rt_ms)
    pvt_max_err = abs(fast.pvt_max_rt_ms - ref.waking_quality.pvt_max_rt_ms)

    # ReserveScore / d_bar.
    orig_d_bar = np.asarray(ref.recovery_curve.d_bar, dtype=np.float64)
    orig_reserve = np.asarray(ref.recovery_curve.reserve_score, dtype=np.float64)
    reserve_err = float(np.max(np.abs(fast.reserve_score - orig_reserve))) \
        if len(orig_reserve) else 0.0
    d_bar_err = float(np.max(np.abs(fast.d_bar - orig_d_bar))) if len(orig_d_bar) else 0.0
    reserve_end_err = abs(fast.reserve_score[-1] - orig_reserve[-1]) \
        if len(orig_reserve) else 0.0

    # CPD.
    orig_days = ref.circadian_alignment.days
    orig_cpd = np.array([d.cpd_hours for d in orig_days], dtype=np.float64)
    orig_x = np.array([d.x_hours for d in orig_days], dtype=np.float64)
    fast_cpd = np.asarray(fast.cpd_hours, dtype=np.float64)
    fast_x = np.asarray(fast.cpd_x_hours, dtype=np.float64)
    if len(orig_days) == len(fast.cpd_hours):
        cpd_err = float(np.max(np.abs(fast_cpd - orig_cpd))) if len(orig_days) else 0.0
        cpd_x_err = float(np.max(np.abs(fast_x - orig_x))) if len(orig_days) else 0.0
        mean_cpd_err = abs(fast.mean_cpd_hours - ref.circadian_alignment.mean_cpd_hours)
    else:
        cpd_err = cpd_x_err = mean_cpd_err = float('nan')
    day_count_match = len(orig_days) == len(fast.cpd_hours)

    # Gate classification + reason codes.
    orig_codes = [
        (diag.block_id, tuple(sorted({reason.code for reason in diag.failure_reasons})))
        for diag in ref.per_block_diagnostics]
    fast_codes = [
        (block['id'], tuple(sorted(codes)))
        for block, codes in zip(blocks, fast.block_failure_codes)]
    gate_match = (fast.gate_passed == ref.validity_gate.passed
                  and fast.gate_criteria == ref.validity_gate.criteria)
    gate_codes_match = orig_codes == fast_codes and len(blocks) == len(fast.block_failure_codes)

    # Hot timing (after two warm-up evaluations).
    kernel.evaluate(blocks)
    kernel.evaluate(blocks)
    samples_ms = []
    for _ in range(rounds):
        begin = time.perf_counter()
        kernel.evaluate(blocks)
        samples_ms.append((time.perf_counter() - begin) * 1000.0)
    median_ms = statistics.median(samples_ms)
    p95_ms = _percentile(samples_ms, 0.95)

    profiled = kernel.evaluate(blocks, profile=True)

    return {
        'case': name, 'scenario_id': scenario.scenario_id,
        'block_count': len(blocks),
        'trace_rows': len(original_trace),
        'trace': trace_err,
        'rt_mid_max': rt_mid_max,
        'sample_times_match': bool(sample_times_match),
        'crossing_mismatch': crossing_mismatch,
        'crossing_match': bool(crossing_match),
        'w_eff_err': w_eff_err,
        'exceedance_hours_err': exceed_h_err,
        'supra_auc_err': auc_err,
        'pvt_mean_err': pvt_mean_err,
        'pvt_p95_err': pvt_p95_err,
        'pvt_max_err': pvt_max_err,
        'reserve_err': reserve_err,
        'reserve_end_err': reserve_end_err,
        'd_bar_err': d_bar_err,
        'cpd_err': cpd_err,
        'cpd_x_err': cpd_x_err,
        'mean_cpd_err': mean_cpd_err,
        'day_count_match': bool(day_count_match),
        'gate_match': bool(gate_match),
        'gate_codes_match': bool(gate_codes_match),
        'fast_gate_passed': bool(fast.gate_passed),
        'ref_gate_passed': bool(ref.validity_gate.passed),
        'median_ms': median_ms, 'p95_ms': p95_ms,
        'stage_ms': profiled.stage_timings_ms,
        'fast_metrics': {
            'w_eff': fast.w_eff,
            'supra_exceedance_hours': fast.supra_exceedance_hours,
            'reserve_score_end': float(fast.reserve_score[-1]),
            'cpd_mean_hours': fast.mean_cpd_hours,
            'gate_passed': bool(fast.gate_passed),
        },
        'ref_metrics': {
            'w_eff': ref.waking_quality.w_eff,
            'supra_exceedance_hours': ref.waking_quality.supra_exceedance_hours,
            'reserve_score_end': ref.recovery_curve.reserve_score[-1],
            'cpd_mean_hours': ref.circadian_alignment.mean_cpd_hours,
            'gate_passed': bool(ref.validity_gate.passed),
        },
    }


def main():
    scenarios = {scenario.scenario_id: scenario for scenario in load_scenarios()}
    eva_e = scenarios[EVA_E_ID]
    eva_e_original = _horizontal_blocks(EVA_E_ORIGINAL_BLOCKS)
    merged = _eva_e_merged_plans(eva_e_original)

    # One-time initialization timing per scenario (prior cache warms on the
    # first scenario; report the cold first init and subsequent timings).
    kernels = {}
    init_ms = {}
    for scenario_id in sorted(scenarios):
        scenario = scenarios[scenario_id]
        begin = time.perf_counter()
        kernels[scenario_id] = FastKernel(
            scenario.planner_snapshot(),
            reference_time_utc=scenario.reference_time_utc,
            horizon_hours=scenario.horizon_hours,
            enable_sleep_inertia=True,
        )
        init_ms[scenario_id] = (time.perf_counter() - begin) * 1000.0

    # Build the case list.
    cases = []
    cases.append(('eva-e-special / original-9-blocks', eva_e, eva_e_original))
    cases.append(('eva-e-special / start-aligned-5x8.25h', eva_e,
                  merged['start_anchored_8_25h']))
    cases.append(('eva-e-special / center-aligned-5x8.25h', eva_e,
                  merged['center_anchored_8_25h']))
    for scenario_id in sorted(scenarios):
        scenario = scenarios[scenario_id]
        label = scenario_id.split('-', 2)[1].upper()
        cases.append((f'eva-{label} / baseline-habitual', scenario,
                      mock_valid_blocks(scenario)))
        cases.append((f'eva-{label} / boundary-empty', scenario, []))
        cases.append((f'eva-{label} / boundary-duty-overlap', scenario,
                      mock_blocks(scenario, 'vanilla_llm', 1, 0)))

    results = []
    for name, scenario, blocks in cases:
        result = _compare_case(name, kernels[scenario.scenario_id], scenario, blocks, 25)
        results.append(result)

    # Print concise comparison tables.
    header = ('| Case | blocks | max x | max xc | max n | max S | max d | max h | '
              'max RT_eff | RT_mid | W_eff err | >340h err | cross | Reserve err | '
              'CPD err | Gate | codes | med ms | p95 ms |')
    print(header)
    print('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
          '---: | ---: | :---: | ---: | ---: | :---: | :---: | ---: | ---: |')
    for r in results:
        tr = r['trace']
        print(
            f"| {r['case']} | {r['block_count']} | {tr['x']:.3e} | {tr['xc']:.3e} | "
            f"{tr['n']:.3e} | {tr['S_ms']:.3e} | {tr['d']:.3e} | {tr['h']:.3e} | "
            f"{tr['RT_eff']:.3e} | {r['rt_mid_max']:.3e} | {r['w_eff_err']:.3e} | "
            f"{r['exceedance_hours_err']:.3e} | {'OK' if r['crossing_match'] else 'FAIL'} | "
            f"{r['reserve_err']:.3e} | {r['cpd_err']:.3e} | "
            f"{'OK' if r['gate_match'] else 'FAIL'} | "
            f"{'OK' if r['gate_codes_match'] else 'DIFF'} | "
            f"{r['median_ms']:.2f} | {r['p95_ms']:.2f} |")

    print('\nOne-time init (ms):')
    for scenario_id in sorted(init_ms):
        print(f'  {scenario_id}: {init_ms[scenario_id]:.1f}')
    ordered_init = [init_ms[k] for k in sorted(init_ms)]
    print(f'  first(cold prior)={ordered_init[0]:.1f}  '
          f'median={statistics.median(ordered_init):.1f}  '
          f'min={min(ordered_init):.1f}  max={max(ordered_init):.1f}')

    all_medians = [r['median_ms'] for r in results]
    all_p95 = [r['p95_ms'] for r in results]
    print('\nHot evaluation across all cases:')
    print(f'  median of medians={statistics.median(all_medians):.2f} ms  '
          f'median of p95={statistics.median(all_p95):.2f} ms  '
          f'max p95={max(all_p95):.2f} ms')

    print('\nStage breakdown (profiled eva-e-special cases, ms):')
    for r in results[:3]:
        stages = r['stage_ms']
        print(f"  {r['case']}: " + '  '.join(
            f'{key}={value:.2f}' for key, value in stages.items()))

    # Hard alignment gates: gate classification and >340 ms crossing must be
    # 100% consistent; trace/metric errors are reported above.
    gate_failures = [r['case'] for r in results if not r['gate_match']]
    crossing_failures = [r['case'] for r in results if not r['crossing_match']]
    day_failures = [r['case'] for r in results if not r['day_count_match']]
    sample_time_failures = [r['case'] for r in results if not r['sample_times_match']]
    missing_rows = [r['case'] for r in results
                    if r['trace']['missing_rows'] or r['trace']['extra_rows']]
    summary = {
        'cases': len(results),
        'gate_matches': sum(1 for r in results if r['gate_match']),
        'gate_code_matches': sum(1 for r in results if r['gate_codes_match']),
        'crossing_matches': sum(1 for r in results if r['crossing_match']),
        'max_trace_errors': {
            key: max(r['trace'][key] for r in results)
            for key in ('x', 'xc', 'n', 'S_ms', 'd', 'h', 'RT_eff', 'phase_offset')
        },
        'max_metric_errors': {
            'w_eff': max(r['w_eff_err'] for r in results),
            'exceedance_hours': max(r['exceedance_hours_err'] for r in results),
            'supra_auc': max(r['supra_auc_err'] for r in results),
            'rt_mid': max(r['rt_mid_max'] for r in results),
            'reserve': max(r['reserve_err'] for r in results),
            'd_bar': max(r['d_bar_err'] for r in results),
            'cpd': max(r['cpd_err'] for r in results),
            'mean_cpd': max(r['mean_cpd_err'] for r in results),
        },
        'gate_failures': gate_failures,
        'crossing_failures': crossing_failures,
        'day_count_failures': day_failures,
        'sample_time_failures': sample_time_failures,
        'missing_rows': missing_rows,
        'init_ms': init_ms,
        'hot_ms': {
            'min_median': min(all_medians),
            'median_of_medians': statistics.median(all_medians),
            'max_median': max(all_medians),
            'median_of_p95': statistics.median(all_p95),
            'max_p95': max(all_p95),
        },
    }
    print('\nSUMMARY_JSON')
    print(json.dumps(summary, indent=2, sort_keys=True))
    assert not gate_failures, f'gate classification mismatches: {gate_failures}'
    assert not crossing_failures, f'>340 ms crossing mismatches: {crossing_failures}'
    assert not day_failures, f'CPD day count mismatches: {day_failures}'
    assert not sample_time_failures, f'waking sample time mismatches: {sample_time_failures}'
    assert not missing_rows, f'trace row grid mismatches: {missing_rows}'


if __name__ == '__main__':
    main()
