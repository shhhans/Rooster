"""Eva same-scale baseline + experimental event-search benchmark (Step 2).

Run from the repository root with the 205agent interpreter::

    python -m benchmarks.eval_event_search
    python -m benchmarks.eval_event_search --source-db C:/Temp/eval-copy.db

The script:

1. runs the deterministic ``instinctive`` baseline on all six Eva scenarios
   and evaluates it with ``evaluate_sleep_plan(..., enable_sleep_inertia=True)``
   so every metric shares the same sleep-inertia scale (``W_eff``,
   ``>340 ms``, endpoint ``ReserveScore``, ``CPD``, block count);
2. runs :func:`app.planner.event_search.run_event_search` on a fresh
   :class:`app.planner.fast_kernel.FastKernel` with a fixed per-scenario
   evaluation budget (the deterministic instinctive plan is supplied as one
   extra multi-start seed; internal local-hour seeds are always present);
3. prints per-scenario metrics, six-scenario means, per-scenario evaluation
   counts and wall-clock time, plus the 4D Pareto balanced pick and the
   representative ``waking_first`` pick;
4. re-evaluates the selected representative plans through the official
   ``evaluate_sleep_plan(..., enable_sleep_inertia=True)`` seam to verify
   fast-kernel alignment, and re-runs one scenario to prove determinism.

With ``--source-db`` the committed fixture directory is bypassed: the six
fixtures are re-extracted read-only from the supplied database copy into a
temporary directory (the archived initial database must always be copied to a
temporary path first; never point this flag at the source archive directly).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import time

from app.evaluation import evaluate_sleep_plan, simulate_instinctive_schedule
from app.planner.event_search import (
    EventSearchConfig,
    EventSearchResult,
    run_event_search,
)
from app.planner.fast_kernel import FastKernel
from rooster_eval.ablation.extractor import DEFAULT_SOURCE_SHA256, extract_fixtures
from rooster_eval.ablation.fixtures import load_scenarios

DEFAULT_BUDGET = 320
ALIGNMENT_TOLERANCE = 1e-6


def _load_benchmark_scenarios(source_db):
    if not source_db:
        return load_scenarios(), 'committed-fixtures'
    with tempfile.TemporaryDirectory(prefix='rooster-event-search-fixtures-') as tmp:
        paths = extract_fixtures(source_db, output_dir=tmp,
                                 expected_sha256=DEFAULT_SOURCE_SHA256)
        scenarios = load_scenarios(tmp)
        if len(paths) != len(scenarios):
            raise RuntimeError('fixture extraction count mismatch')
        return scenarios, f'extracted-from-temp-db-copy:{Path(source_db).name}'


def _official_metrics(report):
    quality = report.waking_quality
    return {
        'w_eff': float(quality.w_eff),
        'supra_exceedance_hours': float(quality.supra_exceedance_hours),
        'reserve_score_end': float(report.recovery_curve.reserve_score[-1]),
        'cpd_mean_hours': float(report.circadian_alignment.mean_cpd_hours),
        'gate_passed': bool(report.validity_gate.passed),
    }


def _fast_metrics(fast_evaluation):
    return {
        'w_eff': float(fast_evaluation.w_eff),
        'supra_exceedance_hours': float(fast_evaluation.supra_exceedance_hours),
        'reserve_score_end': float(fast_evaluation.reserve_score[-1]),
        'cpd_mean_hours': float(fast_evaluation.mean_cpd_hours),
        'gate_passed': bool(fast_evaluation.gate_passed),
    }


def _candidate_payload(candidate):
    if candidate is None:
        return None
    return {
        'block_count': len(candidate.plan),
        'metrics': candidate.metrics.to_dict(),
        'source': candidate.source,
        'blocks': [dict(block) for block in candidate.blocks],
    }


def _alignment_errors(fast_metrics, official_metrics):
    return {
        'w_eff': abs(fast_metrics['w_eff'] - official_metrics['w_eff']),
        'supra_exceedance_hours': abs(fast_metrics['supra_exceedance_hours']
                                      - official_metrics['supra_exceedance_hours']),
        'reserve_score_end': abs(fast_metrics['reserve_score_end']
                                 - official_metrics['reserve_score_end']),
        'cpd_mean_hours': abs(fast_metrics['cpd_mean_hours']
                              - official_metrics['cpd_mean_hours']),
        'gate_match': (fast_metrics['gate_passed']
                       == official_metrics['gate_passed']),
    }


def _avg(values):
    values = list(values)
    return sum(values) / len(values)


def _mean(rows, key):
    return _avg(row[key] for row in rows)


def _metric_means(rows):
    return {
        'w_eff': _mean(rows, 'w_eff'),
        'supra_exceedance_hours': _mean(rows, 'supra_exceedance_hours'),
        'reserve_score_end': _mean(rows, 'reserve_score_end'),
        'cpd_mean_hours': _mean(rows, 'cpd_mean_hours'),
    }


def _scenario_result(scenario, budget):
    snapshot = scenario.planner_snapshot()
    t0 = scenario.reference_time_utc
    horizon = scenario.horizon_hours

    baseline_started = time.perf_counter()
    instinctive = simulate_instinctive_schedule(
        snapshot, reference_time_utc=t0, horizon_hours=horizon)
    baseline_sim_ms = (time.perf_counter() - baseline_started) * 1000.0
    baseline_blocks = [dict(block) for block in instinctive.sleep_blocks]

    official_started = time.perf_counter()
    baseline_report = evaluate_sleep_plan(
        deepcopy(snapshot), deepcopy(baseline_blocks),
        reference_time_utc=t0, horizon_hours=horizon,
        enable_sleep_inertia=True)
    baseline_official_eval_ms = (time.perf_counter() - official_started) * 1000.0
    baseline_metrics = _official_metrics(baseline_report)

    kernel_started = time.perf_counter()
    kernel = FastKernel(
        deepcopy(snapshot), reference_time_utc=t0, horizon_hours=horizon,
        enable_sleep_inertia=True)
    kernel_init_ms = (time.perf_counter() - kernel_started) * 1000.0

    baseline_fast_metrics = _fast_metrics(kernel.evaluate(baseline_blocks))

    search_started = time.perf_counter()
    result = run_event_search(
        kernel, initial_blocks=[baseline_blocks],
        config=EventSearchConfig(max_evaluations=budget))
    search_ms = (time.perf_counter() - search_started) * 1000.0

    representative = result.policy_picks['waking_first']
    balanced = result.balanced
    if representative is None:
        raise RuntimeError(f'event search produced no gate-passing plan for '
                           f'{scenario.scenario_id}')

    official_rep_started = time.perf_counter()
    rep_report = evaluate_sleep_plan(
        deepcopy(snapshot), deepcopy([dict(block) for block in representative.blocks]),
        reference_time_utc=t0, horizon_hours=horizon,
        enable_sleep_inertia=True)
    official_rep_ms = (time.perf_counter() - official_rep_started) * 1000.0
    rep_official_metrics = _official_metrics(rep_report)
    rep_fast_metrics = {
        'w_eff': representative.metrics.w_eff,
        'supra_exceedance_hours': representative.metrics.exceedance_hours,
        'reserve_score_end': representative.metrics.reserve_score_end,
        'cpd_mean_hours': representative.metrics.cpd_mean_hours,
        'gate_passed': True,
    }
    representative_alignment = _alignment_errors(rep_fast_metrics,
                                                 rep_official_metrics)
    baseline_alignment = _alignment_errors(baseline_fast_metrics,
                                           baseline_metrics)
    for label, errors in (('representative', representative_alignment),
                          ('baseline', baseline_alignment)):
        if not errors['gate_match']:
            raise AssertionError(f'{scenario.scenario_id}: {label} gate mismatch '
                                 'between fast kernel and official evaluator')
        for key in ('w_eff', 'supra_exceedance_hours', 'reserve_score_end',
                    'cpd_mean_hours'):
            if errors[key] > ALIGNMENT_TOLERANCE:
                raise AssertionError(
                    f'{scenario.scenario_id}: {label} {key} error '
                    f'{errors[key]:.3e} exceeds {ALIGNMENT_TOLERANCE}')

    return {
        'scenario_id': scenario.scenario_id,
        'label': scenario.scenario_id.split('-')[1],
        'reference_time_utc': t0,
        'horizon_hours': horizon,
        'baseline': {
            'blocks': len(baseline_blocks),
            'metrics': baseline_metrics,
            'failure_kind': (instinctive.failure_kind.value
                             if instinctive.failure_kind else None),
            'baseline_sim_ms': baseline_sim_ms,
            'official_eval_ms': baseline_official_eval_ms,
            'blocks_payload': baseline_blocks,
        },
        'search': {
            'evaluations': result.evaluations,
            'gate_passing_evaluations': result.gate_passing_evaluations,
            'failed_evaluations': result.failed_evaluations,
            'seed_count': result.seed_count,
            'frontier_size': len(result.frontier),
            'search_ms': search_ms,
            'kernel_init_ms': kernel_init_ms,
            'operator_evaluations': dict(result.operator_evaluations),
            'operator_valid': dict(result.operator_valid),
            'balanced': _candidate_payload(balanced),
            'representative': _candidate_payload(representative),
            'policy_picks': {
                key: _candidate_payload(candidate)
                for key, candidate in result.policy_picks.items()
            },
            'official_representative_eval_ms': official_rep_ms,
        },
        'alignment': {
            'representative': representative_alignment,
            'baseline': baseline_alignment,
        },
    }, (kernel, snapshot, baseline_blocks, baseline_metrics)


def _determinism_check(kernel_factory, budget, scenario):
    snapshot = scenario.planner_snapshot()
    t0 = scenario.reference_time_utc
    horizon = scenario.horizon_hours
    instinctive = simulate_instinctive_schedule(
        snapshot, reference_time_utc=t0, horizon_hours=horizon)
    baseline_blocks = [dict(block) for block in instinctive.sleep_blocks]

    def run_once():
        kernel = kernel_factory(snapshot, t0, horizon)
        return run_event_search(
            kernel, initial_blocks=[baseline_blocks],
            config=EventSearchConfig(max_evaluations=budget))

    first = run_once()
    second = run_once()

    def fingerprint(result: EventSearchResult):
        return {
            'evaluations': result.evaluations,
            'gate_passing_evaluations': result.gate_passing_evaluations,
            'failed_evaluations': result.failed_evaluations,
            'frontier': [
                (candidate.plan, candidate.metrics.objective)
                for candidate in result.frontier
            ],
            'balanced': (None if result.balanced is None
                         else (result.balanced.plan,
                               result.balanced.metrics.objective)),
            'representative': (
                None if result.policy_picks['waking_first'] is None
                else (result.policy_picks['waking_first'].plan,
                      result.policy_picks['waking_first'].metrics.objective)),
        }

    identical = fingerprint(first) == fingerprint(second)
    return {
        'scenario_id': scenario.scenario_id,
        'identical': identical,
        'evaluations': first.evaluations,
        'frontier_size': len(first.frontier),
        'operator_evaluations': dict(first.operator_evaluations),
    }


def _fmt(value, digits=3):
    if value is None:
        return 'n/a'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, float):
        if math.isnan(value):
            return 'n/a'
        return f'{value:.{digits}f}'
    return str(value)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Eva same-scale event-search prototype benchmark (Step 2)')
    parser.add_argument('--budget', type=int, default=DEFAULT_BUDGET,
                        help=f'maximum FastKernel evaluations per scenario '
                             f'(default {DEFAULT_BUDGET})')
    parser.add_argument('--source-db', default=None,
                        help='optional temporary copy of the archived Eva initial DB; '
                             'when set, fixtures are re-extracted read-only from it')
    parser.add_argument('--json-out', default=None,
                        help='optional path to write the full summary JSON')
    parser.add_argument('--no-determinism-check', action='store_true',
                        help='skip the repeated eva-a search determinism check')
    args = parser.parse_args(argv)
    if args.budget < 1:
        raise SystemExit('--budget must be at least 1')

    scenarios, scenario_source = _load_benchmark_scenarios(args.source_db)
    results = []
    for scenario in scenarios:
        result, _runtime = _scenario_result(scenario, args.budget)
        results.append(result)

    determinism = None
    if not args.no_determinism_check:
        def factory(snapshot, t0, horizon):
            return FastKernel(snapshot, reference_time_utc=t0,
                              horizon_hours=horizon,
                              enable_sleep_inertia=True)
        determinism = _determinism_check(factory, args.budget, scenarios[0])
        if not determinism['identical']:
            raise AssertionError('event search determinism check failed')

    baseline_rows = [row['baseline']['metrics'] for row in results]
    balanced_rows = [row['search']['balanced']['metrics'] for row in results]
    representative_rows = [row['search']['representative']['metrics']
                           for row in results]
    means = {
        'instinctive': _metric_means(baseline_rows),
        'search_balanced': _metric_means(balanced_rows),
        'search_representative_waking_first': _metric_means(representative_rows),
        'blocks': {
            'instinctive': _avg(row['baseline']['blocks'] for row in results),
            'search_balanced': _avg(
                row['search']['balanced']['block_count'] for row in results),
            'search_representative_waking_first': _avg(
                row['search']['representative']['block_count'] for row in results),
        },
        'evaluations': _avg(row['search']['evaluations'] for row in results),
        'gate_passing_evaluations': _avg(
            row['search']['gate_passing_evaluations'] for row in results),
        'failed_evaluations': _avg(
            row['search']['failed_evaluations'] for row in results),
        'search_ms': _avg(row['search']['search_ms'] for row in results),
        'kernel_init_ms': _avg(
            row['search']['kernel_init_ms'] for row in results),
        'baseline_sim_ms': _avg(
            row['baseline']['baseline_sim_ms'] for row in results),
    }

    alignment_summary = {
        'tolerance': ALIGNMENT_TOLERANCE,
        'representative_max_errors': {
            key: max(row['alignment']['representative'][key] for row in results)
            for key in ('w_eff', 'supra_exceedance_hours',
                        'reserve_score_end', 'cpd_mean_hours')
        },
        'baseline_max_errors': {
            key: max(row['alignment']['baseline'][key] for row in results)
            for key in ('w_eff', 'supra_exceedance_hours',
                        'reserve_score_end', 'cpd_mean_hours')
        },
        'all_gate_matches': all(
            row['alignment']['representative']['gate_match']
            and row['alignment']['baseline']['gate_match']
            for row in results),
    }

    summary = {
        'schema_version': 'rooster-event-search-eval-v1',
        'scenario_source': scenario_source,
        'budget': args.budget,
        'scenarios': results,
        'means': means,
        'alignment_summary': alignment_summary,
        'determinism': determinism,
    }
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(summary, indent=2, sort_keys=True) + '\n',
            encoding='utf-8')

    print(f'# Eva event-search benchmark (source={scenario_source}, '
          f'budget={args.budget} evals/scenario)')
    print()
    print('## Per-scenario: instinctive (enable_sleep_inertia=True) vs '
          'event search representative (waking_first Pareto point)')
    print('| Scenario | Inst blocks | Inst W_eff | Inst >340ms h | Inst Reserve | '
          'Inst CPD | Search blocks | Search W_eff | Search >340ms h | '
          'Search Reserve | Search CPD |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for row in results:
        base = row['baseline']['metrics']
        rep = row['search']['representative']['metrics']
        print(f"| {row['label']} | {row['baseline']['blocks']} | "
              f"{_fmt(base['w_eff'])} | {_fmt(base['supra_exceedance_hours'])} | "
              f"{_fmt(base['reserve_score_end'], 2)} | {_fmt(base['cpd_mean_hours'])} | "
              f"{row['search']['representative']['block_count']} | "
              f"{_fmt(rep['w_eff'])} | {_fmt(rep['supra_exceedance_hours'])} | "
              f"{_fmt(rep['reserve_score_end'], 2)} | {_fmt(rep['cpd_mean_hours'])} |")

    print()
    print('## Six-scenario means (instinctive vs search balanced vs representative)')
    print('| Arm | W_eff | >340ms h | Reserve | CPD mean h | blocks |')
    print('|---|---:|---:|---:|---:|---:|')
    for label, key in (('instinctive', 'instinctive'),
                       ('search-balanced', 'search_balanced'),
                       ('search-representative (waking_first)',
                        'search_representative_waking_first')):
        metrics = means[key]
        print(f"| {label} | {_fmt(metrics['w_eff'])} | "
              f"{_fmt(metrics['supra_exceedance_hours'])} | "
              f"{_fmt(metrics['reserve_score_end'], 2)} | "
              f"{_fmt(metrics['cpd_mean_hours'])} | "
              f"{_fmt(means['blocks'][key], 2)} |")

    print()
    print('## Per-scenario search budget and timing')
    print('| Scenario | evals | gate-passing | failed | seeds | frontier | '
          'search ms | kernel init ms | baseline sim ms |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for row in results:
        search = row['search']
        print(f"| {row['label']} | {search['evaluations']} | "
              f"{search['gate_passing_evaluations']} | "
              f"{search['failed_evaluations']} | {search['seed_count']} | "
              f"{search['frontier_size']} | {_fmt(search['search_ms'], 1)} | "
              f"{_fmt(search['kernel_init_ms'], 1)} | "
              f"{_fmt(row['baseline']['baseline_sim_ms'], 1)} |")
    print(f"| **mean** | {_fmt(means['evaluations'], 1)} | "
          f"{_fmt(means['gate_passing_evaluations'], 1)} | "
          f"{_fmt(means['failed_evaluations'], 1)} | - | - | "
          f"{_fmt(means['search_ms'], 1)} | {_fmt(means['kernel_init_ms'], 1)} | "
          f"{_fmt(means['baseline_sim_ms'], 1)} |")

    print()
    print('## Official evaluate_sleep_plan(..., enable_sleep_inertia=True) alignment')
    print(f"Alignment tolerance: {ALIGNMENT_TOLERANCE:.0e}; "
          f"all gate verdicts match: {_fmt(alignment_summary['all_gate_matches'])}")
    print('| Scenario | blocks | gate match | max W_eff err | max >340ms err | '
          'max Reserve err | max CPD err |')
    print('|---|---:|---|---:|---:|---:|---:|')
    for row in results:
        alignment = row['alignment']['representative']
        print(f"| {row['label']} | {row['search']['representative']['block_count']} | "
              f"{_fmt(alignment['gate_match'])} | "
              f"{alignment['w_eff']:.3e} | "
              f"{alignment['supra_exceedance_hours']:.3e} | "
              f"{alignment['reserve_score_end']:.3e} | "
              f"{alignment['cpd_mean_hours']:.3e} |")
    baseline_max = alignment_summary['baseline_max_errors']
    print(f"| baseline (all 6) | - | yes | {baseline_max['w_eff']:.3e} | "
          f"{baseline_max['supra_exceedance_hours']:.3e} | "
          f"{baseline_max['reserve_score_end']:.3e} | "
          f"{baseline_max['cpd_mean_hours']:.3e} |")

    if determinism is not None:
        print()
        print(f"Determinism check ({determinism['scenario_id']}): "
              f"identical={determinism['identical']} "
              f"evaluations={determinism['evaluations']} "
              f"frontier={determinism['frontier_size']} "
              f"operators={determinism['operator_evaluations']}")
    return summary


if __name__ == '__main__':
    main()
