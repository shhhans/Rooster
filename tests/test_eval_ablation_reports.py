"""Behavioral tests for the six report views (3 primary + 3 robustness).

Views are exercised on synthetic ``SampleRecord`` bundles for exact
boundaries (empty common subset, rank flips, zero-fragment arms) and on a
real one-scenario mock bundle for integration.
"""
import pytest

from rooster_eval.ablation.reports import (build_report, kendall_tau_b, render_markdown)
from rooster_eval.ablation.runner import SampleRecord, RunConfig, run_ablation

SCENARIO_A = 'eva-a-lhr-outbound-20261112T1300Z'

METRICS = {'w_eff': 30.0, 'd_bar_end': 0.1, 'supra_exceedance_hours': 5.0,
           'supra_auc_ms_hours': 120.0, 'pvt_mean_rt_ms': 300.0, 'pvt_p95_rt_ms': 350.0,
           'cpd_mean_hours': 0.5, 'reserve_score_end': 80.0, 'gate_passed': True}


def make_record(arm, sample, *, valid=True, w_eff=30.0, realized_w_eff=28.0, w144=32.0,
                scenario_id=SCENARIO_A, fragments=(), fallback=False):
    planned = dict(METRICS, w_eff=w_eff)
    realized = dict(METRICS, w_eff=realized_w_eff)
    tail = dict(METRICS, w_eff=w144)
    return SampleRecord(
        scenario_id=scenario_id, arm=arm, sample_index=sample,
        native_blocks=[{'id': 'x', 'start_utc': '2026-11-12T15:00:00Z',
                        'end_utc': '2026-11-12T23:00:00Z'}],
        native_valid=valid,
        failure_kind=None if valid else 'gate_failure',
        failure_reasons=[] if valid else ['duty_overlap'],
        used_fallback=fallback or not valid,
        evaluated_blocks=[], metrics_120=planned, realized_metrics_120=realized,
        tail_blocks=[], tail_failure_kind=None, report_144_gate_passed=True,
        metrics_144=tail, fragment_events=list(fragments),
        usage_totals=None, latency_totals_ms=None)


ARMS = ('instinctive', 'vanilla_llm', 'rooster_full')


def synthetic_bundle(records):
    return {'records': records,
            'trace_lines': [],
            'scenarios': [{'scenario_id': SCENARIO_A, 'reference_time_utc': '2026-11-12T13:00:00Z',
                           'route_family': 'HKG-LHR', 'frozen_moment': 'A',
                           'history_count': 9, 'history_gap_hours_before_t0': 1.0,
                           'duty_count': 2, 'tail_duty_count': 0,
                           'fallback_feasible': True, 'fallback_failure_kind': None,
                           'fallback_block_count': 5, 'tail_block_count': 1,
                           'tail_failure_kind': None}],
            'sensitivity': {SCENARIO_A: {'15': {'sol_trigger_minutes': 15.0, 'block_count': 5,
                                                'is_feasible': True, 'failure_kind': None,
                                                'failure_reasons': [], 'metrics': dict(METRICS)},
                                         '30': {'sol_trigger_minutes': 30.0, 'block_count': 5,
                                                'is_feasible': True, 'failure_kind': None,
                                                'failure_reasons': [], 'metrics': dict(METRICS)}}},
            'config': {'mode': 'mock', 'arms': list(ARMS), 'samples': 3, 'max_rounds': 3,
                       'model': None, 'fixture_dir': None, 'scenario_ids': None,
                       'tail_trigger_minutes': 30.0},
            'fingerprints': {'git_commit': 'test', 'git_dirty': False},
            'provider': 'mock', 'model': 'mock'}


def test_view_1_gate_raw_pass_rate_counts():
    records = [make_record('instinctive', 0), make_record('vanilla_llm', 0),
               make_record('vanilla_llm', 1, valid=False), make_record('vanilla_llm', 2),
               make_record('rooster_full', 0)]
    report = build_report(synthetic_bundle(records))
    view = report['views']['gate_raw_pass_rate']
    assert view['instinctive']['passed'] == 1 and view['instinctive']['total'] == 1
    assert view['vanilla_llm']['passed'] == 2 and view['vanilla_llm']['total'] == 3
    assert view['vanilla_llm']['pass_rate'] == pytest.approx(2 / 3)
    assert view['vanilla_llm']['failure_kinds'] == {'gate_failure': 1}
    assert view['vanilla_llm']['failure_reason_codes'] == {'duty_overlap': 1}


def test_view_2_same_denominator_with_fallback_and_sensitivity():
    records = [make_record('instinctive', index, w_eff=40.0) for index in range(3)]
    records += [make_record('vanilla_llm', 0, w_eff=30.0),
                make_record('vanilla_llm', 1, valid=False, w_eff=30.0, fallback=True),
                make_record('vanilla_llm', 2, w_eff=30.0)]
    records += [make_record('rooster_full', index, w_eff=35.0) for index in range(3)]
    report = build_report(synthetic_bundle(records))
    view = report['views']['full_suite_instinctive_fallback']
    assert all(row['denominator'] == 3 for row in view['arms'].values())
    assert view['arms']['vanilla_llm']['fallback_used'] == 1
    assert view['arms']['vanilla_llm']['metrics']['w_eff'] == pytest.approx(30.0)
    assert view['instinctive_sensitivity']['15']['metrics']['w_eff'] == pytest.approx(30.0)
    assert view['instinctive_sensitivity']['30']['metrics']['w_eff'] == pytest.approx(30.0)


def test_view_3_common_valid_subset_and_empty_graceful():
    records = [make_record('instinctive', 0, w_eff=40.0),
               make_record('vanilla_llm', 0, w_eff=30.0),
               make_record('rooster_full', 0, w_eff=35.0)]
    report = build_report(synthetic_bundle(records))
    subset = report['views']['common_valid_subset']
    assert subset['n'] == 1
    assert subset['arms']['rooster_full']['metrics']['w_eff'] == pytest.approx(35.0)

    empty = [make_record(arm, index, valid=False) for arm in ARMS for index in range(2)]
    report = build_report(synthetic_bundle(empty))
    subset = report['views']['common_valid_subset']
    assert subset['n'] == 0
    assert all(row['metrics']['w_eff'] is None for row in subset['arms'].values())


def test_view_4_realized_rank_consistency_detects_flip_and_agreement():
    # planned: instinctive > rooster_full > vanilla; realized flips vanilla to top
    records = [make_record('instinctive', 0, w_eff=40.0, realized_w_eff=35.0),
               make_record('vanilla_llm', 0, w_eff=30.0, realized_w_eff=45.0),
               make_record('rooster_full', 0, w_eff=35.0, realized_w_eff=40.0)]
    report = build_report(synthetic_bundle(records))
    consistency = report['views']['realized_sleep_sensitivity']['rank_consistency']
    assert consistency['total_scenarios'] == 1
    row = consistency['per_scenario'][SCENARIO_A]
    assert row['planned_ranking'] == ['instinctive', 'rooster_full', 'vanilla_llm']
    assert row['realized_ranking'] == ['vanilla_llm', 'rooster_full', 'instinctive']
    assert row['identical'] is False
    assert row['kendall_tau_b'] == pytest.approx(-1.0)

    agreeing = [make_record('instinctive', 0, w_eff=40.0, realized_w_eff=42.0),
                make_record('vanilla_llm', 0, w_eff=30.0, realized_w_eff=31.0),
                make_record('rooster_full', 0, w_eff=35.0, realized_w_eff=36.0)]
    report = build_report(synthetic_bundle(agreeing))
    consistency = report['views']['realized_sleep_sensitivity']['rank_consistency']
    assert consistency['per_scenario'][SCENARIO_A]['identical'] is True
    assert consistency['identical_scenarios'] == 1


def test_view_5_tail_extension_metrics_and_ranking():
    records = [make_record('instinctive', 0, w_eff=40.0, w144=45.0),
               make_record('vanilla_llm', 0, w_eff=30.0, w144=45.0),
               make_record('rooster_full', 0, w_eff=35.0, w144=45.0)]
    report = build_report(synthetic_bundle(records))
    view = report['views']['tail_extension_24h']
    assert all(row['metrics_144h']['w_eff'] == pytest.approx(45.0)
               for row in view['arms'].values())
    assert view['tail_by_scenario'][SCENARIO_A]['tail_block_count'] == 1
    # identical 144 h W_eff for every arm -> fully tied -> tau-b undefined (None),
    # and the derived rankings are identical
    row = view['rank_consistency']['per_scenario'][SCENARIO_A]
    assert row['planned_ranking'] == ['instinctive', 'rooster_full', 'vanilla_llm']
    assert row['realized_ranking'] == ['instinctive', 'rooster_full', 'vanilla_llm']
    assert row['kendall_tau_b'] is None
    assert row['identical'] is True


def test_view_6_fragment_counter_view():
    fragment = {'block_id': 'b1', 'start_utc': '2026-11-12T23:00:00Z',
                'end_utc': '2026-11-13T00:10:00Z', 'planned_hours': 1.1667,
                'next_duty_start_utc': '2026-11-13T00:15:00Z', 'gap_minutes': 5.0}
    records = [make_record('instinctive', 0),
               make_record('vanilla_llm', 0),
               make_record('vanilla_llm', 1, valid=False, fragments=[fragment]),
               make_record('rooster_full', 0)]
    report = build_report(synthetic_bundle(records))
    view = report['views']['duty_adjacent_short_main_sleep_fragments']
    assert view['arms']['vanilla_llm']['total_fragments'] == 1
    assert view['arms']['vanilla_llm']['samples_with_fragments'] == 1
    assert view['arms']['instinctive']['total_fragments'] == 0
    assert 'never a gate rule' in view['definition']


def test_kendall_tau_b_ties_and_singleton():
    assert kendall_tau_b([1.0], [2.0]) is None
    assert kendall_tau_b([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert kendall_tau_b([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    # one tie in x: tau-b with tie correction
    assert kendall_tau_b([1.0, 1.0, 2.0], [1.0, 2.0, 3.0]) == pytest.approx(0.8165, rel=1e-3)
    # full ties in y: zero denominator -> None
    assert kendall_tau_b([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) is None


def test_markdown_renders_all_six_views():
    fragment = {'block_id': 'b1', 'start_utc': '2026-11-12T23:00:00Z',
                'end_utc': '2026-11-13T00:10:00Z', 'planned_hours': 1.1667,
                'next_duty_start_utc': '2026-11-13T00:15:00Z', 'gap_minutes': 5.0}
    records = [make_record('instinctive', 0, w_eff=40.0),
               make_record('vanilla_llm', 0, w_eff=30.0),
               make_record('vanilla_llm', 1, valid=False, fragments=[fragment]),
               make_record('rooster_full', 0, w_eff=35.0)]
    markdown = render_markdown(build_report(synthetic_bundle(records)))
    for header in ('View 1', 'View 2', 'View 3', 'View 4', 'View 5', 'View 6',
                   'Common Valid Subset', 'Gate Raw Pass Rate', 'Realized-Sleep',
                   '24 h Tail Extension', 'Fragment Counter'):
        assert header in markdown, header
    assert 'instinctive@15min SOL' in markdown


def test_report_builds_from_real_mock_bundle(fast_ablation):
    """Issue #36 A1: the real mock bundle runs on fake physics -- the report
    schema/markdown contract is mechanical, not physiological."""
    bundle = run_ablation(RunConfig(mode='mock', samples=1, scenario_ids=(SCENARIO_A,)))
    report = build_report(bundle)
    assert report['schema_version'] == 'rooster-eval-ablation-report-v1'
    assert set(report['views']) == {
        'gate_raw_pass_rate', 'full_suite_instinctive_fallback', 'common_valid_subset',
        'realized_sleep_sensitivity', 'tail_extension_24h',
        'duty_adjacent_short_main_sleep_fragments'}
    markdown = render_markdown(report)
    assert markdown.startswith('# rooster_eval 3-Arm Offline Ablation Report')
