"""Behavioral tests for the ablation runner: sampling, fallback, traces, views' inputs."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from rooster_eval.ablation.arms import ArmRegistry
from rooster_eval.ablation.fixtures import Scenario, load_scenario
from rooster_eval.ablation.runner import (RunConfig, SampleRecord, count_duty_adjacent_fragments,
                                          metrics_summary, run_ablation)
from rooster_eval.ablation.provider import MockLLMProvider

SCENARIO_A = 'eva-a-lhr-outbound-20261112T1300Z'
UTC = timezone.utc

pytestmark = pytest.mark.usefixtures('fast_ablation')


@pytest.fixture(scope='module')
def one_scenario_bundle(fast_ablation_module):
    return run_ablation(RunConfig(mode='mock', samples=2, scenario_ids=(SCENARIO_A,)))


def test_denominators_identical_across_arms(one_scenario_bundle):
    records = one_scenario_bundle['records']
    per_arm = {}
    for record in records:
        per_arm.setdefault(record.arm, []).append(record)
    assert {arm: len(rows) for arm, rows in per_arm.items()} == {
        'instinctive': 2, 'vanilla_llm': 2, 'rooster_full': 2}


def test_fallback_replaces_only_gate_failures(one_scenario_bundle):
    scenario = load_scenario(f'rooster_eval/scenarios/{SCENARIO_A}.json')
    instinctive_blocks = None
    for record in one_scenario_bundle['records']:
        if record.arm == 'instinctive':
            instinctive_blocks = record.evaluated_blocks
    assert instinctive_blocks
    for record in one_scenario_bundle['records']:
        if record.native_valid:
            assert not record.used_fallback
            assert record.evaluated_blocks == record.native_blocks
        else:
            assert record.used_fallback
            assert record.failure_kind == 'gate_failure'
            assert 'duty_overlap' in record.failure_reasons
            assert record.evaluated_blocks == instinctive_blocks


def test_instinctive_arm_replicated_across_samples(one_scenario_bundle):
    rows = [record for record in one_scenario_bundle['records']
            if record.arm == 'instinctive']
    assert len(rows) == 2
    assert rows[0].evaluated_blocks == rows[1].evaluated_blocks
    assert rows[0].metrics_120 == rows[1].metrics_120


def test_every_record_carries_all_three_evaluation_views(one_scenario_bundle):
    for record in one_scenario_bundle['records']:
        assert record.metrics_120['w_eff'] is not None
        assert record.realized_metrics_120 is not None
        assert record.realized_metrics_120['w_eff'] is not None
        assert record.metrics_144 is not None
        assert record.report_144_gate_passed is not None


def test_trace_line_completeness(one_scenario_bundle):
    lines = one_scenario_bundle['trace_lines']
    assert len(lines) == 6
    for line in lines:
        assert line['schema_version'] == 'rooster-eval-trace-v1'
        assert line['harness_version']
        run = line['run']
        assert run['mode'] == 'mock'
        assert run['fingerprints']['fixture_sha256'][line['scenario_id']]
        assert 'git_commit' in run['fingerprints']
        assert line['reference_time_utc']
        for round_record in line['rounds']:
            assert 'usage' in round_record and 'latency_ms' in round_record
        assert 'native_blocks' in line['final']
        assert line['evaluation_120h_metrics']['gate_passed'] is not None
        # full Layer 2 outputs preserved in the trace
        assert line['evaluation_120h']['recovery_curve']['d_bar']
        assert line['evaluation_120h']['validity_gate']['criteria']
        assert line['evaluation_144h']['horizon_hours'] == 144.0
        assert line['realized_120h']['waking_quality']['w_eff'] is not None


def test_trace_records_provider_rounds_and_planner_generator(one_scenario_bundle):
    lines = one_scenario_bundle['trace_lines']
    vanilla = [line for line in lines if line['arm'] == 'vanilla_llm'][0]
    assert vanilla['rounds'][0]['messages'][0]['role'] == 'system'
    assert 'sleep_blocks' in vanilla['rounds'][0]['messages'][1]['content']
    rooster = [line for line in lines if line['arm'] == 'rooster_full'][0]
    assert len(rooster['rounds']) == 1
    assert rooster['rounds'][0]['kind'] == 'generator'
    assert rooster['rounds'][0]['tool_calls'][0]['name'] == 'plan_sleep_schedules'
    tool_result = rooster['rounds'][0]['tool_calls'][0]['result']
    assert tool_result['policy'] == 'balanced' and tool_result['balanced_found'] is True
    assert rooster['final']['native_valid'] is True
    assert rooster['final']['used_fallback'] is False
    assert rooster['rounds'][0]['parsed_blocks'] == rooster['final']['native_blocks']
    instinctive = [line for line in lines if line['arm'] == 'instinctive'][0]
    assert instinctive['rounds'][0]['kind'] == 'generator'


def test_unknown_arm_fails_fast(tmp_path):
    with pytest.raises(KeyError, match='unknown planner arm'):
        run_ablation(RunConfig(mode='mock', samples=1, scenario_ids=(SCENARIO_A,),
                               arms=('nope',), registry=ArmRegistry()))


# ---------------------------------------------------------------------------
# Multi-round usage aggregation (unknown-preserved contract)
# ---------------------------------------------------------------------------

def _usage_row(usage, latency=None):
    return {'usage': usage, 'latency_ms': latency}


@pytest.mark.parametrize('usages,expected', [
    ([None, {'prompt_tokens': 100, 'completion_tokens': 10, 'total_tokens': 110}],
     {'prompt_tokens': None, 'completion_tokens': None, 'total_tokens': None}),
    ([{'prompt_tokens': 100, 'completion_tokens': 10, 'total_tokens': 110}, None],
     {'prompt_tokens': None, 'completion_tokens': None, 'total_tokens': None}),
    ([{'prompt_tokens': 100, 'completion_tokens': 10, 'total_tokens': 110},
      {'prompt_tokens': 50, 'completion_tokens': 5, 'total_tokens': 55}],
     {'prompt_tokens': 150, 'completion_tokens': 15, 'total_tokens': 165}),
    # missing FIELD (not whole dict) poisons only that field
    ([{'prompt_tokens': 100, 'completion_tokens': None, 'total_tokens': 110},
      {'prompt_tokens': 50, 'completion_tokens': 5, 'total_tokens': 55}],
     {'prompt_tokens': 150, 'completion_tokens': None, 'total_tokens': 165}),
])
def test_totals_preserve_unknown_usage_fields(usages, expected):
    from rooster_eval.ablation.runner import _totals
    totals, latency = _totals([_usage_row(usage, 7) for usage in usages])
    assert totals == expected                      # never crashes, never fabricates 0
    assert latency == 14


def test_totals_all_unknown_and_empty():
    from rooster_eval.ablation.runner import _totals
    totals, latency = _totals([_usage_row(None), _usage_row(None)])
    assert totals is None and latency is None
    assert _totals([]) == (None, None)
    # all-None usage dicts still count as "usage seen" but every field unknown
    totals, _ = _totals([_usage_row({'prompt_tokens': None, 'completion_tokens': None,
                                     'total_tokens': None})])
    assert totals == {'prompt_tokens': None, 'completion_tokens': None,
                      'total_tokens': None}


# ---------------------------------------------------------------------------
# rooster_full deterministic planner failure / fallback honesty
# ---------------------------------------------------------------------------

def test_rooster_full_planner_empty_frontier_falls_back_honestly(monkeypatch):
    import rooster_eval.ablation.arms as arms_module
    from app.planner import PlannerResult, PlannerStats

    def empty_planner(snapshot, *, reference_time_utc, horizon_hours=120.0, **_kwargs):
        return PlannerResult(
            reference_time_utc=reference_time_utc, horizon_hours=float(horizon_hours),
            candidates=(), balanced=None, waking_first=None, recovery_first=None,
            habit_aligned=None,
            stats=PlannerStats(
                free_window_count=0, stage1_expanded_count=0, stage1_terminal_count=0,
                refinement_proposals=0, refinement_accepted=0,
                refined_candidate_count=0, deduplicated_candidates=0,
                evaluated_candidates=0, stage3_truncated_count=0,
                invalid_candidates=0, valid_candidates=0, frontier_size=0,
                beam_width=6, scan_step_minutes=30.0, refine_top_k=3,
                refine_rounds=2, max_evaluated_candidates=8),
            metadata={})

    monkeypatch.setattr(arms_module, 'plan_sleep_schedules', empty_planner)
    bundle = run_ablation(RunConfig(mode='mock', samples=1,
                                    arms=('rooster_full',), scenario_ids=(SCENARIO_A,)))
    record = bundle['records'][0]
    assert record.native_valid is False
    assert record.failure_kind == 'no_valid_sleep_placement'
    assert record.used_fallback is True
    assert record.evaluated_blocks
    trace_line = json.loads(json.dumps(bundle['trace_lines'][0]))
    assert trace_line['final']['failure_kind'] == 'no_valid_sleep_placement'
    assert trace_line['final']['native_blocks'] == []
    assert trace_line['evaluation_120h']['recovery_curve']['d_bar']


def test_runner_rejects_unknown_mode():
    with pytest.raises(ValueError, match='mode'):
        run_ablation(RunConfig(mode='offline', samples=1, scenario_ids=(SCENARIO_A,)))


# ---------------------------------------------------------------------------
# Duty-adjacent short main-sleep fragment counter (Issue #24, diagnostic only)
# ---------------------------------------------------------------------------

def _duty(start_iso, end_iso, kind='flight'):
    return {'id': 'd1', 'kind': kind, 'start_utc': start_iso, 'end_utc': end_iso}


def _block(start_iso, end_iso, block_id='b1'):
    return {'id': block_id, 'start_utc': start_iso, 'end_utc': end_iso, 'role': 'main'}


def test_fragment_counter_counts_short_duty_adjacent_main_sleep():
    duty = _duty('2026-11-13T00:15:00Z', '2026-11-13T06:50:00Z')
    block = _block('2026-11-12T23:00:00Z', '2026-11-13T00:10:00Z')   # 1.1667 h, 5 min gap
    fragments = count_duty_adjacent_fragments([block], [duty])
    assert len(fragments) == 1
    assert fragments[0]['gap_minutes'] == pytest.approx(5.0)
    assert fragments[0]['next_duty_start_utc'] == '2026-11-13T00:15:00Z'


@pytest.mark.parametrize('start,end,gap_ok', [
    ('2026-11-12T23:00:00Z', '2026-11-12T23:59:00Z', False),   # 0.983 h < 1.0
    ('2026-11-12T23:06:00Z', '2026-11-13T00:06:00Z', True),    # exactly 1.0 h, 9 min gap
    ('2026-11-12T22:38:00Z', '2026-11-13T00:08:00Z', True),    # exactly 1.7 h, 7 min gap
    ('2026-11-12T22:20:00Z', '2026-11-13T00:10:00Z', False),   # 1.833 h > 1.7
    ('2026-11-12T23:00:00Z', '2026-11-12T23:55:00Z', False),   # gap 20 min
])
def test_fragment_counter_boundaries(start, end, gap_ok):
    duty = _duty('2026-11-13T00:15:00Z', '2026-11-13T06:50:00Z')
    block = _block(start, end)
    fragments = count_duty_adjacent_fragments([block], [duty])
    assert (len(fragments) == 1) is gap_ok


def test_fragment_counter_ignores_wake_after_duty_start_and_absent_duty():
    duty = _duty('2026-11-13T00:15:00Z', '2026-11-13T06:50:00Z')
    overlapping = _block('2026-11-12T23:30:00Z', '2026-11-13T00:45:00Z')   # 1.25 h, wake after duty start
    assert count_duty_adjacent_fragments([overlapping], [duty]) == []
    short = _block('2026-11-12T23:00:00Z', '2026-11-13T00:10:00Z')
    assert count_duty_adjacent_fragments([short], []) == []


def test_fragment_counter_treats_commute_as_work_adjacent_duty():
    commute = _duty('2026-11-13T00:15:00Z', '2026-11-13T03:00:00Z', kind='commute')
    block = _block('2026-11-12T23:00:00Z', '2026-11-13T00:10:00Z')   # 1.1667 h, 5 min gap
    fragments = count_duty_adjacent_fragments([block], [commute])
    assert len(fragments) == 1
    assert fragments[0]['next_duty_start_utc'] == '2026-11-13T00:15:00Z'


def test_fragment_counter_is_diagnostic_only_on_gate_failing_plans():
    duty = _duty('2026-11-13T00:15:00Z', '2026-11-13T06:50:00Z')
    # a duty-overlapping fragment still reports its fragment occurrence
    block = _block('2026-11-12T23:00:00Z', '2026-11-13T00:10:00Z')
    bad = _block('2026-11-12T23:30:00Z', '2026-11-13T00:20:00Z', block_id='b2')  # overlaps duty
    fragments = count_duty_adjacent_fragments([block, bad], [duty])
    assert [fragment['block_id'] for fragment in fragments] == ['b1']


def test_metrics_summary_fields(one_scenario_bundle):
    record = one_scenario_bundle['records'][0]
    for key in ('w_eff', 'd_bar_end', 'supra_exceedance_hours', 'supra_auc_ms_hours',
                'pvt_mean_rt_ms', 'pvt_p95_rt_ms', 'cpd_mean_hours', 'reserve_score_end'):
        assert key in record.metrics_120
