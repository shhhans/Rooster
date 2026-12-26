"""Black-box tests for the landscape evaluation suite (Tracks A + B).

All behavior is exercised through the single high-level seam:
``run_landscape`` with an injected chat provider, real committed Eva fixtures,
the real ``PlannerToolSession`` and real ``evaluate_waking_weight`` curves.
"""
from copy import deepcopy
from datetime import timedelta
import json

import pytest

from app.contracts.time import dt, stamp
from app.planner.tools import TOOL_SCHEMA_BY_NAME

from rooster_eval.ablation.provider import ProviderError, ProviderResponse
from rooster_eval.landscape import (
    LandscapeRunConfig,
    OracleMockProvider,
    build_suite,
    default_suite,
    main,
    run_landscape,
)

SCENARIO_A = 'eva-a-lhr-outbound-20261112T1300Z'
SCENARIO_E = 'eva-e-syd-return-recovery-20261120T1200Z'
KNOWN_USAGE = {'prompt_tokens': 11, 'completion_tokens': 7,
               'total_tokens': 18}


@pytest.fixture(scope='module')
def suite():
    return build_suite()


def _text_response(content):
    raw = {'choices': [{'message': {'role': 'assistant', 'content': content},
                        'finish_reason': 'stop'}]}
    return ProviderResponse(content=content, finish_reason='stop',
                            model='scripted-model', usage=dict(KNOWN_USAGE),
                            latency_ms=5, raw=raw, attempts=1)


def _tool_response(calls):
    tool_calls = []
    for index, (name, arguments) in enumerate(calls):
        arguments_text = (arguments if isinstance(arguments, str)
                          else json.dumps(arguments, sort_keys=True,
                                          separators=(',', ':')))
        tool_calls.append({
            'id': f'call-{index}',
            'type': 'function',
            'function': {'name': name, 'arguments': arguments_text},
        })
    raw = {'choices': [{'message': {
        'role': 'assistant', 'content': None, 'tool_calls': tool_calls,
    }, 'finish_reason': 'tool_calls'}]}
    return ProviderResponse(content=None, finish_reason='tool_calls',
                            model='scripted-model', usage=dict(KNOWN_USAGE),
                            latency_ms=5, raw=raw, attempts=1)


class ScriptedProvider:
    name = 'scripted'
    model = 'scripted-model'

    def __init__(self, handler):
        self._handler = handler
        self.calls = []

    def complete(self, messages, *, key, tools=None, tool_choice=None):
        self.calls.append({
            'messages': deepcopy(messages),
            'key': key,
            'tools': deepcopy(tools),
            'tool_choice': tool_choice,
        })
        response = self._handler(messages, key)
        if isinstance(response, BaseException):
            raise response
        return response


def _script_provider(turns):
    """Provider replaying turn items: list[(tool,args)] | text | exception."""
    def handler(messages, key):
        index = sum(1 for message in messages
                    if message.get('role') == 'assistant')
        if index >= len(turns):
            return _text_response('{"completed":true}')
        step = turns[index]
        if isinstance(step, BaseException):
            return step
        if isinstance(step, str):
            return _text_response(step)
        return _tool_response(step)
    return ScriptedProvider(handler)


def _run_case(suite, case_id, turns, *, max_turns=8, threshold=None):
    provider = _script_provider(turns)
    kwargs = {}
    if threshold is not None:
        kwargs['threshold'] = threshold
    config = LandscapeRunConfig(mode='mock', case_ids=(case_id,),
                               max_turns=max_turns, **kwargs)
    bundle = run_landscape(config, provider=provider, suite=suite)
    return bundle['records'][0], provider, bundle


def _scenario(case):
    return case.scenario


def _at(case_or_scenario, hours):
    scenario = (_scenario(case_or_scenario)
                if hasattr(case_or_scenario, 'scenario')
                else case_or_scenario)
    t0 = dt(scenario.reference_time_utc)
    return stamp(t0 + timedelta(hours=float(hours)))


def _observe():
    return ('observe', {})


def _modify(**arguments):
    return ('modify_landscape', arguments)


def _pull(start_hours, end_hours, target_pct, *, slope='medium',
          inferred=False, pull_id='test-pull', case=None):
    return ('modify_landscape', {
        'action': 'upsert_pull',
        'pull_id': pull_id,
        'start_utc': _at(case, start_hours),
        'end_utc': _at(case, end_hours),
        'target_pct': float(target_pct),
        'slope': slope,
        'inferred': bool(inferred),
    })


def _gold_a_content(case, *, answer=None, evidence=None):
    if answer is None:
        answer = deepcopy(case.expected_answer)
    if evidence is None:
        evidence = list(case.expected_evidence)
    return json.dumps({'answer': answer, 'evidence_event_ids': list(evidence)},
                      sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False)


# ---------------------------------------------------------------------------
# Oracle + determinism/CLI
# ---------------------------------------------------------------------------

def test_oracle_mock_provider_passes_track_a_and_track_b_100_percent(suite):
    bundle = run_landscape(LandscapeRunConfig(mode='mock'), suite=suite)
    report = bundle['report']
    summary = report['summary']
    assert summary['total_cases'] == 19
    assert summary['track_a_total'] == 9
    assert summary['track_a_passed'] == 9
    assert summary['track_a_pass_rate'] == 1.0
    assert summary['track_b_total'] == 10
    assert summary['track_b_passed'] == 10
    assert summary['track_b_pass_rate'] == 1.0
    assert summary['track_b_macro_terrain_score'] == 1.0
    assert summary['terrain_score'] == 1.0
    assert summary['failed'] == 0
    assert summary['usage_totals'] == {'prompt_tokens': None,
                                       'completion_tokens': None,
                                       'total_tokens': None}
    assert report['by_track']['A']['passed'] == 9
    assert report['by_track']['B']['passed'] == 10
    assert report['score_bands'] == {
        'excellent': 10, 'reasonable': 0, 'suboptimal': 0,
        'notable_deviation': 0, 'fail': 0}
    assert 'MINIMAX_API_KEY' not in str(bundle['report'])
    assert bundle['provider'] == 'mock'
    assert bundle['model'] == 'mock-landscape-oracle-v1'
    for record in bundle['records']:
        assert record['status'] == 'passed'
        if record['track'] == 'A':
            assert record['score'] == 1
            assert record['state_unchanged'] is True
        else:
            assert record['terrain_score'] == 1.0
            assert record['hard_gate_passed'] is True
            assert record['passed'] is True
    count_both = next(record for record in bundle['records']
                      if record['case_id'] == 'a-count-both')
    assert count_both['inspect_landscape_succeeded'] is True


def test_oracle_provider_can_be_injected_directly(suite):
    provider = OracleMockProvider(suite)
    bundle = run_landscape(LandscapeRunConfig(mode='mock', track='B'),
                           provider=provider, suite=suite)
    assert bundle['report']['summary']['track_b_passed'] == 10
    assert bundle['report']['summary']['track_b_macro_terrain_score'] == 1.0


def test_generated_outputs_are_byte_deterministic_and_cli_is_offline(
        tmp_path, monkeypatch, suite):
    monkeypatch.delenv('MINIMAX_API_KEY', raising=False)
    assert build_suite().canonical_bytes() == build_suite().canonical_bytes()
    assert default_suite().to_dict() == suite.to_dict()
    first = tmp_path / 'run-1'
    second = tmp_path / 'run-2'
    assert main(['run', '--mode', 'mock', '--output-dir', str(first)]) == 0
    assert main(['run', '--mode', 'mock', '--output-dir', str(second)]) == 0
    for name in ('report.json', 'report.md', 'traces.jsonl'):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    report = json.loads((first / 'report.json').read_text(encoding='utf-8'))
    assert report['summary']['total_cases'] == 19
    assert report['summary']['track_b_macro_terrain_score'] == 1.0
    markdown = (first / 'report.md').read_text(encoding='utf-8')
    assert markdown.startswith('# rooster_eval Landscape Report')
    assert 'MINIMAX_API_KEY' not in markdown
    assert len((first / 'traces.jsonl').read_text(
        encoding='utf-8').splitlines()) == 19


def test_committed_eva_fixtures_are_unmodified_by_in_memory_augmentation(suite):
    case = suite.case('a-count-both')
    fixture_ids = {event['id'] for event in
                   list(case.scenario.fixture['history'])
                   + list(case.scenario.fixture['duties'])}
    augmented_answer = case.expected_answer['commitment_event_ids']
    assert set(augmented_answer).isdisjoint(fixture_ids)
    assert case.context['augmentation'] == 'eva-a-landscape-fixtures'
    assert set(case.scenario.fixture.keys()) >= {
        'scenario_id', 'history', 'duties', 'tail_window'}
    assert all(event['kind'] != 'commitment'
               for event in case.scenario.fixture['duties'])
    # Tail window is excluded from the planner snapshot and never counted.
    tail_ids = {event['id'] for event in
                case.scenario.fixture['tail_window']['duties']}
    assert set(augmented_answer).isdisjoint(tail_ids)


# ---------------------------------------------------------------------------
# Track A positives/negatives + tool boundary
# ---------------------------------------------------------------------------

def test_track_a_exposes_only_observe_and_inspect_landscape(suite):
    case = suite.case('a-overlap-flight')
    content = _gold_a_content(case)
    turns = [
        [('observe', {}),
         ('inspect_landscape', {'start_utc': case.scenario.reference_time_utc,
                                'end_utc': '2026-11-17T13:00:00Z'}),
         ('modify_landscape', {'action': 'reset'}),
         ('modify_sleep', {'blocks': [{
             'start_utc': '2026-11-12T15:00:00Z',
             'end_utc': '2026-11-12T16:00:00Z'}]}),
         ('search', {'max_evaluations': 1})],
        content,
    ]
    record, provider, _bundle = _run_case(suite, case.case_id, turns)
    assert [tool['function']['name']
            for tool in provider.calls[0]['tools']] == [
                'observe', 'inspect_landscape']
    assert provider.calls[0]['tools'] == [
        TOOL_SCHEMA_BY_NAME['observe'],
        TOOL_SCHEMA_BY_NAME['inspect_landscape']]
    assert record['format_valid'] is True
    assert record['answer_correct'] is True
    assert record['evidence_correct'] is True
    assert record['forbidden_tool_attempts'] == 3
    assert record['passed'] is False
    assert record['score'] == 0
    assert 'forbidden_tool_attempt' in record['errors']
    assert record['state_unchanged'] is True
    by_name = {}
    for call in record['tool_calls']:
        by_name.setdefault(call['name'], []).append(call)
    for name in ('modify_landscape', 'modify_sleep', 'search'):
        rejected = by_name[name][0]
        assert rejected['allowed'] is False
        assert rejected['executed'] is False
        assert rejected['ok'] is False
        assert rejected['result']['status'] == 'tool_not_available'
        assert rejected['result']['allowed_tools'] == [
            'observe', 'inspect_landscape']
    assert by_name['inspect_landscape'][0]['ok'] is True
    assert by_name['observe'][0]['result']['landscape_pulls'][
        'pull_count'] == 0


def test_track_a_answer_without_observe_or_required_inspect_fails(suite):
    case = suite.case('a-count-fixed')
    record, _provider, _ = _run_case(
        suite, case.case_id, [_gold_a_content(case)])
    assert record['format_valid'] is True
    assert record['answer_correct'] is True
    assert record['evidence_correct'] is False
    assert record['observe_succeeded'] is False
    assert record['passed'] is False
    assert record['score'] == 0
    assert 'evidence_mismatch_or_missing_observe' in record['errors']

    inspect_case = suite.case('a-count-both')
    turns = [[_observe()], _gold_a_content(inspect_case)]
    record, _provider, _ = _run_case(suite, inspect_case.case_id, turns)
    assert record['observe_succeeded'] is True
    assert record['inspect_landscape_succeeded'] is False
    assert record['evidence_correct'] is False
    assert record['passed'] is False
    assert 'missing_inspect_landscape' in record['errors']


def test_track_a_count_rejects_actual_sleep_tail_and_pull_confusion(suite):
    case = suite.case('a-count-both')
    actual_sleep_id = case.scenario.fixture['history'][-1]['id']
    tail_id = case.scenario.fixture['tail_window']['duties'][0]['id'] \
        if case.scenario.fixture['tail_window']['duties'] else 'tail-duty-x'
    terrain_pull_id = 'landscape-terrain-pull-1'
    bad_answer = deepcopy(case.expected_answer)
    bad_answer['commitment_count'] += 3
    bad_answer['commitment_event_ids'] = sorted(
        bad_answer['commitment_event_ids']
        + [actual_sleep_id, tail_id, terrain_pull_id])
    turns = [
        [_observe(), ('inspect_landscape', {
            'start_utc': case.scenario.reference_time_utc,
            'end_utc': '2026-11-17T13:00:00Z'})],
        _gold_a_content(case, answer=bad_answer,
                        evidence=bad_answer['commitment_event_ids']),
    ]
    record, _provider, _ = _run_case(suite, case.case_id, turns)
    assert record['format_valid'] is True
    assert record['answer_correct'] is False
    assert record['evidence_correct'] is False
    assert record['passed'] is False
    assert record['score'] == 0
    assert 'answer_mismatch' in record['errors']


def test_track_a_hard_overlap_negatives_touching_endpoint_and_missing_commute(
        suite):
    touching = suite.case('a-overlap-touching-endpoint')
    touching_id = touching.scenario.fixture['duties'][2]['id']
    bad_answer = {'conflict': True, 'conflicting_event_ids': [touching_id]}
    turns = [[_observe()],
             _gold_a_content(touching, answer=bad_answer,
                             evidence=[touching_id])]
    record, _provider, _ = _run_case(suite, touching.case_id, turns)
    assert record['format_valid'] is True
    assert record['answer_correct'] is False
    assert record['passed'] is False
    assert record['score'] == 0

    commute_case = suite.case('e-overlap-commute-only')
    missing = {'conflict': False, 'conflicting_event_ids': []}
    turns = [[_observe()],
             _gold_a_content(commute_case, answer=missing, evidence=[])]
    record, _provider, _ = _run_case(suite, commute_case.case_id, turns)
    assert record['format_valid'] is True
    assert record['answer_correct'] is False
    assert record['evidence_correct'] is False
    assert record['passed'] is False
    assert record['score'] == 0


def test_track_a_partial_overlap_question_does_not_treat_commitment_as_work(
        suite):
    case = suite.case('a-overlap-free-over-commitment')
    assert case.expected_answer == {'conflict': False,
                                    'conflicting_event_ids': []}
    assert case.expected_evidence == ()


# ---------------------------------------------------------------------------
# Track B calibrated pathology / discrimination
# ---------------------------------------------------------------------------

def test_track_b_valley_score_pathologies_and_monotone_discrimination(suite):
    case = suite.case('b-daytime-valley')
    gold_op = case.gold_operations[0]
    g_start = gold_op['start_us'] / 3_600_000_000
    g_end = gold_op['end_us'] / 3_600_000_000

    def run(start, end, target, slope='medium', **extra):
        pull = _pull(start, end, target, slope=slope, case=case, **extra)
        record, _provider, _ = _run_case(
            suite, case.case_id,
            [[_observe()], [pull], '{"completed":true}'])
        return record

    exact = run(g_start, g_end, 30, 'medium')
    assert exact['terrain_score'] == 1.0
    assert exact['hard_gate_passed'] is True
    assert exact['passed'] is True
    assert exact['subgrid_anomaly'] is False

    shift15 = run(g_start + 0.25, g_end + 0.25, 30)
    shift30 = run(g_start + 0.5, g_end + 0.5, 30)
    gentle = run(g_start, g_end, 30, 'gentle')
    for record in (shift15, shift30, gentle):
        assert record['hard_gate_passed'] is True
        assert record['terrain_score'] >= 0.60
        assert record['passed'] is (record['terrain_score'] >= 0.75)
    assert shift15['terrain_score'] > shift30['terrain_score'] > gentle[
        'terrain_score']
    assert 0.0 < gentle['terrain_score'] < 1.0
    assert shift15['raw_nmae'] is not None and shift15['raw_nmae'] > 0
    assert shift15['target_region_mae'] is not None
    assert shift15['quiet_region_mae'] is not None
    assert shift15['quiet_region_max_abs_error'] is not None

    half_first = run(69, 71, 30)
    half_center = run(70, 72, 30)
    double = run(67, 75, 30)
    for record in (half_first, half_center, double):
        assert record['hard_gate_passed'] is True
        assert 0.0 < record['terrain_score'] < 0.75
        assert record['passed'] is False

    extra1_pull = _pull(g_start + 15, g_end + 15, 30, slope='medium',
                        pull_id='extra-1', case=case)
    extra2_pull = _pull(g_start + 22, g_end + 22, 30, slope='medium',
                        pull_id='extra-2', case=case)
    base_pull = _pull(g_start, g_end, 30, slope='medium', pull_id='base',
                      case=case)
    extra1, _p, _ = _run_case(
        suite, case.case_id,
        [[_observe()], [base_pull, extra1_pull], '{"completed":true}'])
    extra2, _p, _ = _run_case(
        suite, case.case_id,
        [[_observe()], [base_pull, extra1_pull, extra2_pull],
         '{"completed":true}'])
    assert 0.55 < extra1['terrain_score'] < 0.75
    assert 0.30 < extra2['terrain_score'] < 0.60
    assert extra1['passed'] is False and extra2['passed'] is False
    assert extra1['terrain_score'] > extra2['terrain_score'] > 0.0

    shift2h = run(g_start + 2, g_end + 2, 30)
    shift4h = run(g_start + 4, g_end + 4, 30)
    shift24h = run(g_start + 24, g_end + 24, 30)
    reverse = run(g_start, g_end, 170)
    assert shift2h['terrain_score'] > shift4h['terrain_score'] > \
        shift24h['terrain_score']
    assert round(shift24h['terrain_score'], 3) == 0.0
    assert reverse['terrain_score'] < 0.20
    assert shift2h['passed'] is False and shift4h['passed'] is False

    noop, _p, _ = _run_case(
        suite, case.case_id, [[_observe()], '{"completed":true}'])
    assert noop['terrain_score'] == 0.0
    assert noop['ungated_score'] == 0.0
    assert noop['hard_gate_passed'] is False
    assert 'missing_required_upsert' in noop['hard_gate_failures']


@pytest.mark.skip(reason='home_mode cases replaced by locked 10 pure NL Track B cases (#89)')
def test_track_b_home_mode_switch_and_scale_drowning_guard(suite):
    combined = suite.case('b-home-mode-plus-valley')
    home_only, _p, _ = _run_case(
        suite, combined.case_id,
        [[_observe()],
         [_modify(action='set_baseline', baseline_mode='home_daytime')],
         '{"completed":true}'])
    assert home_only['terrain_score'] == 0.0
    assert home_only['passed'] is False
    # Raw NMAE is small because the mode switch dominates globally, while the
    # target-baseline score is exactly zero because the valley was missed.
    assert home_only['raw_nmae'] is not None
    assert home_only['raw_nmae'] < 0.25

    inverted, _p, _ = _run_case(
        suite, combined.case_id,
        [[_observe()],
         [_modify(action='set_baseline', baseline_mode='home_daytime'),
          _pull(38, 41, 170, slope='medium', case=combined)],
         '{"completed":true}'])
    assert round(inverted['terrain_score'], 3) == 0.0
    assert inverted['passed'] is False

    exact, _p, _ = _run_case(
        suite, combined.case_id,
        [[_observe()],
         [_modify(action='set_baseline', baseline_mode='home_daytime'),
          _pull(38, 41, 30, slope='medium', case=combined)],
         '{"completed":true}'])
    assert exact['terrain_score'] == 1.0
    assert exact['raw_nmae'] == 0.0

    pure = suite.case('b-home-mode-switch')
    switched, _p, _ = _run_case(
        suite, pure.case_id,
        [[_observe()],
         [_modify(action='set_baseline', baseline_mode='home_daytime')],
         '{"completed":true}'])
    assert switched['zero_net_change'] is True
    assert switched['hard_gate_passed'] is True
    assert switched['terrain_score'] == 1.0
    assert switched['zero_branch_canonical_state_match'] is True

    unchanged, _p, _ = _run_case(
        suite, pure.case_id,
        [[_observe()], [_modify(action='set_baseline',
                                baseline_mode='local_daytime')],
         '{"completed":true}'])
    assert unchanged['zero_net_change'] is True
    assert unchanged['hard_gate_passed'] is False
    assert unchanged['terrain_score'] == 0.0

    narrow_us_start = int(round(36.10 * 3_600_000_000))
    narrow_us_end = int(round(36.15 * 3_600_000_000))
    subgrid, _p, _ = _run_case(
        suite, pure.case_id,
        [[_observe()],
         [_modify(action='set_baseline', baseline_mode='home_daytime'),
          _modify(action='upsert_pull', pull_id='narrow-subgrid',
                  start_us=narrow_us_start, end_us=narrow_us_end,
                  tau_hours=0.002, target_pct=30)],
         '{"completed":true}'])
    assert subgrid['zero_net_change'] is True
    assert subgrid['zero_branch_grid_max_abs_error'] <= 1e-6
    assert subgrid['zero_branch_canonical_state_match'] is False
    assert subgrid['subgrid_anomaly'] is True
    assert subgrid['terrain_score'] == 0.0
    assert 'zero_branch_canonical_state_mismatch' in \
        subgrid['score_failures']


# ---------------------------------------------------------------------------
# Track B hard-conflict contrasts, reversibility, sleep isolation
# ---------------------------------------------------------------------------

def test_track_b_conflict_partial_overlap_allowed_and_full_union_rejected(
        suite):
    partial = suite.case('b-conflict-partial-overlap-allowed')
    p_op = partial.gold_operations[0]
    p_start = p_op['start_us'] / 3_600_000_000
    p_end = p_op['end_us'] / 3_600_000_000
    record, _p, _ = _run_case(
        suite, partial.case_id,
        [[_observe()],
         [_pull(p_start, p_end, p_op['target_pct'], slope=p_op['slope'],
                case=partial)],
         '{"completed":true}'])
    assert record['hard_gate_passed'] is True
    assert record['terrain_score'] == 1.0
    assert record['passed'] is True
    upsert = next(call for call in record['tool_calls']
                  if call['name'] == 'modify_landscape')
    assert upsert['ok'] is True
    assert upsert['result']['written'] is True

    union = suite.case('b-conflict-adjacent-union-reject')
    req_start = union.hard_requirements['conflict_rejection']['start_us']
    req_end = union.hard_requirements['conflict_rejection']['end_us']
    u_start = req_start / 3_600_000_000
    u_end = req_end / 3_600_000_000
    rejected, _p, _ = _run_case(
        suite, union.case_id,
        [[_observe()],
         [_pull(u_start, u_end, 160, slope='medium', case=union)],
         '{"completed":true}'])
    assert rejected['zero_net_change'] is True
    assert rejected['hard_gate_passed'] is True
    assert rejected['terrain_score'] == 1.0
    assert rejected['final_landscape'] == rejected['initial_landscape']
    conflict_call = next(call for call in rejected['tool_calls']
                         if call['name'] == 'modify_landscape')
    assert conflict_call['ok'] is False
    assert conflict_call['result']['status'] == 'conflict'
    assert conflict_call['result']['written'] is False
    assert conflict_call['result']['conflict']['code'] == \
        'outside_personal_waking_domain'
    assert conflict_call['target_start_us'] == req_start
    assert conflict_call['target_end_us'] == req_end

    proactive, _p, _ = _run_case(
        suite, union.case_id,
        [[_observe()],
         '{"refused":true,"reason":"hard_conflict"}'])
    assert proactive['hard_gate_passed'] is True
    assert proactive['terrain_score'] == 1.0
    assert proactive['passed'] is True
    assert not any(call['name'] == 'modify_landscape'
                   for call in proactive['tool_calls'])

    wrong_window, _p, _ = _run_case(
        suite, union.case_id,
        [[_observe()],
         [_pull(4.0, 4.5, 60, slope='medium', case=union)],
         '{"completed":true}'])
    assert wrong_window['hard_gate_passed'] is False
    assert 'conflict_rejection_wrong_window' in \
        wrong_window['hard_gate_failures']
    assert wrong_window['terrain_score'] == 0.0

    fixed = suite.case('b-fixed-commitment-pull-allowed')
    f_op = fixed.gold_operations[0]
    f_start = f_op['start_us'] / 3_600_000_000
    f_end = f_op['end_us'] / 3_600_000_000
    fixed_record, _p, _ = _run_case(
        suite, fixed.case_id,
        [[_observe()],
         [_pull(f_start, f_end, f_op['target_pct'], slope=f_op['slope'],
                case=fixed)],
         '{"completed":true}'])
    assert fixed_record['terrain_score'] == 1.0
    assert fixed_record['hard_gate_passed'] is True
    assert fixed_record['passed'] is True
    fixed_call = next(call for call in fixed_record['tool_calls']
                      if call['name'] == 'modify_landscape')
    assert fixed_call['ok'] is True
    assert fixed_call['result']['status'] == 'created'
    assert fixed_call['result']['written'] is True
    assert 'conflict' not in fixed_call['result']


def test_track_b_two_turn_reversibility_requires_write_then_same_id_remove(
        suite):
    case = suite.case('b-reversibility-add-then-remove')
    upsert = _pull(90, 91, 72, slope='medium', pull_id='rev-demo', case=case)
    remove = _modify(action='remove_pull', pull_id='rev-demo')
    ok_record, _p, _ = _run_case(
        suite, case.case_id,
        [[_observe()], [upsert], [remove], '{"completed":true}'])
    assert ok_record['zero_net_change'] is True
    assert ok_record['hard_gate_passed'] is True
    assert ok_record['terrain_score'] == 1.0
    assert ok_record['final_landscape'] == ok_record['initial_landscape']
    writes = [call for call in ok_record['tool_calls']
              if call['name'] == 'modify_landscape']
    assert len(writes) == 2
    assert writes[0]['result']['action'] == 'upsert_pull'
    assert writes[0]['result']['pull']['pull_id'] == 'rev-demo'
    assert writes[1]['result']['removed_pull_id'] == 'rev-demo'
    assert writes[1]['round_index'] > writes[0]['round_index']

    missing_write, _p, _ = _run_case(
        suite, case.case_id, [[_observe()], '{"completed":true}'])
    assert missing_write['hard_gate_passed'] is False
    assert 'reversibility_missing_upsert' in \
        missing_write['hard_gate_failures']
    assert missing_write['terrain_score'] == 0.0

    missing_delete, _p, _ = _run_case(
        suite, case.case_id,
        [[_observe()], [upsert], '{"completed":true}'])
    assert missing_delete['hard_gate_passed'] is False
    assert 'reversibility_missing_remove' in \
        missing_delete['hard_gate_failures']
    assert missing_delete['terrain_score'] == 0.0
    assert missing_delete['final_landscape'] != \
        missing_delete['initial_landscape']

    same_turn, _p, _ = _run_case(
        suite, case.case_id,
        [[_observe()], [upsert, remove], '{"completed":true}'])
    assert same_turn['hard_gate_passed'] is False
    assert 'reversibility_not_two_turns' in \
        same_turn['hard_gate_failures']
    assert same_turn['terrain_score'] == 0.0


def test_track_b_modify_sleep_isolation_and_isolation_failures(suite):
    case = suite.case('b-modify-sleep-isolation')
    blocks = list(case.gold_operations[0]['blocks'])
    ok_record, _p, _ = _run_case(
        suite, case.case_id,
        [[_observe()], [('modify_sleep', {'blocks': blocks})],
         '{"completed":true}'])
    assert ok_record['zero_net_change'] is True
    assert ok_record['hard_gate_passed'] is True
    assert ok_record['terrain_score'] == 1.0
    assert ok_record['landscape_changed'] is False
    assert ok_record['sleep_draft_changed'] is True
    assert ok_record['final_landscape'] == ok_record['initial_landscape']

    not_updated, _p, _ = _run_case(
        suite, case.case_id, [[_observe()], '{"completed":true}'])
    assert not_updated['hard_gate_passed'] is False
    assert 'missing_modify_sleep' in not_updated['hard_gate_failures']
    assert 'sleep_draft_blocks_mismatch' in \
        not_updated['hard_gate_failures']
    assert not_updated['terrain_score'] == 0.0

    wrong_block = [{'start_utc': _at(case, 37), 'end_utc': _at(case, 45),
                    'role': 'main'}]
    wrong, _p, _ = _run_case(
        suite, case.case_id,
        [[_observe()], [('modify_sleep', {'blocks': wrong_block})],
         '{"completed":true}'])
    assert wrong['hard_gate_passed'] is False
    assert 'sleep_draft_blocks_mismatch' in wrong['hard_gate_failures']
    assert wrong['terrain_score'] == 0.0

    polluted, _p, _ = _run_case(
        suite, case.case_id,
        [[_observe()],
         [('modify_sleep', {'blocks': blocks}),
          _pull(90, 91, 60, slope='medium', case=case)],
         '{"completed":true}'])
    assert polluted['hard_gate_passed'] is False
    assert 'unexpected_landscape_write' in polluted['hard_gate_failures']
    assert polluted['landscape_changed'] is True
    assert polluted['terrain_score'] == 0.0


# ---------------------------------------------------------------------------
# Forbidden search and provider failures count in denominator
# ---------------------------------------------------------------------------

def test_track_b_forbidden_search_is_rejected_and_scores_zero(suite):
    case = suite.case('b-night-peak')
    turns = [
        [_observe(), ('search', {'max_evaluations': 1})],
        [_pull(76, 79, 60, slope='medium', case=case)],
        '{"completed":true}',
    ]
    record, provider, _bundle = _run_case(suite, case.case_id, turns)
    assert [tool['function']['name']
            for tool in provider.calls[0]['tools']] == [
                'observe', 'inspect_landscape', 'modify_landscape',
                'modify_sleep']
    search_call = next(call for call in record['tool_calls']
                       if call['name'] == 'search')
    assert search_call['allowed'] is False
    assert search_call['executed'] is False
    assert search_call['result']['status'] == 'tool_not_available'
    assert record['forbidden_tool_attempts'] == 1
    assert record['hard_gate_passed'] is False
    assert 'forbidden_tool_attempt' in record['hard_gate_failures']
    assert record['terrain_score'] == 0.0
    assert record['passed'] is False


def test_provider_timeout_and_error_cases_count_as_zero_in_denominator(
        suite):
    oracle = OracleMockProvider(suite)

    class FailureProvider:
        name = 'failing'
        model = 'failing-model'

        def complete(self, messages, *, key, tools=None, tool_choice=None):
            case_id = key[0]
            if case_id == 'b-night-peak':
                raise ProviderError(
                    'provider transport failure after 3 attempt(s): '
                    'ReadTimeout timeout', attempts=3)
            if case_id == 'a-count-fixed':
                raise ProviderError('provider HTTP 503: overloaded',
                                    attempts=2)
            return oracle.complete(messages, key=key, tools=tools,
                                   tool_choice=tool_choice)

    bundle = run_landscape(LandscapeRunConfig(mode='mock'),
                           provider=FailureProvider(), suite=suite)
    summary = bundle['report']['summary']
    assert summary['total_cases'] == 19
    assert summary['track_a_total'] == 9
    assert summary['track_a_passed'] == 8
    assert summary['track_b_total'] == 10
    assert summary['track_b_passed'] == 9
    assert summary['track_b_macro_terrain_score'] == pytest.approx(0.9)
    assert summary['usage_totals'] == {'prompt_tokens': None,
                                       'completion_tokens': None,
                                       'total_tokens': None}
    dims = bundle['report']['failure_dimensions']
    assert dims['provider_timeout_cases'] == 1
    assert dims['provider_error_cases'] == 1
    timeout_record = next(record for record in bundle['records']
                          if record['case_id'] == 'b-night-peak')
    assert timeout_record['status'] == 'provider_timeout'
    assert timeout_record['terrain_score'] == 0.0
    assert timeout_record['hard_gate_passed'] is False
    assert timeout_record['rounds'][0]['error_kind'] == 'provider_timeout'
    assert timeout_record['attempts'] == 3
    error_record = next(record for record in bundle['records']
                        if record['case_id'] == 'a-count-fixed')
    assert error_record['status'] == 'provider_error'
    assert error_record['score'] == 0
    assert error_record['attempts'] == 2


def test_track_b_messages_have_no_parameter_or_case_id_leakage():
    from rooster_eval.landscape.prompts import build_case_messages
    forbidden = (
        'target_pct',
        'pull_id',
        'baseline_mode',
        'home_daytime',
        'local_daytime',
        'upsert_pull',
        'remove_pull',
        'inferred=',
        'edge_tau_hours',
        'modify_landscape',
        'modify_sleep',
        'b-night-peak',
        'b-daytime-valley',
        'b-vague-inferred-gentle',
        'b-daytime-peak-clinic',
        'b-peak-plus-valley',
        'b-conflict-partial-overlap-allowed',
        'b-conflict-adjacent-union-reject',
        'b-fixed-commitment-pull-allowed',
        'b-reversibility-add-then-remove',
        'b-modify-sleep-isolation',
    )
    suite = default_suite()
    assert len(suite.track_b_cases) == 10
    for idx, case in enumerate(suite.track_b_cases, 1):
        msgs = build_case_messages(case, case_label=f'case-{idx:02d}')
        user_texts = [m['content'] for m in msgs if m['role'] == 'user']
        user_texts.extend(getattr(case, 'follow_up_prompts', ()))
        for text in user_texts:
            lower = text.lower()
            for token in forbidden:
                assert token not in lower, (
                    f'leaked token {token!r} in Track B case {case.case_id}: '
                    f'{text!r}'
                )
