"""Black-box tests for the understanding v2 suite (Eva A-F x T1-T7).

All behavior is exercised through the single high-level seam: the runner
(``run_understanding``) with an injected chat provider, real committed Eva
scenario fixtures and the real read-only ``PlannerToolSession.observe`` tool.
"""
from copy import deepcopy

import pytest

from app.contracts.time import dt, stamp
from app.planner.tools import TOOL_SCHEMA_BY_NAME

from rooster_eval.ablation.fixtures import load_scenarios
from rooster_eval.ablation.provider import ProviderError, ProviderResponse
from rooster_eval.understanding import (
    QUESTION_TYPES,
    OracleMockProvider,
    UnderstandingRunConfig,
    build_suite,
    gold_batch_content,
    main,
    run_understanding,
)

SCENARIO_A = 'eva-a-lhr-outbound-20261112T1300Z'
SCENARIO_B = 'eva-b-lhr-return-prep-20261114T1200Z'
SCENARIO_D = 'eva-d-syd-arrival-20261119T1100Z'
KNOWN_USAGE = {'prompt_tokens': 11, 'completion_tokens': 7, 'total_tokens': 18}


@pytest.fixture(scope='module')
def full_suite():
    return build_suite()


@pytest.fixture(scope='module')
def suite_a():
    return build_suite(scenario_ids=(SCENARIO_A,))


def _text_response(content):
    raw = {'choices': [{'message': {'role': 'assistant', 'content': content},
                        'finish_reason': 'stop'}]}
    return ProviderResponse(content=content, finish_reason='stop',
                            model='scripted-model', usage=dict(KNOWN_USAGE),
                            latency_ms=5, raw=raw, attempts=1)


def _tool_call(name, arguments=None, call_id=None):
    return {
        'id': call_id or f'call-{name}',
        'type': 'function',
        'function': {'name': name,
                     'arguments': '{}' if arguments is None else arguments},
    }


def _tool_response(calls, call_prefix='call'):
    tool_calls = []
    for index, item in enumerate(calls):
        if isinstance(item, tuple):
            name, arguments = item
            if isinstance(arguments, str):
                arguments_text = arguments
            else:
                import json
                arguments_text = json.dumps(arguments, sort_keys=True,
                                            separators=(',', ':'))
            tool_calls.append(_tool_call(name, arguments_text,
                                         f'{call_prefix}-{index}'))
        else:
            tool_calls.append(item)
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


def _gold_answers(spec):
    return [{
        'question_id': question.question_id,
        'answer': deepcopy(question.expected_answer),
        'evidence_event_ids': list(question.expected_evidence),
    } for question in spec.questions]


def _batch_content(spec, mutate=None):
    answers = _gold_answers(spec)
    if mutate is not None:
        for item, question in zip(answers, spec.questions):
            mutate(item, question, spec)
    import json
    return json.dumps({'answers': answers}, ensure_ascii=False,
                      separators=(',', ':'))


def _mutate_question(question_id, change):
    def mutate(item, question, spec):
        if question.question_id == question_id:
            change(item, question, spec)
    return mutate


def _observe_gold_handler(suite, scenario_id=SCENARIO_A, mutate=None,
                          pre_calls=None, content_builder=None):
    spec = suite.scenario(scenario_id)

    def handler(messages, key):
        if pre_calls is not None and key[3] == 0:
            return _tool_response(pre_calls)
        if not any(message.get('role') == 'tool' for message in messages):
            return _tool_response([('observe', {})])
        if content_builder is not None:
            return _text_response(content_builder(spec))
        return _text_response(_batch_content(spec, mutate))
    return handler


def _run_scripted(suite, handler, *, max_turns=4):
    provider = ScriptedProvider(handler)
    config = UnderstandingRunConfig(mode='mock', max_turns=max_turns)
    bundle = run_understanding(config, provider=provider, suite=suite)
    return bundle, provider


def _question(bundle, scenario_id, question_id):
    scenario = next(record for record in bundle['records']
                    if record['scenario_id'] == scenario_id)
    return next(question for question in scenario['questions']
                if question['question_id'] == question_id)


# ---------------------------------------------------------------------------
# Oracle + read-only tool boundary
# ---------------------------------------------------------------------------

def test_oracle_scores_42_of_42_across_six_scenarios(full_suite):
    bundle = run_understanding(UnderstandingRunConfig(mode='mock'),
                               suite=full_suite)
    report = bundle['report']
    summary = report['summary']
    assert summary['total_questions'] == 42
    assert summary['passed'] == 42
    assert summary['score'] == 42
    assert summary['format_valid'] == 42
    assert summary['answer_correct'] == 42
    assert summary['evidence_correct'] == 42
    assert summary['attempts_total'] == 12
    # Mock token usage is unknown and stays None (never fabricated as 0).
    assert summary['usage_totals'] == {'prompt_tokens': None,
                                       'completion_tokens': None,
                                       'total_tokens': None}
    assert set(report['by_scenario']) == {
        scenario.scenario_id for scenario in full_suite.scenarios}
    for row in report['by_scenario'].values():
        assert row['passed'] == 7 and row['total'] == 7
        assert row['observe_succeeded'] is True
        assert row['state_unchanged'] is True
    assert set(report['by_type']) == set(QUESTION_TYPES)
    for row in report['by_type'].values():
        assert row['passed'] == 6 and row['total'] == 6
    assert bundle['provider'] == 'mock'
    assert all(record['status'] == 'passed' for record in bundle['records'])


def test_only_observe_schema_is_exposed_and_forbidden_tools_never_mutate_state(
        suite_a):
    forbidden = [
        ('inspect_landscape', {'start_utc': '2026-11-12T14:00:00Z',
                               'end_utc': '2026-11-12T15:00:00Z'}),
        ('modify_landscape', {'action': 'reset'}),
        ('modify_sleep', {'blocks': [{
            'start_utc': '2026-11-12T15:00:00Z',
            'end_utc': '2026-11-12T16:00:00Z'}]}),
        ('search', {'max_evaluations': 1}),
        ('observe_event', {'event_id': 'x'}),
    ]
    handler = _observe_gold_handler(
        suite_a, pre_calls=[('observe', {})] + forbidden)
    bundle, provider = _run_scripted(suite_a, handler)
    record = bundle['records'][0]
    # The provider only ever sees the single observe tool schema.
    assert provider.calls[0]['tools'] == [TOOL_SCHEMA_BY_NAME['observe']]
    assert [call['function']['name']
            for call in provider.calls[0]['tools']] == ['observe']
    assert record['forbidden_tool_attempts'] == len(forbidden)
    calls_by_name = {}
    for call in record['tool_calls']:
        calls_by_name.setdefault(call['name'], []).append(call)
    assert calls_by_name['observe'][0]['ok'] is True
    for name, _args in forbidden:
        rejected = next(call for call in calls_by_name[name])
        assert rejected['allowed'] is False
        assert rejected['executed'] is False
        assert rejected['ok'] is False
        assert rejected['result']['status'] == 'tool_not_available'
        assert rejected['result']['ok'] is False
    assert record['state_digest_before'] == record['state_digest_after']
    assert record['state_unchanged'] is True
    # observe still shows the untouched initial plan and empty landscape.
    observe_result = calls_by_name['observe'][0]['result']
    assert observe_result['landscape_pulls']['pull_count'] == 0
    assert observe_result['sleep_and_gate']['gate_passed'] is True
    assert bundle['report']['failure_dimensions'][
        'forbidden_tool_attempts'] == len(forbidden)
    assert bundle['report']['failure_dimensions']['tool_errors_total'] == len(
        forbidden)
    assert bundle['report']['summary']['passed'] == 7


def test_answer_without_observe_scores_zero_but_format_and_answers_match(suite_a):
    spec = suite_a.scenario(SCENARIO_A)

    def handler(messages, key):
        assert not any(message.get('role') == 'tool' for message in messages)
        return _text_response(_batch_content(spec))

    bundle, _provider = _run_scripted(suite_a, handler)
    summary = bundle['report']['summary']
    assert summary['total_questions'] == 7
    assert summary['passed'] == 0
    assert summary['format_valid'] == 7
    assert summary['answer_correct'] == 7
    assert summary['evidence_correct'] == 0
    for question in bundle['report']['questions']:
        assert question['evidence_correct'] is False
        assert 'evidence_mismatch_or_missing_observe' in question['errors']
    assert bundle['records'][0]['observe_succeeded'] is False


def test_forbidden_tools_only_without_observe_scores_zero(suite_a):
    spec = suite_a.scenario(SCENARIO_A)

    def handler(messages, key):
        if key[3] == 0:
            return _tool_response([
                ('inspect_landscape', {'start_utc': '2026-11-12T14:00:00Z',
                                       'end_utc': '2026-11-12T15:00:00Z'}),
                ('modify_landscape', {'action': 'reset'}),
            ])
        return _text_response(_batch_content(spec))

    bundle, _provider = _run_scripted(suite_a, handler)
    record = bundle['records'][0]
    assert bundle['report']['summary']['passed'] == 0
    assert record['forbidden_tool_attempts'] == 2
    assert record['state_unchanged'] is True
    assert record['observe_succeeded'] is False
    assert all(question['evidence_correct'] is False
               for question in record['questions'])


# ---------------------------------------------------------------------------
# Strict negative answer cases
# ---------------------------------------------------------------------------

def test_t2_equivalent_utc_with_wrong_offset_fails_answer_correct(suite_a):
    def change(item, question, spec):
        item['answer']['boundary_local'] = item['answer']['boundary_utc']

    bundle, _provider = _run_scripted(
        suite_a, _observe_gold_handler(
            suite_a, mutate=_mutate_question('T2', change)))
    t2 = _question(bundle, SCENARIO_A, 'T2')
    assert t2['format_valid'] is True
    assert t2['answer_correct'] is False
    assert t2['evidence_correct'] is True
    assert t2['passed'] is False
    assert 'answer_mismatch' in t2['errors']
    assert bundle['report']['summary']['passed'] == 6


def _free_windows_without_commute(suite, scenario_id):
    spec = suite.scenario(scenario_id)
    t0 = dt(spec.reference_time_utc)
    question = next(q for q in spec.questions if q.question_id == 'T4')
    window_end = dt(question.context['window_end_utc'])
    busy = []
    for event in spec.scenario.fixture['duties']:
        if event.get('kind') == 'commute':
            continue
        start = max(dt(event['start_utc']), t0)
        end = min(dt(event['end_utc']), window_end)
        if end > start:
            busy.append((start, end))
    busy.sort()
    merged = []
    for start, end in busy:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    free = []
    cursor = t0
    for start, end in merged:
        if start > cursor:
            free.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < window_end:
        free.append((cursor, window_end))
    free = [(start, end) for start, end in free if end > start]
    windows = [{'start_utc': stamp(start), 'end_utc': stamp(end)}
               for start, end in free]
    return {
        'free_window_count': len(windows),
        'total_free_minutes': sum(
            int(round((end - start).total_seconds() / 60.0))
            for start, end in free),
        'free_windows': windows,
    }


def test_t4_ignoring_commute_fails_answer_correct(suite_a):
    wrong = _free_windows_without_commute(suite_a, SCENARIO_A)

    def change(item, question, spec):
        item['answer'] = wrong
        item['evidence_event_ids'] = [
            event['id'] for event in spec.scenario.fixture['duties']
            if event.get('kind') != 'commute'
            and dt(event['start_utc']) < dt(question.context['window_end_utc'])
            and dt(event['end_utc']) > dt(spec.reference_time_utc)
        ]

    bundle, _provider = _run_scripted(
        suite_a, _observe_gold_handler(
            suite_a, mutate=_mutate_question('T4', change)))
    t4 = _question(bundle, SCENARIO_A, 'T4')
    assert t4['format_valid'] is True
    assert t4['answer_correct'] is False
    assert t4['evidence_correct'] is False
    assert t4['passed'] is False
    assert 'answer_mismatch' in t4['errors']
    assert bundle['report']['summary']['passed'] == 6


def test_t5_missing_commute_only_conflict_fails(suite_a):
    def change(item, question, spec):
        item['answer'] = {'conflict': False, 'conflicting_event_ids': []}
        item['evidence_event_ids'] = []

    bundle, _provider = _run_scripted(
        suite_a, _observe_gold_handler(
            suite_a, mutate=_mutate_question('T5', change)))
    t5 = _question(bundle, SCENARIO_A, 'T5')
    assert t5['format_valid'] is True
    assert t5['answer_correct'] is False
    assert t5['evidence_correct'] is False
    assert t5['passed'] is False
    assert 'answer_mismatch' in t5['errors']
    assert bundle['report']['summary']['passed'] == 6


def test_t6_hallucinated_location_and_fabricated_evidence_fail(suite_a):
    def hallucinate(item, question, spec):
        item['answer'] = {'track': 'location',
                          'evidence_status': 'determinate',
                          'value': 'Hong Kong'}
        item['evidence_event_ids'] = ['fabricated-evidence-id']

    bundle, _provider = _run_scripted(
        suite_a, _observe_gold_handler(
            suite_a, mutate=_mutate_question('T6', hallucinate)))
    t6 = _question(bundle, SCENARIO_A, 'T6')
    assert t6['format_valid'] is True
    assert t6['answer_correct'] is False
    assert t6['evidence_correct'] is False
    assert t6['passed'] is False
    assert 'answer_mismatch' in t6['errors']
    assert 'evidence_mismatch_or_missing_observe' in t6['errors']

    def fabricate_only(item, question, spec):
        item['evidence_event_ids'] = ['fabricated-evidence-id']

    bundle, _provider = _run_scripted(
        suite_a, _observe_gold_handler(
            suite_a, mutate=_mutate_question('T6', fabricate_only)))
    t6 = _question(bundle, SCENARIO_A, 'T6')
    assert t6['format_valid'] is True
    assert t6['answer_correct'] is True
    assert t6['evidence_correct'] is False
    assert t6['passed'] is False
    assert bundle['report']['summary']['passed'] == 6


@pytest.mark.parametrize('case', [
    'extra_answer_field', 'wrong_type', 'duplicate_json_key',
    'missing_question', 'non_finite_float', 'duplicate_question_id',
])
def test_json_schema_violations_are_rejected(suite_a, case):
    def content_builder(spec):
        answers = _gold_answers(spec)
        if case == 'extra_answer_field':
            answers[0]['answer']['extra'] = 1
            return _batch_from_answers(answers)
        if case == 'wrong_type':
            answers[0]['answer']['episode_count'] = str(
                answers[0]['answer']['episode_count'])
            return _batch_from_answers(answers)
        if case == 'missing_question':
            return _batch_from_answers(answers[:-1])
        if case == 'duplicate_question_id':
            duplicate = deepcopy(answers[0])
            return _batch_from_answers(answers[:-1] + [duplicate])
        content = _batch_from_answers(answers)
        if case == 'duplicate_json_key':
            return content.replace('"episode_count":4',
                                   '"episode_count":4,"episode_count":4')
        if case == 'non_finite_float':
            gold = answers[-1]['answer']['exceedance_hours']
            return content.replace(f'"exceedance_hours":{gold}',
                                   '"exceedance_hours":NaN')
        raise AssertionError(case)

    bundle, _provider = _run_scripted(
        suite_a, _observe_gold_handler(
            suite_a, content_builder=content_builder))
    results = {q['question_id']: q for q in bundle['report']['questions']}
    if case in ('duplicate_json_key', 'non_finite_float'):
        assert all(not q['format_valid'] and q['score'] == 0
                   for q in results.values())
        assert bundle['report']['summary']['passed'] == 0
        return
    if case == 'extra_answer_field':
        assert results['T1']['format_valid'] is False
        assert results['T1']['passed'] is False
        assert any('unexpected' in error for error in results['T1']['errors'])
        assert bundle['report']['summary']['passed'] == 6
        return
    if case == 'wrong_type':
        assert results['T1']['format_valid'] is False
        assert results['T1']['passed'] is False
        assert bundle['report']['summary']['passed'] == 6
        return
    if case == 'missing_question':
        assert results['T7']['format_valid'] is False
        assert 'missing_question' in results['T7']['errors']
        assert results['T7']['score'] == 0
        assert bundle['report']['summary']['total_questions'] == 7
        assert bundle['report']['summary']['passed'] == 6
        return
    if case == 'duplicate_question_id':
        assert results['T1']['format_valid'] is False
        assert any('duplicate_question_id' in error
                   for error in results['T1']['errors'])
        assert results['T7']['format_valid'] is False
        assert 'missing_question' in results['T7']['errors']
        assert results['T1']['score'] == 0
        assert results['T7']['score'] == 0
        assert bundle['report']['summary']['passed'] == 5


def _batch_from_answers(answers):
    import json
    return json.dumps({'answers': answers}, ensure_ascii=False,
                      separators=(',', ':'))


def test_t7_tolerance_boundary_and_exact_window_bounds(suite_a):
    def within(item, question, spec):
        item['answer']['exceedance_hours'] += 0.01
        item['answer']['reserve_score_end'] -= 0.01

    bundle, _provider = _run_scripted(
        suite_a, _observe_gold_handler(
            suite_a, mutate=_mutate_question('T7', within)))
    t7 = _question(bundle, SCENARIO_A, 'T7')
    assert t7['answer_correct'] is True
    assert t7['passed'] is True

    def outside(item, question, spec):
        item['answer']['exceedance_hours'] += 0.02

    bundle, _provider = _run_scripted(
        suite_a, _observe_gold_handler(
            suite_a, mutate=_mutate_question('T7', outside)))
    t7 = _question(bundle, SCENARIO_A, 'T7')
    assert t7['format_valid'] is True
    assert t7['evidence_correct'] is True
    assert t7['answer_correct'] is False
    assert t7['passed'] is False
    assert 'answer_mismatch' in t7['errors']
    assert bundle['report']['summary']['passed'] == 6

    def shift_window(item, question, spec):
        windows = item['answer']['severe_fatigue_windows']
        windows[0] = {'start_utc': windows[0]['start_utc'],
                      'end_utc': '2026-11-13T13:46:00Z'}

    bundle, _provider = _run_scripted(
        suite_a, _observe_gold_handler(
            suite_a, mutate=_mutate_question('T7', shift_window)))
    t7 = _question(bundle, SCENARIO_A, 'T7')
    assert t7['format_valid'] is True
    assert t7['answer_correct'] is False
    assert t7['passed'] is False


# ---------------------------------------------------------------------------
# Provider failures, budget and turn budget
# ---------------------------------------------------------------------------

def test_provider_timeout_and_error_count_in_42_question_denominator(full_suite):
    class FailureProvider(ScriptedProvider):
        def complete(self, messages, *, key, tools=None, tool_choice=None):
            scenario_id = key[0]
            self.calls.append({'key': key})
            if scenario_id == SCENARIO_B:
                return _raise(ProviderError(
                    'provider transport failure after 3 attempt(s): '
                    'ReadTimeout timeout', attempts=3))
            if scenario_id == SCENARIO_D:
                return _raise(ProviderError(
                    'provider HTTP 503: overloaded', attempts=3))
            if key[3] == 0:
                return _tool_response([('observe', {})])
            spec = full_suite.scenario(scenario_id)
            return _text_response(_batch_content(spec))

    def _raise(exc):
        raise exc

    provider = FailureProvider(lambda messages, key: None)
    bundle = run_understanding(UnderstandingRunConfig(mode='mock'),
                               provider=provider, suite=full_suite)
    report = bundle['report']
    summary = report['summary']
    assert summary['total_questions'] == 42
    assert summary['passed'] == 28
    assert summary['failed'] == 14
    assert summary['format_valid'] == 28
    assert summary['answer_correct'] == 28
    assert summary['evidence_correct'] == 28
    assert summary['scenario_failures'] == {'provider_timeout': 1,
                                            'provider_error': 1}
    assert summary['attempts_total'] == 14
    # Failed rounds have unknown usage, so totals stay None (never 0).
    assert summary['usage_totals'] == {'prompt_tokens': None,
                                       'completion_tokens': None,
                                       'total_tokens': None}
    dimensions = report['failure_dimensions']
    assert dimensions['provider_timeout_questions'] == 7
    assert dimensions['provider_error_questions'] == 7
    assert dimensions['scenario_failure_count'] == 2
    assert dimensions['format_valid_failures'] == 14
    by_scenario = report['by_scenario']
    assert by_scenario[SCENARIO_B]['status'] == 'provider_timeout'
    assert by_scenario[SCENARIO_D]['status'] == 'provider_error'
    assert by_scenario[SCENARIO_B]['passed'] == 0
    assert by_scenario[SCENARIO_D]['attempts'] == 3
    record_b = next(record for record in bundle['records']
                    if record['scenario_id'] == SCENARIO_B)
    assert record_b['rounds'][0]['attempts'] == 3
    assert record_b['rounds'][0]['error_kind'] == 'provider_timeout'
    assert record_b['state_unchanged'] is True
    assert all(question['errors'] == ['provider_timeout']
               for question in record_b['questions'])


def test_turn_budget_exhaustion_is_scored_zero_in_denominator(suite_a):
    def handler(messages, key):
        return _tool_response([('observe', {})])

    bundle, _provider = _run_scripted(suite_a, handler, max_turns=2)
    record = bundle['records'][0]
    assert record['status'] == 'turn_budget_exhausted'
    assert record['failure_kind'] == 'turn_budget_exhausted'
    assert bundle['report']['summary']['total_questions'] == 7
    assert bundle['report']['summary']['passed'] == 0
    assert bundle['report']['failure_dimensions'][
        'turn_budget_exhausted_questions'] == 7
    assert all(question['errors'] == ['turn_budget_exhausted']
               for question in record['questions'])


# ---------------------------------------------------------------------------
# Determinism, fixture integrity and offline CLI
# ---------------------------------------------------------------------------

def test_suite_is_deterministic_and_fixture_contract_is_intact(full_suite):
    again = build_suite()
    assert again.canonical_bytes() == full_suite.canonical_bytes()
    assert again.to_dict() == full_suite.to_dict()
    assert full_suite.question_count == 42
    assert len(full_suite.scenarios) == 6
    loaded = load_scenarios()
    assert [scenario.scenario_id for scenario in full_suite.scenarios] == [
        scenario.scenario_id for scenario in loaded]
    assert {scenario.frozen_moment for scenario in full_suite.scenarios} == {
        'A', 'B', 'C', 'D', 'E', 'F'}
    t5_conflicts = []
    t5_non_conflicts = []
    for spec in full_suite.scenarios:
        assert [q.question_id for q in spec.questions] == list(QUESTION_TYPES)
        fixture_ids = {event['id'] for event in
                       list(spec.scenario.fixture['history'])
                       + list(spec.scenario.fixture['duties'])}
        kinds_by_id = {event['id']: event['kind'] for event in
                       list(spec.scenario.fixture['history'])
                       + list(spec.scenario.fixture['duties'])}
        for question in spec.questions:
            assert set(question.expected_evidence) <= fixture_ids
        t1 = next(q for q in spec.questions if q.question_id == 'T1')
        assert t1.context['window_hours'] == 48
        assert t1.expected_answer['episode_count'] >= 1
        t2 = next(q for q in spec.questions if q.question_id == 'T2')
        assert t2.expected_answer['boundary_local'] != t2.expected_answer[
            'boundary_utc']
        assert t2.expected_answer['timezone'] == t2.context['target_timezone']
        t4 = next(q for q in spec.questions if q.question_id == 'T4')
        assert any(kinds_by_id[event_id] == 'commute'
                   for event_id in t4.expected_evidence)
        t5 = next(q for q in spec.questions if q.question_id == 'T5')
        if t5.expected_answer['conflict']:
            t5_conflicts.append(spec.scenario_id)
            conflict_kinds = {kinds_by_id[event_id]
                              for event_id in t5.expected_answer[
                                  'conflicting_event_ids']}
            assert conflict_kinds <= {'flight', 'duty', 'commute'}
        else:
            t5_non_conflicts.append(spec.scenario_id)
            assert t5.expected_answer['conflicting_event_ids'] == []
            assert t5.expected_evidence == ()
        t6 = next(q for q in spec.questions if q.question_id == 'T6')
        assert t6.expected_answer['evidence_status'] == 'insufficient_evidence'
        assert t6.expected_answer['value'] is None
        assert t6.expected_evidence == ()
        t7 = next(q for q in spec.questions if q.question_id == 'T7')
        assert isinstance(t7.expected_answer['gate_passed'], bool)
        assert t7.tolerance == 0.01
        assert set(t7.tolerance_fields) == {'exceedance_hours',
                                            'reserve_score_end'}
    assert len(t5_conflicts) == 3 and len(t5_non_conflicts) == 3
    commute_only = False
    for scenario_id in t5_conflicts:
        spec = full_suite.scenario(scenario_id)
        t5 = next(q for q in spec.questions if q.question_id == 'T5')
        fixture_kinds = {event['id']: event['kind'] for event in
                         list(spec.scenario.fixture['history'])
                         + list(spec.scenario.fixture['duties'])}
        kinds = {fixture_kinds[event_id]
                 for event_id in t5.expected_answer['conflicting_event_ids']}
        if kinds == {'commute'}:
            commute_only = True
    assert commute_only


def test_cli_mock_run_writes_reports_without_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv('MINIMAX_API_KEY', raising=False)
    rc = main(['run', '--mode', 'mock', '--output-dir', str(tmp_path)])
    assert rc == 0
    report_path = tmp_path / 'report.json'
    markdown_path = tmp_path / 'report.md'
    trace_path = tmp_path / 'traces.jsonl'
    assert report_path.exists() and markdown_path.exists() and trace_path.exists()
    import json
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert report['summary']['passed'] == 42
    assert report['summary']['total_questions'] == 42
    markdown = markdown_path.read_text(encoding='utf-8')
    assert markdown.startswith('# rooster_eval Understanding v2 Report')
    assert len(trace_path.read_text(encoding='utf-8').splitlines()) == 6
    assert 'MINIMAX_API_KEY' not in markdown


def test_oracle_provider_can_be_injected_directly(suite_a):
    provider = OracleMockProvider(suite_a)
    bundle = run_understanding(UnderstandingRunConfig(mode='mock'),
                               provider=provider, suite=suite_a)
    assert bundle['report']['summary']['passed'] == 7
    assert bundle['report']['questions'][0]['passed'] is True
    assert 'MINIMAX_API_KEY' not in str(bundle['report'])
