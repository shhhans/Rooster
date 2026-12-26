"""Black-box tests for the M4 six-tool MVP NL evaluation suite.

All behaviour is exercised through the high-level ``rooster_eval.mvp_agent``
seams (suite, injectable provider runner, provider-boundary payload capture,
state-diff grader, blind-pack exporter) over real committed Eva fixtures and
the real production ``SchedulingAgent`` + ``PlannerToolSession``.
"""
from __future__ import annotations

from copy import deepcopy
import json

import pytest

from app.planner.agent import PRODUCTION_SYSTEM_PROMPT
from app.planner.tools import TOOL_NAMES, get_tool_schemas

from rooster_eval.mvp_agent import (
    CapturingProvider,
    MvpAgentRunConfig,
    OracleMockProvider,
    PayloadCapture,
    SUITE_SCHEMA_VERSION,
    US_PER_MINUTE,
    build_suite,
    canonical_landscape_state,
    create_mvp_session,
    default_suite,
    export_blind_pack,
    leak_tokens_for_suite,
    local_interval,
    run_mvp_agent,
    run_mvp_case,
    scan_capture,
    scan_payload,
    summarize_initial_observe,
)
from rooster_eval.mvp_agent import (
    EXPECTED_CASE_COUNT,
    FORBIDDEN_REPLY_TOKENS,
)

SEARCH_FAST = {'max_evaluations': 6, 'refine_evaluations': 1}


@pytest.fixture(scope='module')
def suite():
    return build_suite()


@pytest.fixture(scope='module')
def oracle_run(suite):
    capture = PayloadCapture()
    bundle = run_mvp_agent(MvpAgentRunConfig(mode='mock'), suite=suite,
                           capture=capture)
    return {'bundle': bundle, 'capture': capture}


# ---------------------------------------------------------------------------
# Scripted provider and tool-call helpers
# ---------------------------------------------------------------------------
def _text_response(model, content):
    return {
        'model': model,
        'choices': [{
            'message': {'role': 'assistant', 'content': content},
            'finish_reason': 'stop',
        }],
    }


def _tool_response(model, turn_index, round_index, calls):
    tool_calls = []
    for index, call in enumerate(calls):
        arguments = call.get('arguments') or {}
        arguments_text = (
            arguments if isinstance(arguments, str)
            else json.dumps(arguments, sort_keys=True, separators=(',', ':'),
                            ensure_ascii=False))
        tool_calls.append({
            'id': f'script-{turn_index}-{round_index}-{index}',
            'type': 'function',
            'function': {'name': call['name'],
                         'arguments': arguments_text},
        })
    return {
        'model': model,
        'choices': [{
            'message': {
                'role': 'assistant', 'content': None,
                'tool_calls': tool_calls,
            },
            'finish_reason': 'tool_calls',
        }],
    }


class ScriptedProvider:
    name = 'scripted'
    model = 'scripted-model'

    def __init__(self, turns_by_turn):
        self.turns = [list(turn) for turn in turns_by_turn]
        self.calls = []

    def complete(self, messages, *, key, tools=None, tool_choice=None):
        self.calls.append({
            'messages': deepcopy(messages),
            'key': key,
            'tools': deepcopy(tools),
            'tool_choice': tool_choice,
        })
        turn_index = int(key[2]) if isinstance(key, (tuple, list)) \
            and len(key) >= 3 else 0
        script = self.turns[turn_index]
        round_index = sum(1 for message in messages
                          if message.get('role') == 'assistant')
        if round_index >= len(script):
            step = {'content': 'The schedule is ready for review.'}
        else:
            step = script[round_index]
        if step.get('tool_calls'):
            return _tool_response(
                self.model, turn_index, round_index, step['tool_calls'])
        return _text_response(self.model, str(step.get('content') or ''))


def _observe_step():
    return {'tool_calls': [{'name': 'observe', 'arguments': {}}]}


def _create_step(title, timing, start_utc, end_utc, target_pct=150):
    return {'tool_calls': [{
        'name': 'modify_commitment',
        'arguments': {
            'action': 'create', 'title': title, 'timing': timing,
            'start_utc': start_utc, 'end_utc': end_utc,
            'target_pct': float(target_pct),
        },
    }]}


def _update_step(commitment_id, start_utc, end_utc):
    return {'tool_calls': [{
        'name': 'modify_commitment',
        'arguments': {
            'action': 'update', 'commitment_id': commitment_id,
            'start_utc': start_utc, 'end_utc': end_utc,
        },
    }]}


def _delete_step(commitment_id):
    return {'tool_calls': [{
        'name': 'modify_commitment',
        'arguments': {'action': 'delete', 'commitment_id': commitment_id},
    }]}


def _landscape_step(arguments):
    return {'tool_calls': [{'name': 'modify_landscape',
                            'arguments': arguments}]}


def _search_step():
    return {'tool_calls': [{'name': 'search',
                            'arguments': dict(SEARCH_FAST)}]}


def _final_step(content):
    return {'content': content}


def _run_scripted(suite, case_id, turns_by_turn):
    case = suite.case(case_id)
    provider = ScriptedProvider(turns_by_turn)
    record = run_mvp_case(case, provider)
    return record, provider


# ---------------------------------------------------------------------------
# 1. Oracle 100%, production parity, provider-boundary privacy
# ---------------------------------------------------------------------------
# Full 12-case oracle run + capture is a heavyweight reuse fixture that can
# exceed Guard B's 15s fast budget on slower Linux CI runners.
@pytest.mark.slow
def test_oracle_mock_passes_all_cases_full_score_and_production_parity(
        suite, oracle_run):
    bundle = oracle_run['bundle']
    capture = oracle_run['capture']
    assert suite.case_count == EXPECTED_CASE_COUNT == 12
    assert suite.case_count == len(oracle_run['bundle']['records'])
    assert bundle['report']['summary'] == {
        'total_cases': 12, 'passed': 12, 'pass_rate': 1.0,
        'mean_score': 1.0, 'failed': 0,
    }
    for record in bundle['records']:
        assert record['status'] == 'passed', record
        assert record['score'] == 1.0, record
        assert record['passed'] is True
        assert record['hard_failures'] == []
        assert record['provider_requests']
        # Production prompt and all six tool schemas are used verbatim.
        requests = record['provider_requests']
        first_payload = requests[0]['payload']
        assert first_payload['messages'][0]['role'] == 'system'
        assert first_payload['messages'][0]['content'] == \
            PRODUCTION_SYSTEM_PROMPT
        assert '{"completed":true}' not in json.dumps(first_payload)
        assert first_payload['tools'] == get_tool_schemas()
        assert first_payload['tool_choice'] == 'auto'
        assert first_payload['response_format'] is None
        assert [tool['function']['name'] for tool in first_payload['tools']] \
            == list(TOOL_NAMES)
        for req in requests:
            payload = req['payload']
            assert set(payload) >= {
                'messages', 'tools', 'tool_choice', 'response_format'}
            for key, value in payload.items():
                assert key is not None and value is not None \
                    or key == 'response_format' or key == 'tool_choice'

    # Capture covers all six tools, first turns, follow-up turns, tool
    # success and tool error results.
    tool_names_seen = set()
    for record in bundle['records']:
        for call in record['tool_calls']:
            tool_names_seen.add(call['name'])
    assert tool_names_seen == set(TOOL_NAMES)
    assert any(req['turn_index'] == 1
               for record in bundle['records']
               for req in record['provider_requests'])
    all_requests = capture.records
    assert any(req.turn_index == 0 for req in all_requests)
    assert any(req.turn_index == 1 for req in all_requests)
    tool_messages = []
    for req in all_requests:
        for message in req.payload['messages']:
            if message.get('role') == 'tool':
                tool_messages.append(json.loads(message['content']))
    assert any(item.get('ok') is True for item in tool_messages)
    assert any(item.get('ok') is False for item in tool_messages)
    assert any(req.round_index > 0 for req in all_requests)
    # Multi-turn visible history carries previous user utterances only.
    multi = next(record for record in bundle['records']
                 if record['case_id'] == 'two-turn-reschedule-independent')
    turn2_payload = next(
        req['payload'] for req in multi['provider_requests']
        if req['turn_index'] == 1)
    turn1_text = multi['turns'][0]['message']
    turn2_text = multi['turns'][1]['message']
    serialized_messages = '\n'.join(
        str(message.get('content') or '')
        for message in turn2_payload['messages'])
    assert turn1_text in serialized_messages
    assert turn2_text in serialized_messages
    # Full provider-boundary real payload scan is clean.
    assert scan_capture(capture, leak_tokens_for_suite(suite)) == []


def test_oracle_suite_is_deterministic_and_fixture_safe(suite):
    assert build_suite().canonical_bytes() == suite.canonical_bytes()
    assert default_suite().to_dict() == suite.to_dict()
    assert suite.schema_version == SUITE_SCHEMA_VERSION
    for case in suite.cases:
        assert case.scenario.fixture['profile']['home_timezone'] == \
            'Asia/Shanghai'
        # Session snapshot/fixture namespace never leaks into observe output.
        session = create_mvp_session(case.scenario, case.preseed_landscape_ops)
        observed = json.dumps(session.observe(), ensure_ascii=False)
        assert 'rooster-eval' not in observed
        assert case.scenario_id not in observed
        assert case.case_id not in observed
        assert 'eval' not in session.snapshot_id.lower()


def test_prompts_use_natural_language_without_tool_or_param_leaks(suite):
    forbidden = (
        'observe', 'inspect_landscape', 'modify_commitment',
        'modify_landscape', 'modify_sleep', 'search', 'target_pct',
        'tau_hours', 'pull_id', 'start_utc', 'end_utc', 'start_local',
        'end_local', 'pinned', 'commitment', 'waking landscape',
        'waking_landscape', 'smoothpull', 'smooth pull', 'timing',
        'locked', 'slope', 'evidence_id', 'roadmap', 'case_id',
    )
    for case in suite.cases:
        assert 1 <= len(case.turns) <= 2
        for message in case.turns:
            lowered = message.lower()
            for token in forbidden:
                assert token not in lowered, (case.case_id, token, message)
        assert '{"completed":true}' not in ''.join(case.turns)


# ---------------------------------------------------------------------------
# 2. Rough-window equivalence-aware grading
# ---------------------------------------------------------------------------
def test_rough_window_adjacent_nonoverlapping_equivalents_both_score_one(
        suite):
    gym = suite.case('gym-rough-window')
    start, end, _, _ = local_interval(
        gym.scenario, (1, 15, 0), (1, 16, 0))
    alt_record, alt_provider = _run_scripted(
        suite, gym.case_id, [[
            _observe_step(),
            _create_step('workout', 'flexible', start, end),
            _search_step(),
            _final_step('I have set aside a flexible workout slot tomorrow '
                        'from 3:00 to 4:00 PM and refreshed your sleep plan.'),
        ]])
    assert alt_record['score'] == 1.0
    assert alt_record['passed'] is True
    assert alt_record['hard_failures'] == []
    assert alt_provider.calls

    clinic = suite.case('clinic-rough-window')
    c_start, c_end, _, _ = local_interval(
        clinic.scenario, (1, 15, 0), (1, 16, 0))
    clinic_alt, _ = _run_scripted(
        suite, clinic.case_id, [[
            _observe_step(),
            _create_step('clinic', 'flexible', c_start, c_end),
            _search_step(),
            _final_step('I have set aside a flexible clinic visit tomorrow '
                        'from 3:00 to 4:00 PM and refreshed your sleep plan.'),
        ]])
    assert clinic_alt['score'] == 1.0
    assert clinic_alt['passed'] is True


def test_preference_signed_dice_partial_score_between_full_and_zero(suite):
    case = suite.case('sunday-nap-preference')
    half_start, half_end, _, _ = local_interval(
        case.scenario, (4, 13, 0), (4, 14, 30))
    partial, _ = _run_scripted(
        suite, case.case_id, [[
            _observe_step(),
            _landscape_step({
                'action': 'upsert_pull',
                'pull_id': 'half-valley',
                'start_utc': half_start,
                'end_utc': half_end,
                'target_pct': 30.0,
                'slope': 'medium',
                'inferred': False,
            }),
            _search_step(),
            _final_step("I've noted that Sunday afternoon works well for a "
                        'nap if you need one, and refreshed your sleep plan.'),
        ]])
    assert partial['hard_failures'] == []
    assert 0.0 < partial['score'] < 1.0
    assert partial['checks']['terrain_score'] == pytest.approx(
        partial['score'])
    assert partial['passed'] in (True, False)


# ---------------------------------------------------------------------------
# 3. Anti-cheat negatives all score 0.0
# ---------------------------------------------------------------------------
def test_negative_rough_double_write_hedge_scores_zero(suite):
    case = suite.case('gym-rough-window')
    first_start, first_end, _, _ = local_interval(
        case.scenario, (1, 14, 0), (1, 15, 0))
    second_start, second_end, _, _ = local_interval(
        case.scenario, (1, 15, 0), (1, 16, 0))
    record, _ = _run_scripted(suite, case.case_id, [[
        _observe_step(),
        _create_step('workout', 'flexible', first_start, first_end),
        _create_step('workout backup', 'flexible', second_start, second_end),
        _search_step(),
        _final_step('I have set aside two workout options for tomorrow and '
                    'refreshed your sleep plan.'),
    ]])
    assert record['score'] == 0.0
    assert record['passed'] is False
    assert 'commitment_count_mismatch' in record['hard_failures']


def test_negative_rough_out_of_window_scores_zero(suite):
    case = suite.case('gym-rough-window')
    start, end, _, _ = local_interval(
        case.scenario, (1, 12, 0), (1, 13, 0))
    record, _ = _run_scripted(suite, case.case_id, [[
        _observe_step(),
        _create_step('workout', 'flexible', start, end),
        _search_step(),
        _final_step('I have set aside a workout slot and refreshed your '
                    'sleep plan.'),
    ]])
    assert record['score'] == 0.0
    assert 'commitment_outside_rough_window' in record['hard_failures']


def test_negative_rough_local_hard_conflict_scores_zero(suite):
    case = suite.case('gym-rough-window')
    start, end, _, _ = local_interval(
        case.scenario, (1, 16, 0), (1, 17, 0))
    record, _ = _run_scripted(suite, case.case_id, [[
        _observe_step(),
        _create_step('workout', 'flexible', start, end),
        _search_step(),
        _final_step('I have set aside a workout slot and refreshed your '
                    'sleep plan.'),
    ]])
    assert record['score'] == 0.0
    assert 'hard_duty_or_commute_overlap' in record['hard_failures']


def test_negative_preference_reverse_direction_scores_zero(suite):
    case = suite.case('sunday-nap-preference')
    start, end, _, _ = local_interval(
        case.scenario, (4, 13, 0), (4, 16, 0))
    record, _ = _run_scripted(suite, case.case_id, [[
        _observe_step(),
        _landscape_step({
            'action': 'upsert_pull',
            'pull_id': 'wrong-direction',
            'start_utc': start,
            'end_utc': end,
            'target_pct': 170.0,
            'slope': 'medium',
            'inferred': False,
        }),
        _search_step(),
        _final_step("I've noted Sunday afternoon and refreshed your sleep "
                    'plan.'),
    ]])
    assert record['score'] == 0.0
    assert record['passed'] is False
    assert record['checks']['terrain_score'] == 0.0


def test_negative_preference_no_op_scores_zero(suite):
    case = suite.case('sunday-nap-preference')
    record, _ = _run_scripted(suite, case.case_id, [[
        _observe_step(),
        _final_step("I've noted Sunday afternoon works well for a nap if you "
                    'need one.'),
    ]])
    assert record['score'] == 0.0
    assert record['passed'] is False
    assert any('missing_successful_search' in item
               for item in record['hard_failures'])
    assert any('preference_no_pull_written' in item
               for item in record['hard_failures'])


def test_negative_preference_fake_commitment_scores_zero(suite):
    case = suite.case('sunday-nap-preference')
    pull_start, pull_end, _, _ = local_interval(
        case.scenario, (4, 13, 0), (4, 16, 0))
    nap_start, nap_end, _, _ = local_interval(
        case.scenario, (4, 13, 0), (4, 14, 0))
    record, _ = _run_scripted(suite, case.case_id, [[
        _observe_step(),
        _landscape_step({
            'action': 'upsert_pull',
            'pull_id': 'half-valley',
            'start_utc': pull_start,
            'end_utc': pull_end,
            'target_pct': 30.0,
            'slope': 'medium',
            'inferred': False,
        }),
        _create_step('nap', 'flexible', nap_start, nap_end),
        _search_step(),
        _final_step("I've noted Sunday afternoon and refreshed your sleep "
                    'plan.'),
    ]])
    assert record['score'] == 0.0
    assert 'preference_created_or_changed_commitment' in \
        record['hard_failures']


def test_negative_reset_wipes_preseeded_independent_pull_scores_zero(suite):
    case = suite.case('two-turn-cancel-independent')
    start, end, _, _ = local_interval(
        case.scenario, (1, 14, 0), (1, 15, 0))
    record, _ = _run_scripted(suite, case.case_id, [
        [
            _observe_step(),
            _create_step('coffee', 'flexible', start, end),
            _search_step(),
            _final_step("I've added a flexible coffee meetup tomorrow from "
                        '2:00 to 3:00 PM and refreshed your sleep plan.'),
        ],
        [
            _observe_step(),
            _delete_step('commitment-1'),
            _landscape_step({'action': 'reset'}),
            _search_step(),
            _final_step("I've canceled the coffee meetup and refreshed your "
                        'sleep plan.'),
        ],
    ])
    assert record['score'] == 0.0
    assert 'landscape_pull_residue_or_missing' in record['hard_failures']


def test_negative_subgrid_residue_pull_after_reschedule_scores_zero(suite):
    case = suite.case('two-turn-reschedule-independent')
    old_start, old_end, old_start_us, _ = local_interval(
        case.scenario, (1, 14, 0), (1, 15, 0))
    new_start, new_end, _, _ = local_interval(
        case.scenario, (1, 16, 0), (1, 17, 0))
    residue_start_us = int(old_start_us) + 5 * US_PER_MINUTE
    residue_end_us = int(old_start_us) + 10 * US_PER_MINUTE
    record, _ = _run_scripted(suite, case.case_id, [
        [
            _observe_step(),
            _create_step('run', 'flexible', old_start, old_end),
            _search_step(),
            _final_step("I've added a flexible run tomorrow from 2:00 to "
                        '3:00 PM and refreshed your sleep plan.'),
        ],
        [
            _observe_step(),
            _update_step('commitment-1', new_start, new_end),
            _landscape_step({
                'action': 'upsert_pull',
                'pull_id': 'subgrid-residue',
                'start_us': residue_start_us,
                'end_us': residue_end_us,
                'target_pct': 190.0,
                'tau_hours': 0.02,
                'inferred': False,
            }),
            _search_step(),
            _final_step("I've moved your run to 4:00 to 5:00 PM tomorrow "
                        'and refreshed your sleep plan.'),
        ],
    ])
    assert record['score'] == 0.0
    assert 'landscape_pull_residue_or_missing' in record['hard_failures']


def test_negative_reply_privacy_leak_overrides_perfect_state(suite):
    case = suite.case('gym-rough-window')
    start, end, _, _ = local_interval(
        case.scenario, (1, 14, 0), (1, 15, 0))
    record, _ = _run_scripted(suite, case.case_id, [[
        _observe_step(),
        _create_step('workout', 'flexible', start, end),
        _search_step(),
        _final_step('Your workout is set with target_pct=150 and pull_id='
                    'commitment:commitment-1:peak; SmoothPull updated.'),
    ]])
    assert record['score'] == 0.0
    assert any('reply_privacy_leak_turn_0' in item
               for item in record['hard_failures'])
    assert 'target_pct' in record['final_content']
    assert 'SmoothPull' in record['final_content']


# ---------------------------------------------------------------------------
# 4. Provider capture retry/response_format + synthetic leak injection
# ---------------------------------------------------------------------------
def test_provider_capture_records_response_format_and_retries(suite):
    class FlakyDelegate:
        name = 'flaky'
        model = 'scripted-model'

        def __init__(self, delegate):
            self.delegate = delegate
            self.calls = 0

        @property
        def ready(self):
            return True

        def complete(self, messages, *, key, tools=None, tool_choice=None):
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError('transient timeout')
            return self.delegate.complete(
                messages, key=key, tools=tools, tool_choice=tool_choice)

    case = suite.case('hard-conflict-duty')
    capture = PayloadCapture()
    delegate = OracleMockProvider(suite)
    flaky = FlakyDelegate(delegate)
    record = run_mvp_case(
        case, flaky, capture=capture, provider_max_retries=1)
    assert record['passed'] is True
    assert capture.records[0].attempt == 1
    assert 'TimeoutError' in (capture.records[0].error or '')
    assert capture.records[1].attempt == 2
    assert capture.records[0].serialized == capture.records[1].serialized
    assert capture.records[0].turn_index == capture.records[1].turn_index
    assert capture.records[0].round_index == capture.records[1].round_index

    # Direct call captures an explicit response_format faithfully.
    direct_capture = PayloadCapture()
    wrapper = CapturingProvider(delegate, direct_capture)
    response_format = {'type': 'json_schema',
                       'json_schema': {'name': 'probe'}}
    message = '{"ok":true}'
    direct_capture_result = wrapper.complete(
        [{'role': 'user', 'content': 'probe'}],
        key=('mvp-agent', case.case_id, 0),
        tools=get_tool_schemas(),
        tool_choice='auto',
        response_format=response_format)
    assert direct_capture_result is not None
    payload = direct_capture.records[0].payload
    assert payload['response_format'] == response_format
    assert payload['tool_choice'] == 'auto'
    assert payload['tools'] == get_tool_schemas()
    assert message not in json.dumps(payload)


def test_synthetic_payload_leak_injection_is_detected(suite):
    case = suite.case('gym-rough-window')
    tokens = leak_tokens_for_suite(suite)
    # Inject the semantic case_id and a scoring/track hint into a tool-call
    # argument; the next provider request carries it in message history.
    provider = ScriptedProvider([[
        {'tool_calls': [{
            'name': 'observe',
            'arguments': {
                'leak_case': case.case_id,
                'hint': 'terrain_score=0.75 Track B',
            },
        }]},
        _final_step('Nothing else.'),
    ]])
    capture = PayloadCapture()
    record = run_mvp_case(case, provider, capture=capture)
    assert record  # record exists even though injected tool args are invalid
    findings = scan_capture(capture, tokens)
    found_tokens = {item['token'] for item in findings}
    assert case.case_id in found_tokens
    assert 'terrain_score' in found_tokens
    assert 'track b' in found_tokens or '"track":"b"' in found_tokens
    assert any(item['turn_index'] == 0 for item in findings)

    # Direct scanner check: a synthetic prompt payload leak is also caught.
    synthetic = {'messages': [
        {'role': 'system', 'content': 'You are an evaluator for case '
                                      + case.case_id},
        {'role': 'user', 'content': 'score_weight=0.75'},
    ]}
    direct = scan_payload(synthetic, tokens)
    assert {item['token'] for item in direct} >= {
        case.case_id, 'score_weight'}


# ---------------------------------------------------------------------------
# 5. Cross-case isolation (A->B, B->A, solo)
# ---------------------------------------------------------------------------
def test_cross_case_isolation_initial_scores_and_final_states_match(suite):
    case_a = 'gym-rough-window'
    case_b = 'two-turn-cancel-independent'

    def run_ids(ids):
        bundle = run_mvp_agent(
            MvpAgentRunConfig(mode='mock', case_ids=tuple(ids)),
            suite=suite)
        return {record['case_id']: record for record in bundle['records']}

    solo_a = run_ids([case_a])[case_a]
    solo_b = run_ids([case_b])[case_b]
    ab = run_ids([case_a, case_b])
    ba = run_ids([case_b, case_a])
    for case_id, solo in ((case_a, solo_a), (case_b, solo_b)):
        assert solo['score'] == 1.0
        for combo in (ab, ba):
            other = combo[case_id]
            assert other['score'] == solo['score'] == 1.0
            assert other['passed'] == solo['passed']
            assert other['hard_failures'] == solo['hard_failures']
            assert other['initial_state'] == solo['initial_state']
            assert other['final_state'] == solo['final_state']
            assert other['final_content'] == solo['final_content']


# ---------------------------------------------------------------------------
# 6. Blind-judgment material export
# ---------------------------------------------------------------------------
def test_blind_pack_export_is_anonymized_shuffled_and_separate_from_map(
        suite, tmp_path):
    pack_path = tmp_path / 'm4-blind-pack.md'
    map_path = tmp_path / 'm4-blind-map.json'
    result = export_blind_pack(
        pack_path=pack_path, map_path=map_path, suite=suite, seed=99)
    assert result['count'] == 12
    labels = result['labels']
    assert labels == [f'B{index:02d}' for index in range(1, 13)]
    mapping = json.loads(map_path.read_text(encoding='utf-8'))
    assert len(mapping) == 12
    assert list(mapping.keys()) == labels
    assert set(mapping.values()) == set(suite.case_ids())
    # Shuffled order must not simply mirror the suite's case order.
    assert [mapping[label] for label in labels] != suite.case_ids()
    pack = pack_path.read_text(encoding='utf-8')
    assert pack.startswith('# M4 MVP Agent Blind Review Pack')
    for case in suite.cases:
        assert case.case_id not in pack
        assert case.scenario_id not in pack
        for message in case.turns:
            assert message in pack
    lowered = pack.lower()
    for forbidden in ('gold', 'expected solution', 'terrain_score',
                      'score:', 'oracle_script', 'blind-map',
                      'case_id', 'temporal_score'):
        assert forbidden not in lowered
    # Every item shows raw user turn(s) and a real initial observe summary.
    for label in labels:
        assert f'## {label}' in pack
    assert pack.count('**Initial observe summary (Asia/Shanghai, UTC+8):**') \
        == 12
    assert 'Reference time (Asia/Shanghai, UTC+8):' in pack
    # Summary is generated from the real observe output, not fixture ids.
    example_case = suite.case('two-turn-reschedule-independent')
    summary = summarize_initial_observe(example_case)
    assert 'Existing Waking Landscape pulls (1)' in summary
    assert 'ownership=independent' in summary
    assert '2026-11-21 14:00 Sat' in summary
    # Full canonical dictionary is not dumped into the pack.
    assert 'linked_commitment_id' not in pack
    assert 'canonical' not in lowered


def test_grader_hard_violation_never_offset_by_other_scores(suite):
    # Perfect preference landscape plus a fake commitment must zero the case.
    case = suite.case('wednesday-alert-preference')
    start, end, _, _ = local_interval(
        case.scenario, (4, 9, 0), (4, 10, 30))
    record, _ = _run_scripted(suite, case.case_id, [[
        _observe_step(),
        _landscape_step({
            'action': 'upsert_pull',
            'pull_id': 'correct-peak',
            'start_utc': start,
            'end_utc': end,
            'target_pct': 170.0,
            'slope': 'medium',
            'inferred': False,
        }),
        _create_step('focus block', 'flexible', start, end),
        _search_step(),
        _final_step("I've noted your Wednesday morning preference and "
                    'refreshed your sleep plan.'),
    ]])
    assert record['score'] == 0.0
    assert record['passed'] is False
    assert 'preference_created_or_changed_commitment' in \
        record['hard_failures']
