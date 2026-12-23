"""Behavioral tests for the PlannerArm protocol, registry and the three arms."""
import json

import pytest

from rooster_eval.ablation.arms import (ArmRegistry, ArmRequest, ArmRunResult,
                                        FAILURE_GATE, FAILURE_PROVIDER_ERROR,
                                        FAILURE_SCHEMA_ERROR, InstinctiveArm,
                                        LLMClosedLoopArm, PlannerArm, VanillaLLMArm,
                                        default_registry, parse_blocks_payload,
                                        register_arm_in)
from rooster_eval.ablation.fixtures import load_scenario
from rooster_eval.ablation.provider import (MockLLMProvider, ProviderError)
from rooster_eval.ablation.runner import EvaluationCache, HarnessTools

SCENARIO_A = 'eva-a-lhr-outbound-20261112T1300Z'


@pytest.fixture(scope='module')
def scenario():
    return load_scenario(f'rooster_eval/scenarios/{SCENARIO_A}.json')


@pytest.fixture(scope='module')
def cache(scenario):
    return EvaluationCache(scenario.planner_snapshot(), scenario.reference_time_utc)


def tools_for(cache):
    return HarnessTools(cache, 120.0)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def test_default_registry_ships_three_arms():
    registry = default_registry()
    assert registry.names() == ['instinctive', 'rooster_full', 'vanilla_llm']
    for name in registry.names():
        arm = registry.create(name)
        assert isinstance(arm, PlannerArm), name


def test_registry_rejects_duplicates_and_unknown_names():
    registry = default_registry()
    with pytest.raises(ValueError, match='already registered'):
        register_arm_in(registry, 'instinctive', InstinctiveArm)
    with pytest.raises(KeyError, match='unknown planner arm'):
        registry.create('skill_llm')


def test_registry_extension_with_zero_harness_rewrite():
    registry = default_registry()

    class AlwaysEmptyArm:
        name = 'always_empty'

        def plan(self, request, tools):
            return ArmRunResult(arm=self.name, final_blocks=[], final_round_index=0)

    register_arm_in(registry, 'always_empty', AlwaysEmptyArm)
    arm = registry.create('always_empty')
    request = ArmRequest(scenario=load_scenario(f'rooster_eval/scenarios/{SCENARIO_A}.json'),
                         sample_index=0)
    result = arm.plan(request, None)
    assert result.final_blocks == []


# ---------------------------------------------------------------------------
# Output schema parsing
# ---------------------------------------------------------------------------

def test_parse_blocks_payload_accepts_strict_and_fenced_json():
    plain = '{"sleep_blocks": [{"id": "a", "start_utc": "2026-11-12T15:00:00Z", "end_utc": "2026-11-12T23:00:00Z"}]}'
    fenced = '```json\n' + plain + '\n```'
    for text in (plain, fenced):
        blocks = parse_blocks_payload(text)
        assert len(blocks) == 1
        assert blocks[0]['role'] == 'main'


@pytest.mark.parametrize('bad', [
    'not json at all',
    '{"sleep_blocks": "no"}',
    '{"sleep_blocks": [{}]}',
    '{"sleep_blocks": [], "extra": 1}',
    '{"other": 1}',
])
def test_parse_blocks_payload_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_blocks_payload(bad)


# ---------------------------------------------------------------------------
# Mock provider branches
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def mock_provider(scenario):
    return MockLLMProvider({scenario.scenario_id: scenario})


def _complete(provider, scenario, arm, sample, round_index=0):
    response = provider.complete([], key=(scenario.scenario_id, arm, sample, round_index))
    return parse_blocks_payload(response.content)


def test_mock_branches_are_deterministic(mock_provider, scenario):
    first = _complete(mock_provider, scenario, 'vanilla_llm', 0)
    second = _complete(mock_provider, scenario, 'vanilla_llm', 0)
    assert first == second
    with pytest.raises(ProviderError):
        mock_provider.complete([], key=('missing-scenario', 'vanilla_llm', 0, 0))


def test_mock_usage_preserves_unknown_fields_as_none(mock_provider, scenario):
    response = mock_provider.complete([], key=(scenario.scenario_id, 'vanilla_llm', 0, 0))
    assert response.usage == {'prompt_tokens': None, 'completion_tokens': None,
                              'total_tokens': None}
    assert response.latency_ms is None


# ---------------------------------------------------------------------------
# Arm behavior on the committed fixture
# ---------------------------------------------------------------------------

def test_instinctive_arm_is_feasible_on_real_fixture(scenario, cache):
    arm = InstinctiveArm()
    result = arm.plan(ArmRequest(scenario=scenario, sample_index=0), tools_for(cache))
    assert result.arm == 'instinctive'
    assert result.failure_kind is None
    assert len(result.final_blocks) >= 1
    assert result.rounds[0].tool_calls[0]['name'] == 'simulate_instinctive_schedule'


def test_instinctive_sensitivity_variants(scenario):
    arm = InstinctiveArm()
    request = ArmRequest(scenario=scenario, sample_index=0)
    blocks_15 = arm.sensitivity_blocks(request, 15.0)
    blocks_30 = arm.sensitivity_blocks(request, 30.0)
    assert isinstance(blocks_15, list) and isinstance(blocks_30, list)


def test_vanilla_llm_mock_sample_branches(scenario, cache, mock_provider):
    arm = VanillaLLMArm()
    tools = tools_for(cache)
    valid = arm.plan(ArmRequest(scenario=scenario, sample_index=0, provider=mock_provider), tools)
    invalid = arm.plan(ArmRequest(scenario=scenario, sample_index=1, provider=mock_provider), tools)
    alt = arm.plan(ArmRequest(scenario=scenario, sample_index=2, provider=mock_provider), tools)
    for result in (valid, alt):
        assert result.failure_kind is None
        report = tools.evaluate(result.final_blocks)
        assert report.validity_gate.passed
    report = tools.evaluate(invalid.final_blocks)
    assert not report.validity_gate.passed
    codes = {reason.code for reason in report.validity_gate.failure_reasons}
    assert 'duty_overlap' in codes


def test_vanilla_llm_provider_error_and_schema_error(scenario, cache):
    tools = tools_for(cache)

    class FailingProvider:
        name = 'failing'

        def complete(self, messages, *, key):
            raise ProviderError('boom')

    result = VanillaLLMArm().plan(ArmRequest(scenario=scenario, sample_index=0,
                                             provider=FailingProvider()), tools)
    assert result.failure_kind == FAILURE_PROVIDER_ERROR
    assert result.final_blocks is None

    class GarbageProvider:
        name = 'garbage'

        def complete(self, messages, *, key):
            from rooster_eval.ablation.provider import ProviderResponse
            return ProviderResponse(content='not json', finish_reason='stop', model='m',
                                    usage=None, latency_ms=None, raw=None)

    result = VanillaLLMArm().plan(ArmRequest(scenario=scenario, sample_index=0,
                                             provider=GarbageProvider()), tools)
    assert result.failure_kind == FAILURE_SCHEMA_ERROR


def test_llm_closed_loop_bounded_rounds_and_best_valid_selection(scenario, cache, mock_provider):
    arm = LLMClosedLoopArm()
    tools = tools_for(cache)
    result = arm.plan(ArmRequest(scenario=scenario, sample_index=0, max_rounds=3,
                                 provider=mock_provider), tools)
    assert len(result.rounds) == 3
    assert result.failure_kind is None
    assert result.final_round_index is not None
    # best-of-valid: the submitted plan is the valid round with the highest W_eff
    valid_rounds = []
    for record in result.rounds:
        report = tools.evaluate(record.parsed_blocks)
        if report.validity_gate.passed:
            valid_rounds.append((record.round_index, report.waking_quality.w_eff))
    assert valid_rounds, 'mock closed loop must produce at least one valid round'
    best_index = max(valid_rounds, key=lambda pair: pair[1])[0]
    assert result.final_round_index == best_index
    # tool diagnostics recorded per round: evaluate on every parsed round,
    # compare once a previous candidate exists
    for record in result.rounds:
        assert record.tool_calls is not None
        assert record.tool_calls[0]['name'] == 'evaluate_sleep_plan'
    assert result.rounds[1].tool_calls[-1]['name'] == 'compare_sleep_plans'


def test_llm_closed_loop_round_1_messages_carry_frozen_snapshot_and_diagnostics(
        scenario, cache, mock_provider):
    """B1 regression: repair rounds must keep the frozen snapshot, the JSON
    schema and the real structured tool diagnostics (incl. the actual
    compare_sleep_plans result) in the stateless conversation."""
    arm = LLMClosedLoopArm()
    tools = tools_for(cache)
    result = arm.plan(ArmRequest(scenario=scenario, sample_index=0, max_rounds=3,
                                 provider=mock_provider), tools)
    for record in result.rounds:
        messages = record.messages
        roles = [message['role'] for message in messages]
        assert roles[0] == 'system' and roles[1] == 'user'
        round0_user = messages[1]['content']
        # frozen snapshot + schema present in EVERY round's conversation
        assert scenario.reference_time_utc in round0_user
        assert '"duties"' in round0_user
        assert 'sleep_blocks' in round0_user
        assert 'tail_window' not in round0_user
        if record.round_index == 0:
            assert roles == ['system', 'user']
            continue
        # prior assistant submissions + structured feedback turns accumulate:
        # [system, user0] + [assistant_k, user_feedback_k] * round_index
        assert roles == ['system', 'user'] + ['assistant', 'user'] * record.round_index
        # the assistant turn immediately before the feedback is the previous
        # round's verbatim raw output
        assert messages[-2]['content'] == result.rounds[record.round_index - 1].raw_output
        feedback = messages[-1]['content']
        assert 'Evaluation of your previous submission' in feedback
        assert '"validity_gate"' in feedback
        assert '"per_block_diagnostics"' in feedback
        assert '"w_eff"' in feedback
        # the actual compare_sleep_plans structured result reaches the model
        # as soon as a previous candidate exists to compare against
        if record.round_index == 1:
            assert '"compare_sleep_plans":null' in feedback   # round 0 had no prior candidate
        else:
            assert '"delta_w_eff"' in feedback
        diagnostics = json.loads(feedback.split('Evaluation of your previous submission:\n')[1]
                                  .split('\n\nSubmit an improved plan')[0])
        if record.round_index >= 2:
            assert diagnostics['compare_sleep_plans'] is not None
        # the diagnostics describe the PREVIOUS submission's evaluation
        previous = result.rounds[record.round_index - 1]
        previous_report = tools.evaluate(previous.parsed_blocks)
        assert diagnostics['validity_gate']['passed'] == previous_report.validity_gate.passed
        assert diagnostics['w_eff'] == previous_report.waking_quality.w_eff


def test_llm_closed_loop_schema_error_round_still_gets_feedback(scenario, cache):
    """A non-JSON submission is fed back (assistant turn + corrective note)
    while the frozen snapshot stays in the conversation."""
    from rooster_eval.ablation.provider import ProviderResponse

    class GarbageThenValidProvider:
        name = 'garbage-then-valid'

        def __init__(self):
            self.calls = 0

        def complete(self, messages, *, key):
            self.calls += 1
            if self.calls == 1:
                content = 'this is not json'
            else:
                content = json.dumps(
                    {'sleep_blocks': [{'id': 'g1',
                                       'start_utc': '2026-11-13T15:00:00Z',
                                       'end_utc': '2026-11-13T23:00:00Z',
                                       'role': 'main'}]}, sort_keys=True)
            return ProviderResponse(content=content, finish_reason='stop', model='m',
                                    usage=None, latency_ms=None, raw=None)

    arm = LLMClosedLoopArm()
    tools = tools_for(cache)
    result = arm.plan(ArmRequest(scenario=scenario, sample_index=0, max_rounds=2,
                                 provider=GarbageThenValidProvider()), tools)
    assert len(result.rounds) == 2
    assert result.rounds[0].parse_error is not None
    # the repair round saw the corrective feedback and the frozen snapshot
    feedback = result.rounds[1].messages[3]['content']
    assert 'not a valid plan JSON' in feedback
    assert scenario.reference_time_utc in result.rounds[1].messages[1]['content']
    assert result.failure_kind is None


def test_llm_closed_loop_respects_max_rounds_one(scenario, cache, mock_provider):
    arm = LLMClosedLoopArm()
    tools = tools_for(cache)
    result = arm.plan(ArmRequest(scenario=scenario, sample_index=0, max_rounds=1,
                                 provider=mock_provider), tools)
    assert len(result.rounds) == 1
    # round 0 is the invalid variant: no valid candidate -> the last candidate
    # is submitted and flagged as a gate failure (fallback follows in the runner)
    assert result.failure_kind == FAILURE_GATE
    assert result.final_blocks is not None


def test_llm_closed_loop_provider_error_aborts_loop(scenario, cache):
    tools = tools_for(cache)

    class FailingProvider:
        name = 'failing'

        def complete(self, messages, *, key):
            raise ProviderError('boom')

    result = LLMClosedLoopArm().plan(ArmRequest(scenario=scenario, sample_index=0,
                                                max_rounds=3,
                                                provider=FailingProvider()), tools)
    assert result.failure_kind == FAILURE_PROVIDER_ERROR
    assert len(result.rounds) == 1
    assert result.final_blocks is None
