"""Deterministic offline oracle/mock provider for understanding v2."""
import json

from rooster_eval.ablation.provider import ProviderResponse

MOCK_MODEL_NAME = 'mock-understanding-oracle-v1'


def mock_usage():
    """Unknown mock token usage preserved honestly as ``None`` (never 0)."""
    return {'prompt_tokens': None, 'completion_tokens': None,
            'total_tokens': None}


def _observe_tool_call_response(model):
    call = {
        'id': 'mock-call-observe-1',
        'type': 'function',
        'function': {'name': 'observe', 'arguments': '{}'},
    }
    message = {'role': 'assistant', 'content': None, 'tool_calls': [call]}
    raw = {'model': model,
           'choices': [{'message': message, 'finish_reason': 'tool_calls'}]}
    return ProviderResponse(content=None, finish_reason='tool_calls',
                            model=model, usage=mock_usage(), latency_ms=None,
                            raw=raw, attempts=1)


def gold_batch_content(scenario_spec) -> str:
    """Canonical strict batch JSON built from the deterministic gold answers."""
    answers = [{
        'question_id': question.question_id,
        'answer': question.expected_answer,
        'evidence_event_ids': list(question.expected_evidence),
    } for question in scenario_spec.questions]
    return json.dumps({'answers': answers}, sort_keys=True,
                      separators=(',', ':'), ensure_ascii=False)


class OracleMockProvider:
    """Deterministic zero-network provider: calls observe, then answers gold.

    On the first turn (no tool result in the conversation yet) it emits one
    ``observe`` tool call; once a tool result is present it returns the exact
    strict batch JSON built from the suite's deterministic gold answers.
    """

    name = 'mock'

    def __init__(self, suite, model: str | None = None):
        self._suite = suite
        self.model = model or MOCK_MODEL_NAME

    @property
    def ready(self) -> bool:
        return True

    def complete(self, messages, *, key, tools=None, tool_choice=None):
        scenario_id = key[0] if isinstance(key, (tuple, list)) and key else None
        if scenario_id is None:
            raise ValueError('oracle mock provider requires key=(scenario_id, ...)')
        scenario = self._suite.scenario(scenario_id)
        has_tool_result = any(message.get('role') == 'tool'
                              for message in messages)
        if not has_tool_result:
            return _observe_tool_call_response(self.model)
        content = gold_batch_content(scenario)
        raw = {'model': self.model,
               'choices': [{'message': {'role': 'assistant',
                                        'content': content},
                            'finish_reason': 'stop'}]}
        return ProviderResponse(content=content, finish_reason='stop',
                                model=self.model, usage=mock_usage(),
                                latency_ms=None, raw=raw, attempts=1)
