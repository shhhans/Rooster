"""Deterministic offline oracle/mock provider for the landscape suite.

Re-exports the repository's existing live ``MiniMaxChatProvider`` so callers
inject either offline mock or live MiniMax through the same provider seam.
"""
import json

from rooster_eval.ablation.provider import (MiniMaxChatProvider, ProviderError,
                                            ProviderResponse)

MOCK_MODEL_NAME = 'mock-landscape-oracle-v1'


def mock_usage():
    """Unknown mock token usage preserved honestly as None (never 0)."""
    return {'prompt_tokens': None, 'completion_tokens': None,
            'total_tokens': None}


def _tool_response(model, case_id, turn_index, calls):
    tool_calls = []
    for index, call in enumerate(calls):
        arguments = call.get('arguments') or {}
        if isinstance(arguments, str):
            arguments_text = arguments
        else:
            arguments_text = json.dumps(
                arguments, sort_keys=True, separators=(',', ':'),
                ensure_ascii=False)
        tool_calls.append({
            'id': f'mock-call-{case_id}-{turn_index}-{index}',
            'type': 'function',
            'function': {'name': call['name'],
                         'arguments': arguments_text},
        })
    message = {'role': 'assistant', 'content': None,
               'tool_calls': tool_calls}
    raw = {'model': model,
           'choices': [{'message': message, 'finish_reason': 'tool_calls'}]}
    return ProviderResponse(content=None, finish_reason='tool_calls',
                            model=model, usage=mock_usage(), latency_ms=None,
                            raw=raw, attempts=1)


def _text_response(model, content):
    message = {'role': 'assistant', 'content': content}
    raw = {'model': model,
           'choices': [{'message': message, 'finish_reason': 'stop'}]}
    return ProviderResponse(content=content, finish_reason='stop',
                            model=model, usage=mock_usage(), latency_ms=None,
                            raw=raw, attempts=1)


class OracleMockProvider:
    """Deterministic zero-network oracle driven by each case's oracle script."""

    name = 'mock'

    def __init__(self, suite, model: str | None = None):
        self._suite = suite
        self.model = model or MOCK_MODEL_NAME

    @property
    def ready(self) -> bool:
        return True

    def complete(self, messages, *, key, tools=None, tool_choice=None):
        case_id = key[0] if isinstance(key, (tuple, list)) and key else None
        if case_id is None:
            raise ValueError(
                'oracle mock provider requires key=(case_id, ...)')
        case = self._suite.case(case_id)
        turn_index = sum(1 for message in messages
                         if message.get('role') == 'assistant')
        script = list(case.oracle_script)
        if turn_index >= len(script):
            step = {'content': '{"completed":true}'}
        else:
            step = script[turn_index]
        if step.get('tool_calls'):
            return _tool_response(
                self.model, case_id, turn_index, step['tool_calls'])
        return _text_response(self.model, str(step.get('content') or ''))


__all__ = [
    'MOCK_MODEL_NAME', 'MiniMaxChatProvider', 'OracleMockProvider',
    'ProviderError', 'ProviderResponse', 'mock_usage',
]
