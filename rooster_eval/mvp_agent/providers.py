"""Deterministic offline oracle provider for the M4 six-tool suite.

The provider is driven only by the case's internal oracle script; it makes
zero network calls and records honest unknown usage fields (``None``, never
fabricated as 0).  The semantic ``case_id`` travels only in the out-of-band
provider correlation ``key`` and is never placed into serialized messages,
tools, or tool results.
"""
from __future__ import annotations

import json

from rooster_eval.ablation.provider import (MiniMaxChatProvider, ProviderError,
                                            ProviderResponse)

from .constants import MOCK_MODEL_NAME


def mock_usage():
    return {'prompt_tokens': None, 'completion_tokens': None,
            'total_tokens': None}


def _tool_response(model, case_id, turn_index, round_index, calls):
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
            'id': f'mvp-call-{turn_index}-{round_index}-{index}',
            'type': 'function',
            'function': {'name': call['name'],
                         'arguments': arguments_text},
        })
    message = {'role': 'assistant', 'content': None,
               'tool_calls': tool_calls}
    raw = {'model': model,
           'choices': [{'message': message,
                        'finish_reason': 'tool_calls'}]}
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
    """Deterministic zero-network oracle driven by each case's script."""

    name = 'mock'

    def __init__(self, suite, model: str | None = None):
        self._suite = suite
        self.model = model or MOCK_MODEL_NAME

    @property
    def ready(self) -> bool:
        return True

    def complete(self, messages, *, key, tools=None, tool_choice=None,
                 response_format=None):
        if not isinstance(key, (tuple, list)) or len(key) < 3 \
                or key[0] != 'mvp-agent':
            raise ValueError(
                'oracle mock provider requires key=(mvp-agent, case_id, turn)')
        case_id = str(key[1])
        turn_index = int(key[2])
        case = self._suite.case(case_id)
        if turn_index < 0 or turn_index >= len(case.oracle_turns):
            raise ValueError(f'unknown oracle turn {turn_index} for {case_id}')
        round_index = sum(1 for message in messages
                          if message.get('role') == 'assistant')
        script = list(case.oracle_turns[turn_index])
        if round_index >= len(script):
            step = {'content': 'The schedule is ready for review.'}
        else:
            step = script[round_index]
        if step.get('tool_calls'):
            return _tool_response(
                self.model, case_id, turn_index, round_index,
                step['tool_calls'])
        return _text_response(self.model, str(step.get('content') or ''))


__all__ = [
    'MOCK_MODEL_NAME', 'MiniMaxChatProvider', 'OracleMockProvider',
    'ProviderError', 'ProviderResponse', 'mock_usage',
]
