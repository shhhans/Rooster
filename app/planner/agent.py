"""Bounded 6-tool Scheduling Agent over ``PlannerToolSession``.

The agent runs an OpenAI-compatible tool-calling loop with a configurable
``max_steps`` bound (default 6).  Providers are pluggable: the production
``OpenAICompatibleProvider`` reuses the repo MiniMax/OpenAI protocol
conventions (``MINIMAX_API_KEY`` from the environment only), while
``MockProvider`` is fully deterministic and makes zero network calls.

The production system prompt enforces the MVP behavioral rules: no
clarification flow, flexible Commitments for rough personal activities,
``modify_landscape`` for independent soft preferences, ``modify_sleep`` for
explicit sleep-block drafts/pins, and ``search`` to produce the proposed
Sleep Plan.  Internal Waking Landscape terrain is never surfaced in the final
user-facing reply.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime, timedelta, timezone
import inspect
import json
import os
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from app.contracts.time import dt, stamp
from .tools import (
    PLANNER_TOOL_SCHEMAS,
    PlannerToolSession,
    TOOL_NAMES,
    get_tool_schemas,
)

__all__ = [
    'DEFAULT_MAX_STEPS',
    'PRODUCTION_SYSTEM_PROMPT',
    'RUNTIME_CONTEXT_PREFIX',
    'AgentProviderError',
    'ProviderCompletion',
    'SchedulingAgent',
    'AgentResult',
    'OpenAICompatibleProvider',
    'MockProvider',
    'build_default_provider',
    'run_scheduling_agent',
]

DEFAULT_MAX_STEPS = 6
RUNTIME_CONTEXT_PREFIX = 'ROOSTER_RUNTIME_CONTEXT: '
DEFAULT_MODEL = 'MiniMax-M3.1-Flash'
DEFAULT_BASE_URL = 'https://api.minimax.cn/v1'

PRODUCTION_SYSTEM_PROMPT = """You are Rooster's Scheduling Agent. You help the user schedule personal activities and sleep through the six deterministic tools.

MVP behavioral rules (mandatory):
1. There is no clarification flow in the MVP. If the user gives a rough window, concretize a reasonable exact window yourself and create a flexible Commitment immediately instead of asking follow-up questions.
2. Use modify_commitment only when the user describes a real personal activity or event to place on their calendar (for example a workout, appointment, meeting, or other named activity). Normal adjustable activities are timing="flexible". Only explicit immovable appointments are timing="fixed". Choose a target_pct in [0, 200] to express relative importance; the linked peak shape is fixed (tau = 0.5h) by the system, never choose slope or tau.
3. Pure preferences are not Commitments and must never create a fake activity title. Use modify_landscape for a pure alertness/focus or rest/nap-opportunity preference: write an independent named pull over the user's stated window with a valley target_pct below 100 for rest or nap opportunities, or a peak target_pct above 100 for alertness or focus (for example around 30 for a gentle valley or 170 for a strong peak). Use modify_landscape only for such independent soft scheduling preferences that are not attached to one activity.
4. Use modify_sleep only for explicit sleep-block drafts or pins the user requested, such as asking to set, move, shorten, extend, or lock a specific sleep block. Never call modify_sleep for a flexible "good window to fit in a nap if needed" or other soft daytime preference; route those to modify_landscape instead. Pinned sleep blocks must never be silently moved or dropped.
5. Default all wall-clock dates and times to the user's Home Port timezone (profile.home_timezone from observe) unless the user explicitly names another timezone or supplies an explicit UTC offset. Resolve relative words such as today, tomorrow, and weekdays against the reference time in that Home Port local calendar, not UTC and not an aircraft's current route timezone.
6. When modify_commitment rejects a request because it conflicts with a Duty, Flight, Commute, or fixed Commitment, stop immediately and explain the conflict honestly in plain user-facing language (mention the duty/flight/commute/fixed overlap and that nothing was changed). Do not call search after a rejection, do not silently move the activity, and never fabricate unrequested fallback Commitments on another day or time.
7. modify_commitment automatically creates, moves, and deletes the Commitment's own linked peak. Never use modify_landscape to edit, move, or delete a Commitment-linked peak. Pre-existing independent modify_landscape pulls belong to separate user preferences: never edit, move, reset, or delete them unless the user explicitly asks to change that independent preference. Rescheduling or canceling a Commitment must leave independent pulls untouched.
8. Run search to produce the proposed Sleep Plan after changing facts or preferences, and do not invent sleep times yourself. Once all requested edits are complete, run search once on the final state to obtain a valid conflict-free Sleep Plan and then finish immediately with a concise plain-language summary. Never re-run search repeatedly on an unchanged state and never inflate search budgets in a loop; if state has not changed since a valid search, stop and report the current plan.
9. You may call observe first to understand the existing timeline and sleep plan, and inspect_landscape when you need terrain detail for your own decision.
10. Never mention or expose internal Waking Landscape curves, pulls, weights, target_pct values, tau_hours, or terrain diagnostics in your final user-facing response. The final response should only summarize the proposed activity changes and Sleep Plan in plain user-facing language.
11. Call tools in valid JSON matching their schemas. When you are done, respond with a concise final message and no further tool calls.
"""


class AgentProviderError(RuntimeError):
    """A provider failure that is safe to surface as an upstream error."""


@dataclass
class ProviderCompletion:
    content: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: Optional[str] = None
    model: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    raw: Any = None
    attempts: int = 1


@dataclass
class AgentResult:
    content: str
    messages: List[Dict[str, Any]]
    steps: int
    stop_reason: str
    tool_trace: List[Dict[str, Any]]
    tool_results: List[Dict[str, Any]]
    model: Optional[str] = None


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _normalize_tool_calls(raw_calls: Any) -> List[Dict[str, Any]]:
    if not raw_calls:
        return []
    if isinstance(raw_calls, Mapping):
        raw_calls = [raw_calls]
    if not isinstance(raw_calls, Iterable) or isinstance(raw_calls, (str, bytes)):
        return []
    normalized: List[Dict[str, Any]] = []
    for index, raw in enumerate(raw_calls):
        if isinstance(raw, Mapping):
            if isinstance(raw.get('function'), Mapping):
                function = dict(raw['function'])
                call_id = raw.get('id') or f"call-{index + 1}"
            else:
                function = dict(raw)
                call_id = raw.get('id') or f"call-{index + 1}"
            name = function.get('name')
            arguments = function.get('arguments', {})
        else:
            name = getattr(raw, 'name', None)
            arguments = getattr(raw, 'arguments', {})
            call_id = getattr(raw, 'id', None) or f"call-{index + 1}"
        if not isinstance(name, str) or not name:
            continue
        if isinstance(arguments, str):
            arguments_text = arguments
        elif arguments is None:
            arguments_text = '{}'
        else:
            arguments_text = _json_dumps(arguments)
        normalized.append({
            'id': str(call_id),
            'type': 'function',
            'function': {'name': name, 'arguments': arguments_text},
        })
    return normalized


def _message_from_entry(entry: Any) -> Dict[str, Any]:
    if isinstance(entry, Mapping):
        if isinstance(entry.get('message'), Mapping):
            message = dict(entry['message'])
            if 'choices' in entry and isinstance(entry.get('choices'), list):
                return message
            return message
        return dict(entry)
    message = getattr(entry, 'message', None)
    if isinstance(message, Mapping):
        return dict(message)
    return {}


def _completion_from_any(value: Any, *, default_model: Optional[str] = None
                         ) -> ProviderCompletion:
    if isinstance(value, ProviderCompletion):
        value.tool_calls = _normalize_tool_calls(value.tool_calls)
        return value
    if isinstance(value, str):
        return ProviderCompletion(content=value, finish_reason='stop',
                                  model=default_model)
    raw = value
    message: Dict[str, Any] = {}
    finish_reason = None
    model = default_model
    usage = None
    attempts = 1
    if isinstance(value, Mapping):
        choices = value.get('choices')
        if isinstance(choices, list) and choices:
            first = choices[0] if isinstance(choices[0], Mapping) else {}
            message = dict(first.get('message') or {})
            finish_reason = first.get('finish_reason')
            model = value.get('model') or model
            usage = value.get('usage')
        elif isinstance(value.get('message'), Mapping):
            message = dict(value['message'])
            finish_reason = value.get('finish_reason')
            model = value.get('model') or model
            usage = value.get('usage')
        else:
            message = dict(value)
            finish_reason = value.get('finish_reason')
            model = value.get('model') or model
            usage = value.get('usage')
    else:
        content = getattr(value, 'content', None)
        tool_calls = getattr(value, 'tool_calls', None)
        finish_reason = getattr(value, 'finish_reason', None)
        model = getattr(value, 'model', None) or model
        usage = getattr(value, 'usage', None)
        attempts = int(getattr(value, 'attempts', 1) or 1)
        if tool_calls is None:
            raw_body = getattr(value, 'raw', None)
            if isinstance(raw_body, Mapping):
                nested = _completion_from_any(raw_body, default_model=model)
                if nested.tool_calls or nested.content is not None:
                    return nested
        message = {'role': 'assistant', 'content': content}
        if tool_calls:
            message['tool_calls'] = tool_calls
    tool_calls = _normalize_tool_calls(
        message.get('tool_calls') or message.get('tool_call'))
    content = message.get('content')
    if content is not None and not isinstance(content, str):
        content = str(content)
    if finish_reason is None:
        finish_reason = 'tool_calls' if tool_calls else 'stop'
    return ProviderCompletion(
        content=content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        model=model,
        usage=usage if isinstance(usage, Mapping) else None,
        raw=raw,
        attempts=attempts,
    )


class OpenAICompatibleProvider:
    """Minimal OpenAI-compatible chat-completions client for the agent.

    Reads ``MINIMAX_API_KEY`` from the environment only; ``MINIMAX_BASE_URL``
    and ``MINIMAX_MODEL`` follow the repository provider conventions.
    """

    name = 'minimax'

    def __init__(self, *, model: Optional[str] = None,
                 api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 timeout_seconds: Optional[float] = None,
                 max_completion_tokens: Optional[int] = None,
                 transport: Any = None):
        self.model = model or os.environ.get('MINIMAX_MODEL') or DEFAULT_MODEL
        self.api_key = api_key if api_key is not None else os.environ.get('MINIMAX_API_KEY')
        self.base_url = (base_url or os.environ.get('MINIMAX_BASE_URL')
                         or DEFAULT_BASE_URL).rstrip('/')
        self.timeout_seconds = (timeout_seconds if timeout_seconds is not None
                                else float(os.environ.get('MINIMAX_TIMEOUT_SECONDS', 240.0)))
        self.max_completion_tokens = (max_completion_tokens
                                      or int(os.environ.get('MINIMAX_MAX_COMPLETION_TOKENS', 16384)))
        self._transport = transport

    @property
    def ready(self) -> bool:
        return bool(self.api_key)

    def complete(self, messages: Sequence[Mapping[str, Any]], *,
                 key: Any = None, tools: Optional[Sequence[Mapping[str, Any]]] = None,
                 tool_choice: Any = None) -> ProviderCompletion:
        import httpx
        if not self.api_key:
            raise AgentProviderError('MINIMAX_API_KEY is not set; no HTTP request sent')
        payload: Dict[str, Any] = {
            'model': self.model,
            'messages': list(messages),
            'temperature': 1.0,
            'max_completion_tokens': self.max_completion_tokens,
            'stream': False,
        }
        if tools is not None:
            payload['tools'] = list(tools)
            payload['tool_choice'] = tool_choice if tool_choice is not None else 'auto'
        try:
            with httpx.Client(timeout=self.timeout_seconds,
                              transport=self._transport) as client:
                response = client.post(
                    f'{self.base_url}/chat/completions',
                    content=_json_dumps(payload).encode('utf-8'),
                    headers={'Authorization': f'Bearer {self.api_key}',
                             'Content-Type': 'application/json'})
        except Exception as exc:
            raise AgentProviderError(f'provider transport failure: {type(exc).__name__}') from None
        if response.status_code != 200:
            raise AgentProviderError(f'provider HTTP {response.status_code}')
        try:
            body = response.json()
        except ValueError as exc:
            raise AgentProviderError('provider returned invalid JSON') from None
        completion = _completion_from_any(body, default_model=self.model)
        completion.raw = body
        return completion


class MockProvider:
    """Deterministic zero-network provider for offline tests.

    ``turns`` / ``script`` / ``responses`` accepts an explicit list of turns.
    Each turn may be:
    - a mapping with ``tool_calls`` (each item ``{'name': ..., 'arguments': ...}``
      or an OpenAI ``function`` object), a single ``tool_call``, or ``content``;
    - a list of tool-call mappings;
    - an assistant content string (final response);
    - a callable receiving ``{'messages', 'tools', 'index'}``.

    With no scripted turns, the provider deterministically handles a simple
    natural-language request such as the MVP gym example: observe, create a
    flexible gym Commitment, pin an afternoon sleep block, search, then reply.
    """

    name = 'mock'

    def __init__(self, turns: Optional[Sequence[Any]] = None, *,
                 script: Optional[Sequence[Any]] = None,
                 responses: Optional[Sequence[Any]] = None,
                 model: Optional[str] = None,
                 final_message: Optional[str] = None,
                 handler: Optional[Callable[..., Any]] = None):
        chosen = turns if turns is not None else (
            script if script is not None else responses)
        self._turns: List[Any] = list(chosen) if chosen is not None else []
        self.model = model or 'mock-scheduler-deterministic-v1'
        self.final_message = final_message
        self._handler = handler

    @property
    def ready(self) -> bool:
        return True

    def _turn_from_spec(self, spec: Any) -> ProviderCompletion:
        if isinstance(spec, ProviderCompletion):
            return _completion_from_any(spec, default_model=self.model)
        if isinstance(spec, str):
            return ProviderCompletion(content=spec, finish_reason='stop',
                                      model=self.model, usage=None, raw=None)
        if isinstance(spec, (list, tuple)):
            calls = _normalize_tool_calls(list(spec))
            return ProviderCompletion(
                content=None, tool_calls=calls,
                finish_reason='tool_calls' if calls else 'stop',
                model=self.model, usage=None, raw=None)
        if isinstance(spec, Mapping):
            if 'choices' in spec:
                return _completion_from_any(spec, default_model=self.model)
            if isinstance(spec.get('message'), Mapping):
                spec = spec['message']
            if spec.get('tool_calls') is not None or spec.get('tool_call') is not None:
                raw_calls = spec.get('tool_calls')
                if raw_calls is None:
                    raw_calls = spec.get('tool_call')
                calls = _normalize_tool_calls(raw_calls)
                content = spec.get('content')
                return ProviderCompletion(
                    content=content if isinstance(content, str) else None,
                    tool_calls=calls,
                    finish_reason='tool_calls' if calls else 'stop',
                    model=self.model, usage=None, raw=None)
            if 'name' in spec and ('arguments' in spec or 'function' in spec):
                calls = _normalize_tool_calls([spec])
                return ProviderCompletion(
                    content=None, tool_calls=calls, finish_reason='tool_calls',
                    model=self.model, usage=None, raw=None)
            if 'content' in spec:
                content = spec.get('content')
                return ProviderCompletion(
                    content=content if isinstance(content, str) else (
                        None if content is None else str(content)),
                    tool_calls=[], finish_reason='stop',
                    model=self.model, usage=None, raw=None)
        return _completion_from_any(spec, default_model=self.model)

    @staticmethod
    def _runtime_context(messages: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        for message in messages:
            if message.get('role') != 'system':
                continue
            content = message.get('content')
            if isinstance(content, str) and content.startswith(RUNTIME_CONTEXT_PREFIX):
                try:
                    parsed = json.loads(content[len(RUNTIME_CONTEXT_PREFIX):])
                    if isinstance(parsed, dict):
                        return parsed
                except ValueError:
                    continue
        return {}

    @staticmethod
    def _last_user_text(messages: Sequence[Mapping[str, Any]]) -> str:
        for message in reversed(messages):
            if message.get('role') == 'user':
                content = message.get('content')
                return content if isinstance(content, str) else str(content or '')
        return ''

    def _default_turns(self, messages: Sequence[Mapping[str, Any]]) -> List[Any]:
        context = self._runtime_context(messages)
        text = self._last_user_text(messages)
        lowered = text.lower()
        reference = dt(context.get('reference_time_utc') or datetime.now(timezone.utc))
        timezone_name = str(context.get('timezone') or 'UTC')
        try:
            zone = ZoneInfo(timezone_name)
        except Exception:
            zone = ZoneInfo('UTC')
        local_ref = reference.astimezone(zone)
        if any(token in text for token in ('明天', 'tomorrow')) or 'tomorrow' in lowered:
            target_date = local_ref.date() + timedelta(days=1)
        elif any(token in text for token in ('今天', 'today')) or 'today' in lowered:
            target_date = local_ref.date()
        else:
            target_date = local_ref.date()
            if local_ref.hour >= 15:
                target_date = target_date + timedelta(days=1)
        if any(token in lowered for token in (
                '健身', 'gym', 'workout', 'work out', 'exercise')):
            title = 'gym'
        elif any(token in lowered for token in ('会议', 'meeting')):
            title = 'meeting'
        else:
            title = 'activity'

        def local_utc(hour: int, minute: int = 0) -> str:
            local = datetime(target_date.year, target_date.month, target_date.day,
                             tzinfo=zone) + timedelta(hours=hour, minutes=minute)
            return stamp(local)

        activity_start = local_utc(15, 0)
        activity_end = local_utc(16, 0)
        sleep_start = local_utc(14, 0)
        sleep_end = local_utc(15, 30)
        final_text = self.final_message or (
            f'已为你在 {activity_start} 至 {activity_end} 创建灵活日程「{title}」，'
            '并生成更新后的睡眠计划供你确认。')
        return [
            {'tool_calls': [{'name': 'observe', 'arguments': {}}]},
            {'tool_calls': [{
                'name': 'modify_commitment',
                'arguments': {
                    'action': 'create',
                    'title': title,
                    'timing': 'flexible',
                    'start_utc': activity_start,
                    'end_utc': activity_end,
                    'target_pct': 150,
                },
            }]},
            {'tool_calls': [{
                'name': 'modify_sleep',
                'arguments': {
                    'blocks': [{
                        'block_id': 'sleep-plan-1',
                        'start_utc': sleep_start,
                        'end_utc': sleep_end,
                        'role': 'main',
                    }],
                    'pinned_block_ids': ['sleep-plan-1'],
                },
            }]},
            {'tool_calls': [{
                'name': 'search',
                'arguments': {'max_evaluations': 40, 'refine_evaluations': 6},
            }]},
            final_text,
        ]

    def complete(self, messages: Sequence[Mapping[str, Any]], *,
                 key: Any = None, tools: Optional[Sequence[Mapping[str, Any]]] = None,
                 tool_choice: Any = None) -> ProviderCompletion:
        index = sum(1 for message in messages if message.get('role') == 'assistant')
        if self._handler is not None:
            result = self._handler(messages=messages, tools=tools, index=index)
            completion = self._turn_from_spec(result)
            completion.raw = {'mock': True}
            return completion
        if self._turns:
            if index < len(self._turns):
                spec = self._turns[index]
                if callable(spec):
                    spec = spec(messages=messages, tools=tools, index=index)
                completion = self._turn_from_spec(spec)
                completion.raw = {'mock': True}
                return completion
            final_text = self.final_message or 'The schedule proposal is ready for your review.'
            return ProviderCompletion(content=final_text, finish_reason='stop',
                                      model=self.model, raw={'mock': True})
        turns = self._default_turns(messages)
        if index < len(turns):
            spec = turns[index]
            if callable(spec):
                spec = spec(messages=messages, tools=tools, index=index)
            completion = self._turn_from_spec(spec)
            completion.raw = {'mock': True}
            return completion
        final_text = self.final_message or 'The schedule proposal is ready for your review.'
        return ProviderCompletion(content=final_text, finish_reason='stop',
                                  model=self.model, raw={'mock': True})


def build_default_provider() -> Any:
    """Production default: MiniMax when a key exists, offline mock otherwise."""
    provider = OpenAICompatibleProvider()
    if provider.ready:
        return provider
    return MockProvider()


def _invoke_provider(provider: Any, messages: List[Dict[str, Any]], *,
                     key: Any, tools: List[Dict[str, Any]]) -> Any:
    method = getattr(provider, 'complete', None)
    if method is None:
        method = getattr(provider, 'chat', None)
    if method is None:
        raise AgentProviderError('provider must expose a complete(messages, ...) method')
    kwargs: Dict[str, Any] = {}
    try:
        signature = inspect.signature(method)
        accepts_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in signature.parameters.values())
        names = set(signature.parameters)
        for name, value in (('key', key), ('tools', tools), ('tool_choice', 'auto')):
            if accepts_var_kw or name in names:
                kwargs[name] = value
    except (TypeError, ValueError):
        kwargs = {'key': key, 'tools': tools, 'tool_choice': 'auto'}
    return method(messages, **kwargs)


def _parse_arguments(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if raw is None:
        return {}
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError('tool arguments must be a JSON object')
        return parsed
    raise ValueError('tool arguments must be a JSON object or string')


def _canonical_state_value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _canonical_state_value(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, Mapping):
        return {
            str(key): _canonical_state_value(item)
            for key, item in sorted(value.items(),
                                    key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_state_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _session_state_fingerprint(session: PlannerToolSession) -> str:
    """Deterministic fingerprint of the session state consulted by ``search``."""
    return _json_dumps({
        'draft_revision': getattr(session, 'draft_revision', None),
        'landscape': _canonical_state_value(
            getattr(session, 'landscape', None)),
        'sleep_draft': _canonical_state_value(
            getattr(session, 'sleep_draft', None)),
    })


def _fallback_summary_content(*, mutations_applied: bool,
                              mutation_rejected: bool) -> str:
    if mutation_rejected:
        if mutations_applied:
            return ('I could not apply the requested change because it '
                    'conflicts with your existing duty, flight, commute, or '
                    'fixed schedule; that rejected change was not applied, '
                    'and your sleep plan remains as previously proposed.')
        return ('I could not apply the requested change because it conflicts '
                'with your existing duty, flight, commute, or fixed schedule; '
                'nothing was changed and your sleep plan remains unchanged.')
    if mutations_applied:
        return ('I have applied the requested changes and refreshed your '
                'sleep plan for review.')
    return ('No schedule changes were applied; your current sleep plan is '
            'ready for review.')


_MUTATION_TOOLS = ('modify_commitment', 'modify_landscape', 'modify_sleep')
_CONFLICT_CODES = frozenset({
    'schedule_overlap',
    'fully_covered_by_hard_spans',
    'outside_personal_waking_domain',
    'commitment_linked_peak',
})


def _is_mutation_rejection(tool_name: str,
                           result: Mapping[str, Any]) -> bool:
    if tool_name not in _MUTATION_TOOLS:
        return False
    if result.get('ok') is not False:
        return False
    if result.get('status') == 'conflict':
        return True
    return (result.get('code') in _CONFLICT_CODES
            or result.get('conflict_code') in _CONFLICT_CODES)


def _mutation_applied(tool_name: str, result: Mapping[str, Any]) -> bool:
    if tool_name not in _MUTATION_TOOLS or result.get('ok') is not True:
        return False
    if tool_name == 'modify_sleep':
        return result.get('status') == 'sleep_draft_updated'
    return result.get('written') is True


class SchedulingAgent:
    """Bounded tool-calling Scheduling Agent over one planner session."""

    def __init__(self, provider: Any, *, max_steps: int = DEFAULT_MAX_STEPS,
                 system_prompt: str = PRODUCTION_SYSTEM_PROMPT,
                 tool_schemas: Optional[Sequence[Mapping[str, Any]]] = None):
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError('max_steps must be a positive integer')
        self.provider = provider
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.tool_schemas = (list(tool_schemas) if tool_schemas is not None
                             else get_tool_schemas())

    def run(self, session: PlannerToolSession, message: str, *,
            context: Any = None, memory: Any = None,
            key: Any = None) -> AgentResult:
        if not isinstance(session, PlannerToolSession):
            raise TypeError('session must be a PlannerToolSession')
        if not isinstance(message, str) or not message.strip():
            raise ValueError('message must be a non-empty string')
        runtime_context = {
            'reference_time_utc': session.reference_time_utc,
            'horizon_hours': session.horizon_hours,
            'horizon_end_utc': stamp(session.kernel.end),
            'timezone': session.timezone_name,
        }
        messages: List[Dict[str, Any]] = [
            {'role': 'system', 'content': self.system_prompt},
            {'role': 'system',
             'content': RUNTIME_CONTEXT_PREFIX + _json_dumps(runtime_context)},
        ]
        if context is not None:
            messages.append({
                'role': 'system',
                'content': 'User provided context (reference only): ' + _json_dumps(context),
            })
        if memory is not None:
            messages.append({
                'role': 'system',
                'content': 'User provided memory (reference only): ' + _json_dumps(memory),
            })
        messages.append({'role': 'user', 'content': message})

        tool_trace: List[Dict[str, Any]] = []
        tool_results: List[Dict[str, Any]] = []
        final_content: Optional[str] = None
        stop_reason = 'max_steps'
        steps = 0
        last_search_output_fingerprint: Optional[str] = None
        last_search_result: Optional[Dict[str, Any]] = None
        mutations_applied = False
        mutation_rejected = False
        provider_key = key if key is not None else ('schedule-agent', session.snapshot_id)
        for step in range(self.max_steps):
            steps = step + 1
            try:
                raw_completion = _invoke_provider(
                    self.provider, messages, key=provider_key,
                    tools=self.tool_schemas)
            except AgentProviderError:
                raise
            except Exception as exc:
                raise AgentProviderError('provider call failed') from exc
            completion = _completion_from_any(raw_completion)
            assistant_message: Dict[str, Any] = {
                'role': 'assistant',
                'content': completion.content,
            }
            if completion.tool_calls:
                assistant_message['tool_calls'] = completion.tool_calls
            messages.append(assistant_message)
            if not completion.tool_calls:
                final_content = (completion.content or '').strip() or None
                stop_reason = 'final'
                break
            redundant_search_this_step = False
            search_succeeded_this_step = False
            for call_index, call in enumerate(completion.tool_calls):
                function = call.get('function') or {}
                tool_name = str(function.get('name') or '')
                raw_args = function.get('arguments')
                call_id = str(call.get('id') or f'call-{step}-{call_index}')
                try:
                    arguments = _parse_arguments(raw_args)
                except (ValueError, json.JSONDecodeError) as exc:
                    result: Dict[str, Any] = {
                        'ok': False,
                        'tool': tool_name,
                        'status': 'invalid_arguments',
                        'error': f'invalid JSON arguments: {exc}',
                    }
                    arguments = {}
                else:
                    if tool_name not in TOOL_NAMES:
                        result = {
                            'ok': False,
                            'tool': tool_name,
                            'status': 'unknown_tool',
                            'error': f'unknown tool {tool_name!r}',
                        }
                    else:
                        state_before = _session_state_fingerprint(session)
                        if (
                            tool_name == 'search'
                            and last_search_output_fingerprint is not None
                            and state_before == last_search_output_fingerprint
                            and isinstance(last_search_result, Mapping)
                            and last_search_result.get('ok') is True
                            and last_search_result.get('main') is not None
                        ):
                            result = deepcopy(dict(last_search_result))
                            result['redundant_search'] = True
                            result['reused_previous_search'] = True
                            result['redundant_search_notice'] = (
                                'State is unchanged since the last successful '
                                'search; reuse the previous Sleep Plan and '
                                'finish with a concise summary.')
                            redundant_search_this_step = True
                            search_succeeded_this_step = True
                        else:
                            result = session.execute(tool_name, arguments)
                            if tool_name == 'search' \
                                    and isinstance(result, Mapping):
                                if result.get('ok') is True \
                                        and result.get('main') is not None:
                                    last_search_output_fingerprint = (
                                        _session_state_fingerprint(session))
                                    last_search_result = deepcopy(dict(result))
                                    search_succeeded_this_step = True
                                else:
                                    last_search_output_fingerprint = None
                                    last_search_result = None
                if isinstance(result, Mapping):
                    if _mutation_applied(tool_name, result):
                        mutations_applied = True
                    elif _is_mutation_rejection(tool_name, result):
                        mutation_rejected = True
                tool_results.append({
                    'step': step,
                    'tool': tool_name,
                    'arguments': arguments,
                    'result': result,
                })
                tool_trace.append({
                    'step': step,
                    'tool': tool_name,
                    'arguments': arguments,
                    'ok': bool(result.get('ok')),
                    'status': result.get('status'),
                })
                messages.append({
                    'role': 'tool',
                    'tool_call_id': call_id,
                    'name': tool_name,
                    'content': _json_dumps(result),
                })

            current_fingerprint = _session_state_fingerprint(session)
            fallback_summary = None
            if (
                redundant_search_this_step
                and last_search_output_fingerprint is not None
                and current_fingerprint == last_search_output_fingerprint
            ):
                fallback_summary = _fallback_summary_content(
                    mutations_applied=mutations_applied,
                    mutation_rejected=mutation_rejected)
            elif (
                step == self.max_steps - 1
                and search_succeeded_this_step
                and last_search_result is not None
                and last_search_result.get('ok') is True
                and last_search_result.get('main') is not None
                and last_search_output_fingerprint == current_fingerprint
            ):
                fallback_summary = _fallback_summary_content(
                    mutations_applied=mutations_applied,
                    mutation_rejected=mutation_rejected)
            if fallback_summary is not None:
                final_content = fallback_summary
                stop_reason = 'final'
                break

        if final_content is None:
            final_content = (
                'The schedule proposal is ready for your review. '
                'No further changes were requested.')
        return AgentResult(
            content=final_content,
            messages=messages,
            steps=steps,
            stop_reason=stop_reason,
            tool_trace=tool_trace,
            tool_results=tool_results,
            model=getattr(self.provider, 'model', None),
        )


def run_scheduling_agent(session: PlannerToolSession, message: str, *,
                         provider: Any = None,
                         max_steps: int = DEFAULT_MAX_STEPS,
                         context: Any = None, memory: Any = None) -> AgentResult:
    agent = SchedulingAgent(provider or build_default_provider(),
                            max_steps=max_steps)
    return agent.run(session, message, context=context, memory=memory)
