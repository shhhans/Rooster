"""Provider-boundary request capture and anti-leak scanning.

The hook wraps any chat provider at the ``SchedulingAgent`` provider seam and
records the complete serialized payload that would be sent for every model
call: all messages (system, runtime context, user follow-ups, assistant tool
calls and tool success/error results), ``tools``, ``tool_choice`` and
``response_format``.  Failures and bounded retries are captured per attempt.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import inspect
import json
import re
from typing import Any, Callable, Iterable, Mapping, Sequence


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


@dataclass
class CapturedRequest:
    """One provider-boundary request attempt."""

    sequence: int
    turn_index: int
    round_index: int
    attempt: int
    payload: dict[str, Any]
    serialized: str
    response_model: str | None = None
    response_attempts: int | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            'sequence': self.sequence,
            'turn_index': self.turn_index,
            'round_index': self.round_index,
            'attempt': self.attempt,
            'payload': deepcopy(self.payload),
            'serialized': self.serialized,
            'response_model': self.response_model,
            'response_attempts': self.response_attempts,
            'error': self.error,
        }


@dataclass
class PayloadCapture:
    """Ordered collection of captured provider-boundary requests."""

    records: list[CapturedRequest] = field(default_factory=list)

    def add(self, record: CapturedRequest) -> CapturedRequest:
        record.sequence = len(self.records)
        self.records.append(record)
        return record

    def extend(self, records: Iterable[CapturedRequest]) -> None:
        for record in records:
            copy = CapturedRequest(
                sequence=0,
                turn_index=record.turn_index,
                round_index=record.round_index,
                attempt=record.attempt,
                payload=deepcopy(record.payload),
                serialized=record.serialized,
                response_model=record.response_model,
                response_attempts=record.response_attempts,
                error=record.error,
            )
            self.add(copy)

    def __len__(self) -> int:
        return len(self.records)

    def payloads(self) -> list[dict[str, Any]]:
        return [record.payload for record in self.records]


def _accepts_keyword(callable_obj: Any, name: str) -> bool:
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return True
    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return name in signature.parameters


class CapturingProvider:
    """Wrap a provider and capture every serialized request at its boundary."""

    def __init__(self, inner: Any, capture: PayloadCapture | None = None,
                 *, max_retries: int = 0,
                 retry_predicate: Callable[[BaseException], bool] | None = None):
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) \
                or max_retries < 0:
            raise ValueError('max_retries must be a non-negative integer')
        self.inner = inner
        self.capture = capture if capture is not None else PayloadCapture()
        self.max_retries = max_retries
        self.retry_predicate = retry_predicate or (lambda exc: True)
        self.name = getattr(inner, 'name', 'captured')
        self.model = getattr(inner, 'model', None)
        self._turn_index = 0
        self._round_index = 0

    @property
    def ready(self) -> bool:
        return bool(getattr(self.inner, 'ready', True))

    def begin_turn(self, turn_index: int) -> None:
        self._turn_index = int(turn_index)
        self._round_index = 0

    def _payload(self, messages: Sequence[Mapping[str, Any]],
                 tools: Sequence[Mapping[str, Any]] | None,
                 tool_choice: Any, response_format: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            'messages': _jsonable(list(messages)),
            'tools': _jsonable(None if tools is None else list(tools)),
            'tool_choice': _jsonable(tool_choice),
            'response_format': _jsonable(response_format),
        }
        model = getattr(self.inner, 'model', None)
        if model is not None:
            payload['model'] = str(model)
        return payload

    def complete(self, messages, *, key=None, tools=None, tool_choice=None,
                 response_format=None):
        base_call = getattr(self.inner, 'complete', None)
        if base_call is None:
            base_call = getattr(self.inner, 'chat', None)
        if base_call is None:
            raise RuntimeError(
                'provider must expose a complete(messages, ...) method')
        round_index = self._round_index
        attempt = 0
        while True:
            attempt += 1
            payload = self._payload(
                messages, tools, tool_choice, response_format)
            serialized = _json_dumps(payload)
            kwargs: dict[str, Any] = {
                'key': key,
                'tools': tools,
                'tool_choice': tool_choice,
            }
            if response_format is not None and _accepts_keyword(
                    base_call, 'response_format'):
                kwargs['response_format'] = response_format
            try:
                response = base_call(messages, **kwargs)
            except Exception as exc:
                self.capture.add(CapturedRequest(
                    sequence=0,
                    turn_index=self._turn_index,
                    round_index=round_index,
                    attempt=attempt,
                    payload=payload,
                    serialized=serialized,
                    error=f'{type(exc).__name__}: {exc}',
                ))
                if attempt <= self.max_retries \
                        and self.retry_predicate(exc):
                    continue
                raise
            self.capture.add(CapturedRequest(
                sequence=0,
                turn_index=self._turn_index,
                round_index=round_index,
                attempt=attempt,
                payload=payload,
                serialized=serialized,
                response_model=getattr(response, 'model', None),
                response_attempts=getattr(response, 'attempts', 1),
            ))
            self._round_index += 1
            return response


def _iter_strings(value: Any, path: str = '$') -> Iterable[tuple[str, str]]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _iter_strings(item, f'{path}.{key}')
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _iter_strings(item, f'{path}[{index}]')
    elif isinstance(value, str):
        yield path, value
    elif value is not None:
        yield path, str(value)


def _compact(text: str) -> str:
    return re.sub(r'\s+', '', text.lower())


def leak_tokens_for_suite(suite: Any) -> list[str]:
    """Static leak tokens plus every semantic case/scenario id in the suite."""
    from .constants import BASE_PAYLOAD_LEAK_TOKENS

    tokens = list(BASE_PAYLOAD_LEAK_TOKENS)
    seen = {token.lower() for token in tokens}
    for case in getattr(suite, 'cases', ()):
        for token in (case.case_id, case.scenario_id):
            lowered = str(token).lower()
            if lowered and lowered not in seen:
                seen.add(lowered)
                tokens.append(str(token))
    return tokens


def scan_payload(payload: Mapping[str, Any],
                 forbidden_tokens: Sequence[str]) -> list[dict[str, Any]]:
    """Return every forbidden-token finding in one serialized payload."""
    findings: list[dict[str, Any]] = []
    serialized = _json_dumps(payload)
    lowered = serialized.lower()
    compact = _compact(serialized)
    string_entries = list(_iter_strings(payload))
    for token in forbidden_tokens:
        token_text = str(token)
        token_lower = token_text.lower()
        token_compact = _compact(token_text)
        if not token_lower:
            continue
        hit_paths = [
            path for path, text in string_entries
            if token_lower in text.lower()
            or (token_compact and token_compact in _compact(text))
        ]
        if token_lower in lowered or (token_compact and token_compact in compact) \
                or hit_paths:
            # Prefer precise nested string paths when available.
            paths = sorted(set(hit_paths)) or ['$serialized']
            for path in paths[:4]:
                findings.append({
                    'token': token_text,
                    'path': path,
                })
    return findings


def scan_capture(capture: PayloadCapture | Sequence[CapturedRequest],
                 forbidden_tokens: Sequence[str]) -> list[dict[str, Any]]:
    """Scan every captured request payload and attach turn/round context."""
    records = capture.records if isinstance(capture, PayloadCapture) else capture
    findings: list[dict[str, Any]] = []
    for record in records:
        for finding in scan_payload(record.payload, forbidden_tokens):
            findings.append({
                **finding,
                'sequence': record.sequence,
                'turn_index': record.turn_index,
                'round_index': record.round_index,
                'attempt': record.attempt,
            })
    return findings
