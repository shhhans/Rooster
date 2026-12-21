"""LLM provider abstraction: deterministic Mock/Dry-Run + live MiniMax chat.

``MockLLMProvider`` is fully deterministic (zero network, zero API key) and
covers the real harness branches: gate-valid plans, gate-failing plans (for
Fallback / Common Valid Subset / failure breakdown) and the ``rooster_full``
first-round-invalid -> tool-repaired-valid closed loop.

``MiniMaxChatProvider`` performs one non-streaming OpenAI-compatible chat
completion per call against the MiniMax endpoint (repo convention:
``https://api.minimax.cn/v1/chat/completions`` as in ``app/planning/provider.py``,
model ``MiniMax-M3.1-Flash`` via ``MINIMAX_API_KEY``; ``MINIMAX_BASE_URL``
overrides the endpoint). The API key is only read from the
environment, never logged, never persisted, and redacted from errors.
Provider usage counters are preserved verbatim: unknown fields stay ``None``
and are never fabricated as 0.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import os
import re
import time
from typing import Any

from .fixtures import Scenario
from .extractor import canonical_bytes

DEFAULT_ABLATION_MODEL = 'MiniMax-M3.1-Flash'
#: Aligned with the repo's existing planning client convention
#: (``app/planning/provider.py`` posts to ``https://api.minimax.cn/v1/chat/completions``);
#: ``MINIMAX_BASE_URL`` keeps an explicit override.
DEFAULT_BASE_URL = 'https://api.minimax.cn/v1'
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_COMPLETION_TOKENS = 16384

MOCK_MODEL_NAME = 'mock-scheduler-deterministic-v1'

#: Main-sleep pieces shorter than this are dropped by the mock's habitual
#: placement (a 2 h floor keeps the predicted SOL/SE inside the NSF band).
_MOCK_MIN_PIECE_HOURS = 2.0

#: Extra hours the mock's over-long invalid variant appends to the first
#: block, guaranteeing an Eq 17 (planned > spontaneous duration) gate failure.
_MOCK_OVERLONG_EXTRA_HOURS = 2.5


class ProviderError(RuntimeError):
    """Provider/workflow failure that is safe to record in traces."""


@dataclass(frozen=True)
class ProviderResponse:
    """One completion. Unknown provider facts are ``None``, never 0."""
    content: str | None
    finish_reason: str | None
    model: str | None
    usage: dict | None
    latency_ms: int | None
    raw: dict | None


def _redact(text, secret):
    if secret:
        text = text.replace(secret, '[REDACTED]')
    text = re.sub(r'(?i)(authorization\s*[:=]\s*bearer\s+)\S+', r'\1[REDACTED]', text)
    return text


class MockLLMProvider:
    """Deterministic offline stand-in for any chat provider (no network)."""

    name = 'mock'

    def __init__(self, scenarios: dict[str, Scenario], model: str = MOCK_MODEL_NAME):
        self._scenarios = dict(scenarios)
        self.model = model

    def complete(self, messages, *, key) -> ProviderResponse:
        scenario_id, arm, sample_index, round_index = key
        scenario = self._scenarios.get(scenario_id)
        if scenario is None:
            raise ProviderError(f'mock provider has no scenario {scenario_id!r}')
        blocks = mock_blocks(scenario, arm, sample_index, round_index)
        content = json.dumps({'sleep_blocks': blocks}, sort_keys=True,
                             separators=(',', ':'), ensure_ascii=False)
        usage = {'prompt_tokens': None, 'completion_tokens': None, 'total_tokens': None}
        return ProviderResponse(content=content, finish_reason='stop', model=self.model,
                                usage=usage, latency_ms=None, raw=None)


# ---------------------------------------------------------------------------
# Deterministic mock plan construction
# ---------------------------------------------------------------------------

def _habit_clocks(profile):
    bed = profile.get('habit_bed_local', profile.get('preferred_sleep_start_hour', 23))
    wake = profile.get('habit_wake_local', 7)
    return bed, wake


def _clock_hours(value):
    if isinstance(value, str):
        hours, minutes = value.split(':')
        return int(hours) + int(minutes) / 60.0
    return float(value)


def _local_instant_utc(day, hour, zone_name):
    from zoneinfo import ZoneInfo
    hour_int = int(hour)
    minute = int(round((hour - hour_int) * 60.0))
    local = datetime(day.year, day.month, day.day, hour_int % 24, minute,
                     tzinfo=ZoneInfo(zone_name))
    if hour_int >= 24:
        local += timedelta(days=1)
    return local.astimezone(timezone.utc)


def _free_spans(scenario: Scenario):
    """Free (non-duty) spans of the 120 h planning window, as UTC datetimes."""
    from app.contracts.time import merge
    from datetime import datetime as _dt
    t0 = _dt.fromisoformat(scenario.reference_time_utc.replace('Z', '+00:00'))
    end = t0 + timedelta(hours=scenario.horizon_hours)
    duty_spans = [(_dt.fromisoformat(d['start_utc'].replace('Z', '+00:00')),
                   _dt.fromisoformat(d['end_utc'].replace('Z', '+00:00')))
                  for d in scenario.duties]
    remaining = []
    cursor = t0
    for start, stop in merge(duty_spans):
        if stop <= cursor or start >= end:
            continue
        if start > cursor:
            remaining.append((cursor, min(start, end)))
        cursor = max(cursor, stop)
    if cursor < end:
        remaining.append((cursor, end))
    return remaining


def mock_valid_blocks(scenario: Scenario) -> list[dict]:
    """Habitual nights clipped to the free spans: the mock's gate-valid plan."""
    from app.contracts.time import merge
    profile = scenario.profile
    zone = profile.get('home_timezone', 'UTC')
    bed_h, wake_h = (_clock_hours(v) for v in _habit_clocks(profile))
    t0 = datetime.fromisoformat(scenario.reference_time_utc.replace('Z', '+00:00'))
    window_end = t0 + timedelta(hours=scenario.horizon_hours)
    free = merge(_free_spans(scenario))
    blocks = []
    day = t0.astimezone(timezone.utc).date() - timedelta(days=1)
    last_day = window_end.astimezone(timezone.utc).date() + timedelta(days=1)
    while day <= last_day:
        bed = _local_instant_utc(day, bed_h, zone)
        wake = _local_instant_utc(day + timedelta(days=1 if wake_h <= bed_h else 0),
                                  wake_h, zone)
        if wake > bed:
            for free_start, free_end in free:
                start = max(bed, free_start)
                stop = min(wake, free_end)
                hours = (stop - start).total_seconds() / 3600.0
                if hours >= _MOCK_MIN_PIECE_HOURS:
                    blocks.append({'id': f'mock-{len(blocks)}',
                                   'start_utc': start.isoformat().replace('+00:00', 'Z'),
                                   'end_utc': stop.isoformat().replace('+00:00', 'Z'),
                                   'role': 'main', 'timezone': zone})
        day += timedelta(days=1)
    return blocks


def _parse_iso(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00'))


def _stamp(value):
    return value.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')


def _overlong_blocks(scenario: Scenario) -> list[dict]:
    """Gate-invalid variant: the first block over-promises beyond Eq 17."""
    blocks = mock_valid_blocks(scenario)
    if blocks:
        first = dict(blocks[0])
        first['end_utc'] = _stamp(_parse_iso(first['end_utc'])
                                  + timedelta(hours=_MOCK_OVERLONG_EXTRA_HOURS))
        return [first] + blocks[1:]
    free = merge(_free_spans(scenario)) or []
    zone = scenario.profile.get('home_timezone', 'UTC')
    start = free[0][0] if free else _parse_iso(scenario.reference_time_utc)
    return [{'id': 'mock-0', 'start_utc': _stamp(start),
             'end_utc': _stamp(start + timedelta(hours=8 + _MOCK_OVERLONG_EXTRA_HOURS)),
             'role': 'main', 'timezone': zone}]


def _duty_overlap_blocks(scenario: Scenario) -> list[dict]:
    """Gate-invalid variant: a main-sleep block overlapping the first duty span.

    Any habitual block intersecting the overlap window is dropped first, so the
    variant fails the hard-constraint gate (never the block-overlap input
    validation) regardless of the scenario's physiological state.
    """
    if not scenario.duties:
        return _overlong_blocks(scenario)
    duty = min(scenario.duties, key=lambda event: (event['start_utc'], event['id']))
    duty_start = _parse_iso(duty['start_utc'])
    t0 = _parse_iso(scenario.reference_time_utc)
    window_end = t0 + timedelta(hours=scenario.horizon_hours)
    start = max(t0, duty_start - timedelta(hours=1))
    end = min(window_end, duty_start + timedelta(hours=1))
    zone = scenario.profile.get('home_timezone', 'UTC')
    overlap_block = {'id': 'mock-overlap', 'start_utc': _stamp(start),
                     'end_utc': _stamp(end), 'role': 'main', 'timezone': zone}
    kept = [block for block in mock_valid_blocks(scenario)
            if _parse_iso(block['end_utc']) <= start or _parse_iso(block['start_utc']) >= end]
    return kept + [overlap_block]


def _fragment_invalid_blocks(scenario: Scenario) -> list[dict]:
    """Gate-invalid variant that also carries a duty-adjacent short main-sleep
    fragment (Issue #24 branch): a 1.2 h main sleep waking 5 min before the
    first duty start (gap < 15 min, counted by the diagnostic view), plus a
    hard-constraint-failing duty-overlap block so the variant reliably fails
    the gate regardless of physiology.
    """
    t0 = _parse_iso(scenario.reference_time_utc)
    window_end = t0 + timedelta(hours=scenario.horizon_hours)
    duties = sorted(scenario.duties, key=lambda event: (event['start_utc'], event['id']))
    fragment = None
    for duty in duties:
        duty_start = _parse_iso(duty['start_utc'])
        if t0 + timedelta(hours=1.25, minutes=5) <= duty_start <= window_end:
            fragment = {'id': 'mock-fragment',
                        'start_utc': _stamp(duty_start - timedelta(hours=1.25)),
                        'end_utc': _stamp(duty_start - timedelta(minutes=5)),
                        'role': 'main', 'timezone': scenario.profile.get('home_timezone', 'UTC')}
            break
    overlap = None
    for duty in duties:
        duty_start = _parse_iso(duty['start_utc'])
        duty_end = _parse_iso(duty['end_utc'])
        start = max(t0, duty_start)
        end = min(window_end, start + timedelta(hours=1.2))
        if start < duty_end and end > duty_start and end > start:
            overlap = {'id': 'mock-overlap', 'start_utc': _stamp(start),
                       'end_utc': _stamp(end), 'role': 'main',
                       'timezone': scenario.profile.get('home_timezone', 'UTC')}
            break
    if overlap is None:
        return _duty_overlap_blocks(scenario)
    cuts = []
    for block in (fragment, overlap):
        if block is not None:
            cuts.append((_parse_iso(block['start_utc']), _parse_iso(block['end_utc'])))
    kept = [block for block in mock_valid_blocks(scenario)
            if all(_parse_iso(block['end_utc']) <= cut_start
                   or _parse_iso(block['start_utc']) >= cut_end
                   for cut_start, cut_end in cuts)]
    extra = [block for block in (fragment, overlap) if block is not None]
    return kept + extra


def mock_blocks(scenario: Scenario, arm: str, sample_index: int, round_index: int) -> list[dict]:
    """Deterministic branch selection per (scenario, arm, sample, round).

    ``vanilla_llm`` sample 1 and ``rooster_full`` round 0 submit the
    hard-constraint-failing duty-overlap variant whenever the window carries
    real duty, so every scenario deterministically exercises the gate-failure,
    fallback and closed-loop repair branches.
    """
    valid = mock_valid_blocks(scenario)
    valid_alt = valid[:-1] if len(valid) > 1 else valid
    invalid = _fragment_invalid_blocks(scenario)
    if arm == 'vanilla_llm':
        return [valid, invalid, valid_alt][sample_index % 3]
    if arm == 'rooster_full':
        if round_index == 0:
            return invalid
        if round_index == 1:
            return valid
        return valid_alt
    raise ProviderError(f'mock provider does not serve arm {arm!r}')


class MiniMaxChatProvider:
    """Synchronous MiniMax chat-completion client (one HTTP attempt per call)."""

    name = 'minimax'

    def __init__(self, *, model: str | None = None, api_key: str | None = None,
                 base_url: str | None = None, timeout_seconds: float | None = None,
                 max_completion_tokens: int | None = None, transport=None):
        self.model = model or os.environ.get('MINIMAX_MODEL') or DEFAULT_ABLATION_MODEL
        self.api_key = api_key if api_key is not None else os.environ.get('MINIMAX_API_KEY')
        self.base_url = (base_url or os.environ.get('MINIMAX_BASE_URL')
                         or DEFAULT_BASE_URL).rstrip('/')
        self.timeout_seconds = (timeout_seconds if timeout_seconds is not None
                                else float(os.environ.get('MINIMAX_TIMEOUT_SECONDS',
                                                          DEFAULT_TIMEOUT_SECONDS)))
        self.max_completion_tokens = (max_completion_tokens
                                      or int(os.environ.get('MINIMAX_MAX_COMPLETION_TOKENS',
                                                            DEFAULT_MAX_COMPLETION_TOKENS)))
        self._transport = transport

    @property
    def ready(self) -> bool:
        """Whether a live run may start (API key present)."""
        return bool(self.api_key)

    def complete(self, messages, *, key) -> ProviderResponse:
        import httpx
        if not self.api_key:
            raise ProviderError('MINIMAX_API_KEY is not set; no HTTP request sent')
        payload = {'model': self.model, 'messages': list(messages), 'temperature': 1.0,
                   'max_completion_tokens': self.max_completion_tokens, 'stream': False}
        request = httpx.Request('POST', f'{self.base_url}/chat/completions',
                                content=canonical_bytes(payload),
                                headers={'Authorization': f'Bearer {self.api_key}',
                                         'Content-Type': 'application/json'})
        started = time.monotonic()
        try:
            with httpx.Client(timeout=self.timeout_seconds,
                              transport=self._transport) as client:
                response = client.send(request)
        except httpx.HTTPError as exc:
            raise ProviderError(_redact(f'provider transport failure: {exc}',
                                        self.api_key)) from None
        latency_ms = int((time.monotonic() - started) * 1000)
        if response.status_code != 200:
            raise ProviderError(_redact(f'provider HTTP {response.status_code}: '
                                        f'{response.text[:500]}', self.api_key))
        try:
            body = response.json()
        except ValueError as exc:
            raise ProviderError(_redact(f'provider returned invalid JSON: {exc}',
                                        self.api_key)) from None
        choices = body.get('choices') or []
        content = None
        finish_reason = None
        if choices:
            message = choices[0].get('message') or {}
            content = message.get('content')
            finish_reason = choices[0].get('finish_reason')
        usage_raw = body.get('usage')
        usage = None
        if isinstance(usage_raw, dict):
            # Unknown usage fields are preserved as None -- never fabricated as 0.
            usage = {'prompt_tokens': usage_raw.get('prompt_tokens'),
                     'completion_tokens': usage_raw.get('completion_tokens'),
                     'total_tokens': usage_raw.get('total_tokens')}
        model_name = body.get('model') or self.model
        return ProviderResponse(content=content, finish_reason=finish_reason,
                                model=model_name, usage=usage, latency_ms=latency_ms,
                                raw=body)
