"""LLM provider abstraction: deterministic Mock/Dry-Run + live MiniMax chat.

``MockLLMProvider`` is fully deterministic (zero network, zero API key) and
covers the real harness branches: gate-valid plans, gate-failing plans (for
Fallback / Common Valid Subset / failure breakdown) and the legacy opt-in
``llm_closed_loop`` first-round-invalid -> tool-repaired-valid closed loop.
The default ``rooster_full`` arm is the deterministic Layer 3 ``app.planner``
``balanced`` policy and never calls a provider.

``MiniMaxChatProvider`` performs one non-streaming OpenAI-compatible chat
completion per call against the MiniMax endpoint (repo convention:
``https://api.minimax.cn/v1/chat/completions`` as in ``app/planning/provider.py``,
model ``MiniMax-M3.1-Flash`` via ``MINIMAX_API_KEY``; ``MINIMAX_BASE_URL``
overrides the endpoint). Transient transport failures (timeouts, SSL EOF,
connection resets) and transient HTTP statuses (429/500/502/503/504) retry
with bounded exponential backoff; non-transient client errors fail
immediately. The API key is only read from the environment, never logged,
never persisted, and redacted from errors. Provider usage counters are
preserved verbatim: unknown fields stay ``None`` and are never fabricated
as 0, and every response honestly records its transport ``attempts`` count.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import os
import random
import re
import ssl
import time
from typing import Any

from .fixtures import Scenario
from .extractor import canonical_bytes

DEFAULT_ABLATION_MODEL = 'MiniMax-M3.1-Flash'
#: Aligned with the repo's existing planning client convention
#: (``app/planning/provider.py`` posts to ``https://api.minimax.cn/v1/chat/completions``);
#: ``MINIMAX_BASE_URL`` keeps an explicit override.
DEFAULT_BASE_URL = 'https://api.minimax.cn/v1'
#: Issue #27: MiniMax M3.1 Flash long-reasoning rounds regularly exceed the old
#: 60 s default; the transport default is now 240 s (env/constructor overrideable).
DEFAULT_TIMEOUT_SECONDS = 240.0
DEFAULT_MAX_COMPLETION_TOKENS = 16384

#: Issue #27 transport retry budget: up to 2 retries (3 attempts per round) with
#: exponential backoff ``2s -> 6s`` plus a small jitter band, all overridable via
#: environment variables or constructor arguments (tests pass 0 to stay fast).
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BACKOFF_SECONDS = 2.0
DEFAULT_RETRY_BACKOFF_JITTER_SECONDS = 0.5
#: Backoff growth factor: base * 3^(k-1) gives the agreed ``2s -> 6s`` sequence.
RETRY_BACKOFF_GROWTH = 3
#: HTTP statuses retried as transient server-side failures (Issue #27); all other
#: statuses -- notably 400/401/403 and every non-transient 4xx client error --
#: fail on the first attempt.
TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})

MOCK_MODEL_NAME = 'mock-scheduler-deterministic-v1'

#: Main-sleep pieces shorter than this are dropped by the mock's habitual
#: placement (a 2 h floor keeps the predicted SOL/SE inside the NSF band).
_MOCK_MIN_PIECE_HOURS = 2.0

#: Extra hours the mock's over-long invalid variant appends to the first
#: block, guaranteeing an Eq 17 (planned > spontaneous duration) gate failure.
_MOCK_OVERLONG_EXTRA_HOURS = 2.5


class ProviderError(RuntimeError):
    """Provider/workflow failure that is safe to record in traces.

    ``attempts`` is the number of transport attempts actually made when the
    error surfaced from the retry loop (``None`` for non-transport errors;
    readers default it to 1 for legacy compatibility).
    """

    def __init__(self, message, *, attempts: int | None = None):
        super().__init__(message)
        self.attempts = attempts


@dataclass(frozen=True)
class ProviderResponse:
    """One completion. Unknown provider facts are ``None``, never 0.

    ``attempts`` is the honest transport attempt count behind this response
    (1 when no retry was needed).
    """
    content: str | None
    finish_reason: str | None
    model: str | None
    usage: dict | None
    latency_ms: int | None
    raw: dict | None
    attempts: int = 1


def _redact(text, secret):
    if secret:
        text = text.replace(secret, '[REDACTED]')
    text = re.sub(r'(?i)(authorization\s*[:=]\s*bearer\s+)\S+', r'\1[REDACTED]', text)
    return text


class MockLLMProvider:
    """Deterministic offline stand-in for any chat provider (no network)."""

    name = 'mock'

    def __init__(self, scenarios: dict[str, Scenario], model: str | None = None):
        self._scenarios = dict(scenarios)
        self.model = model or MOCK_MODEL_NAME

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
                                usage=usage, latency_ms=None, raw=None, attempts=1)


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
    from app.contracts.time import merge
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

    ``vanilla_llm`` sample 1 and closed-loop ``llm_closed_loop`` round 0 submit
    the hard-constraint-failing duty-overlap variant whenever the window carries
    real duty, so every scenario deterministically exercises the gate-failure,
    fallback and closed-loop repair branches.
    """
    valid = mock_valid_blocks(scenario)
    valid_alt = valid[:-1] if len(valid) > 1 else valid
    invalid = _fragment_invalid_blocks(scenario)
    if arm == 'vanilla_llm':
        return [valid, invalid, valid_alt][sample_index % 3]
    if arm in ('rooster_full', 'llm_closed_loop'):
        if round_index == 0:
            return invalid
        if round_index == 1:
            return valid
        return valid_alt
    raise ProviderError(f'mock provider does not serve arm {arm!r}')


class MiniMaxChatProvider:
    """Synchronous MiniMax chat-completion client with bounded transport retries.

    One logical completion may make up to ``max_retries + 1`` HTTP attempts.
    Only transient failures are retried: read/connect timeouts, SSL EOF /
    handshake failures, connection resets / broken pipes, and HTTP
    429/500/502/503/504. Non-transient client errors (400/401/403 and every
    other non-transient 4xx) fail on the first attempt. ``latency_ms`` of the
    returned response covers the whole attempt sequence including backoff
    waits, so retries are never hidden; ``attempts`` records the count.
    """

    name = 'minimax'

    def __init__(self, *, model: str | None = None, api_key: str | None = None,
                 base_url: str | None = None, timeout_seconds: float | None = None,
                 max_completion_tokens: int | None = None, transport=None,
                 max_retries: int | None = None, retry_backoff_seconds: float | None = None,
                 retry_jitter_seconds: float | None = None):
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
        self.max_retries = (max_retries if max_retries is not None
                            else int(os.environ.get('MINIMAX_MAX_RETRIES', DEFAULT_MAX_RETRIES)))
        self.retry_backoff_seconds = (retry_backoff_seconds
                                      if retry_backoff_seconds is not None
                                      else float(os.environ.get('MINIMAX_RETRY_BACKOFF_SECONDS',
                                                                DEFAULT_RETRY_BACKOFF_SECONDS)))
        self.retry_jitter_seconds = (retry_jitter_seconds
                                     if retry_jitter_seconds is not None
                                     else float(os.environ.get('MINIMAX_RETRY_JITTER_SECONDS',
                                                               DEFAULT_RETRY_BACKOFF_JITTER_SECONDS)))
        self._transport = transport

    @property
    def ready(self) -> bool:
        """Whether a live run may start (API key present)."""
        return bool(self.api_key)

    def _retry_delay(self, failed_attempt: int) -> float:
        """Backoff before the retry following ``failed_attempt`` (1-based).

        Sequence: ``base * 3^(k-1)`` -> 2s, 6s, 18s, ... plus a uniform jitter
        band of ``[0, retry_jitter_seconds)``.
        """
        base = max(0.0, self.retry_backoff_seconds) * (RETRY_BACKOFF_GROWTH
                                                       ** (failed_attempt - 1))
        jitter = max(0.0, self.retry_jitter_seconds)
        return base + (random.uniform(0.0, jitter) if jitter > 0 else 0.0)

    def complete(self, messages, *, key, tools=None, tool_choice=None) -> ProviderResponse:
        import httpx
        if not self.api_key:
            raise ProviderError('MINIMAX_API_KEY is not set; no HTTP request sent')
        payload = {'model': self.model, 'messages': list(messages), 'temperature': 1.0,
                   'max_completion_tokens': self.max_completion_tokens, 'stream': False}
        if tools is not None:
            payload['tools'] = list(tools)
            payload['tool_choice'] = tool_choice if tool_choice is not None else 'auto'
        request = httpx.Request('POST', f'{self.base_url}/chat/completions',
                                content=canonical_bytes(payload),
                                headers={'Authorization': f'Bearer {self.api_key}',
                                         'Content-Type': 'application/json'})
        started = time.monotonic()
        attempts = 0
        while True:
            attempts += 1
            try:
                with httpx.Client(timeout=self.timeout_seconds,
                                  transport=self._transport) as client:
                    response = client.send(request)
            except (httpx.TransportError, ConnectionError, TimeoutError, ssl.SSLError) as exc:
                # Transient transport failure (timeout / SSL EOF / reset / broken pipe):
                # retry with bounded backoff, then surface an honest attempt count.
                if attempts <= self.max_retries:
                    time.sleep(self._retry_delay(attempts))
                    continue
                raise ProviderError(_redact(f'provider transport failure after {attempts} '
                                            f'attempt(s): {exc}', self.api_key),
                                    attempts=attempts) from None
            latency_ms = int((time.monotonic() - started) * 1000)
            if response.status_code != 200:
                if (response.status_code in TRANSIENT_HTTP_STATUSES
                        and attempts <= self.max_retries):
                    time.sleep(self._retry_delay(attempts))
                    continue
                raise ProviderError(_redact(f'provider HTTP {response.status_code}: '
                                            f'{response.text[:500]}', self.api_key),
                                    attempts=attempts)
            try:
                body = response.json()
            except ValueError as exc:
                raise ProviderError(_redact(f'provider returned invalid JSON: {exc}',
                                            self.api_key), attempts=attempts) from None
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
                                    raw=body, attempts=attempts)
