"""Issue #27 MiniMax transport resilience: 240s default timeout, bounded retries.

Contracts under test:

- ``MINIMAX_TIMEOUT_SECONDS`` defaults to 240 (env/constructor still override);
- transient transport errors (timeouts, SSL EOF, connection resets) and
  transient HTTP statuses (429/500/502/503/504) retry with a bounded,
  overridable exponential backoff (2s -> 6s + small jitter, default 2 retries
  = 3 attempts total);
- non-transient client errors (400/401/403 and other 4xx) fail on the first
  attempt;
- every round honestly records ``attempts`` (legacy records default to 1) and
  failed retries never fabricate usage/token numbers.
"""
import httpx
import pytest

from rooster_eval.ablation import runner as runner_module
from rooster_eval.ablation.arms import ArmRequest, _llm_round
from rooster_eval.ablation.fixtures import load_scenario
from rooster_eval.ablation.provider import (DEFAULT_MAX_RETRIES,
                                            DEFAULT_RETRY_BACKOFF_JITTER_SECONDS,
                                            DEFAULT_RETRY_BACKOFF_SECONDS,
                                            DEFAULT_TIMEOUT_SECONDS, MiniMaxChatProvider,
                                            ProviderError, ProviderResponse)
from rooster_eval.ablation.runner import RunConfig, run_ablation

SCENARIO_A = 'eva-a-lhr-outbound-20261112T1300Z'
KEY = ('s', 'a', 0, 0)

OK_BODY = {'model': 'MiniMax-M3.1-Flash',
           'choices': [{'message': {'content': '{"sleep_blocks": []}'},
                        'finish_reason': 'stop'}],
           'usage': {'prompt_tokens': 1, 'completion_tokens': 2, 'total_tokens': 3}}


# ---------------------------------------------------------------------------
# Defaults and overrides
# ---------------------------------------------------------------------------

def test_default_timeout_is_240_seconds(monkeypatch):
    monkeypatch.delenv('MINIMAX_TIMEOUT_SECONDS', raising=False)
    assert DEFAULT_TIMEOUT_SECONDS == 240.0
    assert MiniMaxChatProvider(api_key='k').timeout_seconds == 240.0


def test_timeout_env_and_constructor_still_override(monkeypatch):
    monkeypatch.setenv('MINIMAX_TIMEOUT_SECONDS', '99')
    assert MiniMaxChatProvider(api_key='k').timeout_seconds == 99.0
    assert MiniMaxChatProvider(api_key='k', timeout_seconds=7).timeout_seconds == 7.0


def test_retry_defaults(monkeypatch):
    for name in ('MINIMAX_MAX_RETRIES', 'MINIMAX_RETRY_BACKOFF_SECONDS',
                 'MINIMAX_RETRY_JITTER_SECONDS'):
        monkeypatch.delenv(name, raising=False)
    provider = MiniMaxChatProvider(api_key='k')
    assert provider.max_retries == DEFAULT_MAX_RETRIES == 2
    assert provider.retry_backoff_seconds == DEFAULT_RETRY_BACKOFF_SECONDS == 2.0
    assert provider.retry_jitter_seconds == DEFAULT_RETRY_BACKOFF_JITTER_SECONDS == 0.5


def test_retry_env_overrides(monkeypatch):
    monkeypatch.setenv('MINIMAX_MAX_RETRIES', '5')
    monkeypatch.setenv('MINIMAX_RETRY_BACKOFF_SECONDS', '4')
    monkeypatch.setenv('MINIMAX_RETRY_JITTER_SECONDS', '0')
    provider = MiniMaxChatProvider(api_key='k')
    assert provider.max_retries == 5
    assert provider.retry_backoff_seconds == 4.0
    assert provider.retry_jitter_seconds == 0.0


def test_backoff_sequence_is_2s_then_6s():
    provider = MiniMaxChatProvider(api_key='k', retry_backoff_seconds=2.0,
                                   retry_jitter_seconds=0.0)
    assert provider._retry_delay(1) == pytest.approx(2.0)
    assert provider._retry_delay(2) == pytest.approx(6.0)


def test_backoff_jitter_stays_in_band():
    provider = MiniMaxChatProvider(api_key='k', retry_backoff_seconds=2.0,
                                   retry_jitter_seconds=0.5)
    for attempt in (1, 2):
        base = 2.0 * (3 ** (attempt - 1))
        assert base <= provider._retry_delay(attempt) <= base + 0.5


# ---------------------------------------------------------------------------
# Transient vs non-transient retry classification
# ---------------------------------------------------------------------------

def _provider(handler, **kwargs):
    kwargs.setdefault('retry_backoff_seconds', 0.0)
    kwargs.setdefault('retry_jitter_seconds', 0.0)
    return MiniMaxChatProvider(api_key='k', base_url='https://api.example.com/v1',
                               transport=httpx.MockTransport(handler), **kwargs)


@pytest.mark.parametrize('status', [429, 500, 502, 503, 504])
def test_transient_http_status_retried_then_succeeds(status):
    state = {'attempts': 0}

    def handler(request):
        state['attempts'] += 1
        if state['attempts'] == 1:
            return httpx.Response(status, text='transient')
        return httpx.Response(200, json=OK_BODY)

    response = _provider(handler).complete([{'role': 'user', 'content': 'hi'}], key=KEY)
    assert state['attempts'] == 2
    assert response.attempts == 2 and response.content == '{"sleep_blocks": []}'


@pytest.mark.parametrize('status', [400, 401, 403, 404])
def test_non_transient_client_errors_fail_immediately(status):
    state = {'attempts': 0}

    def handler(request):
        state['attempts'] += 1
        return httpx.Response(status, text='permanent client error')

    with pytest.raises(ProviderError, match=f'HTTP {status}'):
        _provider(handler).complete([], key=KEY)
    assert state['attempts'] == 1          # first attempt, no retry


@pytest.mark.parametrize('error_factory', [
    lambda: httpx.ReadTimeout('read timed out'),
    lambda: httpx.ConnectTimeout('connect timed out'),
    lambda: httpx.ConnectError('connection reset by peer'),
    lambda: httpx.ReadError('ssl: unexpected eof while reading'),
    lambda: httpx.RemoteProtocolError('server disconnected without sending a response'),
])
def test_transient_transport_errors_are_retried(error_factory):
    state = {'attempts': 0}

    def handler(request):
        state['attempts'] += 1
        if state['attempts'] == 1:
            raise error_factory()
        return httpx.Response(200, json=OK_BODY)

    response = _provider(handler).complete([], key=KEY)
    assert state['attempts'] == 2 and response.attempts == 2


def test_transport_retry_exhaustion_reports_honest_attempt_count():
    state = {'attempts': 0}

    def handler(request):
        state['attempts'] += 1
        raise httpx.ReadTimeout('read timed out')

    with pytest.raises(ProviderError) as excinfo:
        _provider(handler).complete([], key=KEY)
    assert state['attempts'] == 3          # 1 + DEFAULT_MAX_RETRIES
    assert excinfo.value.attempts == 3
    assert 'after 3 attempt(s)' in str(excinfo.value)


def test_http_retry_exhaustion():
    def handler(request):
        return httpx.Response(503, text='overloaded')

    with pytest.raises(ProviderError, match='HTTP 503') as excinfo:
        _provider(handler).complete([], key=KEY)
    assert excinfo.value.attempts == 3


def test_zero_retries_fail_on_first_transient_error():
    state = {'attempts': 0}

    def handler(request):
        state['attempts'] += 1
        raise httpx.ReadTimeout('read timed out')

    with pytest.raises(ProviderError) as excinfo:
        _provider(handler, max_retries=0).complete([], key=KEY)
    assert state['attempts'] == 1 and excinfo.value.attempts == 1


def test_exhausted_retries_never_fabricate_usage():
    """A round that exhausts retries raises ProviderError; no usage dict exists."""
    def handler(request):
        raise httpx.ReadTimeout('read timed out')

    with pytest.raises(ProviderError):
        _provider(handler).complete([], key=KEY)   # no usage data is attached anywhere


# ---------------------------------------------------------------------------
# Round-level honest ``attempts`` recording
# ---------------------------------------------------------------------------

class _StubProvider:
    name = 'stub'
    model = 'stub-model'

    def __init__(self, *, response=None, error=None):
        self._response = response
        self._error = error

    def complete(self, messages, *, key):
        if self._error is not None:
            raise self._error
        return self._response


def _scenario():
    return load_scenario(f'rooster_eval/scenarios/{SCENARIO_A}.json')


def test_round_record_honestly_records_successful_attempts():
    response = ProviderResponse(content='{"sleep_blocks": []}', finish_reason='stop',
                                model='stub-model', usage=None, latency_ms=1, raw=None,
                                attempts=3)
    request = ArmRequest(scenario=_scenario(), sample_index=0, provider=_StubProvider(response=response))
    record, error = _llm_round(request, 'vanilla_llm', [{'role': 'user', 'content': 'x'}], 0)
    assert error is None and record.attempts == 3
    assert record.to_dict()['attempts'] == 3


def test_provider_error_round_carries_the_transport_attempt_count():
    request = ArmRequest(scenario=_scenario(), sample_index=0,
                         provider=_StubProvider(error=ProviderError(
                             'provider transport failure after 3 attempt(s)', attempts=3)))
    record, error = _llm_round(request, 'vanilla_llm', [{'role': 'user', 'content': 'x'}], 0)
    assert error is not None and record.attempts == 3


def test_plain_provider_error_defaults_attempts_to_one():
    request = ArmRequest(scenario=_scenario(), sample_index=0,
                         provider=_StubProvider(error=ProviderError('boom')))
    record, _ = _llm_round(request, 'vanilla_llm', [{'role': 'user', 'content': 'x'}], 0)
    assert record.attempts == 1


def test_live_runner_persists_attempts_in_trace_rounds(tmp_path, monkeypatch, fast_ablation):
    """Issue #36 A1: the live-mode trace/attempts contract runs on fake physics --
    pipeline mechanics stay real, only the Layer 1/2 evaluation is doubled."""
    class StubLive:
        name = 'minimax'
        ready = True

        def __init__(self, model=None, **kwargs):
            self.model = model or 'stub-live-model'

        def complete(self, messages, *, key):
            return ProviderResponse(
                content='{"sleep_blocks": []}', finish_reason='stop', model=self.model,
                usage={'prompt_tokens': 1, 'completion_tokens': 2, 'total_tokens': 3},
                latency_ms=5, raw=None, attempts=2)

    monkeypatch.setenv('MINIMAX_API_KEY', 'test-key')
    monkeypatch.setattr(runner_module, 'MiniMaxChatProvider', StubLive)
    bundle = run_ablation(RunConfig(mode='live', samples=1, arms=('vanilla_llm',),
                                    scenario_ids=(SCENARIO_A,)))
    line = bundle['trace_lines'][0]
    assert line['rounds'][0]['attempts'] == 2
    assert line['rounds'][0]['usage'] == {'prompt_tokens': 1, 'completion_tokens': 2,
                                          'total_tokens': 3}
