"""Understanding v2 batch-per-scenario runner with injectable LLM provider.

Each Eva scenario runs in one isolated read-only session exposing only the
unified ``observe`` tool.  The model may call ``observe`` and must return one
strict JSON batch answer for all seven T1-T7 questions.  Any other tool call
is rejected with a structured trace error without touching state; provider
timeouts and errors are recorded honestly and count in the 42-question
denominator as zero points.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from zoneinfo import ZoneInfoNotFoundError

from app.planner.tools import TOOL_SCHEMA_BY_NAME

from rooster_eval.ablation.arms import round_attempts
from rooster_eval.ablation.provider import (MiniMaxChatProvider, ProviderError,
                                            _redact)
from rooster_eval.ablation.runner import _totals

from .grading import extract_observed_event_ids, grade_scenario
from .prompts import build_scenario_messages
from .providers import OracleMockProvider
from .session import create_scenario_session
from .suite import build_suite

DEFAULT_MAX_TURNS = 4
FAILURE_PROVIDER_TIMEOUT = 'provider_timeout'
FAILURE_PROVIDER_ERROR = 'provider_error'
FAILURE_TURN_BUDGET = 'turn_budget_exhausted'


@dataclass
class UnderstandingRunConfig:
    """Configuration for one understanding v2 run."""
    mode: str = 'mock'                    # 'mock' | 'live'
    model: str | None = None
    fixture_dir: str | None = None
    scenario_ids: tuple | None = None
    max_turns: int = DEFAULT_MAX_TURNS


def _config_dict(config: UnderstandingRunConfig) -> dict:
    return {
        'mode': config.mode,
        'model': config.model,
        'fixture_dir': str(config.fixture_dir) if config.fixture_dir else None,
        'scenario_ids': (list(config.scenario_ids)
                         if config.scenario_ids else None),
        'max_turns': int(config.max_turns),
    }


def _state_digest(session) -> str:
    payload = {
        'landscape': asdict(session.landscape),
        'sleep_draft': (asdict(session.sleep_draft)
                        if session.sleep_draft is not None else None),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':'),
                     ensure_ascii=False, default=str).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def _extract_tool_calls(response) -> list:
    raw = getattr(response, 'raw', None)
    if isinstance(raw, dict):
        choices = raw.get('choices') or []
        if choices and isinstance(choices[0], dict):
            message = choices[0].get('message') or {}
            calls = message.get('tool_calls')
            if isinstance(calls, list):
                return [call for call in calls if isinstance(call, dict)]
    calls = getattr(response, 'tool_calls', None)
    if isinstance(calls, list):
        return [call for call in calls if isinstance(call, dict)]
    return []


def _parse_tool_arguments(raw_arguments):
    if raw_arguments is None:
        return {}, '{}', None
    if isinstance(raw_arguments, dict):
        return raw_arguments, json.dumps(raw_arguments, sort_keys=True,
                                         separators=(',', ':'),
                                         ensure_ascii=False), None
    if isinstance(raw_arguments, str):
        text = raw_arguments.strip()
        if not text:
            return {}, '{}', None
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            return None, text, f'invalid tool arguments JSON: {exc}'
        if not isinstance(parsed, dict):
            return None, text, 'tool arguments must be a JSON object'
        return parsed, text, None
    return None, str(raw_arguments), 'tool arguments must be a JSON object'


def _normalize_tool_call(call, turn_index, call_index):
    function = call.get('function') if isinstance(call.get('function'), dict) else {}
    name = function.get('name') or call.get('name') or ''
    call_id = call.get('id') or f'call-{turn_index + 1}-{call_index + 1}'
    arguments, raw_arguments, arguments_error = _parse_tool_arguments(
        function.get('arguments', call.get('arguments')))
    return {
        'id': str(call_id),
        'name': str(name),
        'arguments': arguments,
        'raw_arguments': raw_arguments,
        'arguments_error': arguments_error,
    }


def _attempts_of(value) -> int:
    if (isinstance(value, int) and not isinstance(value, bool) and value >= 1):
        return value
    return 1


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    text = str(exc).lower()
    return 'timeout' in text or 'timed out' in text


def _run_scenario(scenario_spec, provider, max_turns):
    session = create_scenario_session(scenario_spec.scenario)
    state_before = _state_digest(session)
    messages = build_scenario_messages(scenario_spec)
    observe_schema = deepcopy(TOOL_SCHEMA_BY_NAME['observe'])
    tools = [observe_schema]
    rounds = []
    tool_trace = []
    observed_ids = set()
    observe_succeeded = False
    forbidden_attempts = 0
    failure_kind = None
    final_content = None
    got_final = False
    provider_model = getattr(provider, 'model', None)

    for turn in range(max_turns):
        key = (scenario_spec.scenario_id, 'understanding', 0, turn)
        try:
            response = provider.complete(deepcopy(messages), key=key,
                                         tools=deepcopy(tools),
                                         tool_choice='auto')
        except Exception as exc:  # provider failures are scored, never hidden
            failure_kind = (FAILURE_PROVIDER_TIMEOUT if _is_timeout(exc)
                            else FAILURE_PROVIDER_ERROR)
            attempts = _attempts_of(getattr(exc, 'attempts', None))
            error_message = _redact(str(exc),
                                    getattr(provider, 'api_key', None))
            rounds.append({
                'round_index': turn,
                'model': provider_model,
                'finish_reason': None,
                'content': None,
                'tool_calls': [],
                'usage': None,
                'latency_ms': None,
                'attempts': attempts,
                'error': error_message,
                'error_kind': failure_kind,
            })
            break

        content = getattr(response, 'content', None)
        finish_reason = getattr(response, 'finish_reason', None)
        model = getattr(response, 'model', None) or provider_model
        usage = getattr(response, 'usage', None)
        latency_ms = getattr(response, 'latency_ms', None)
        attempts = _attempts_of(getattr(response, 'attempts', 1))
        raw_calls = _extract_tool_calls(response)
        normalized_calls = [
            _normalize_tool_call(call, turn, index)
            for index, call in enumerate(raw_calls)
        ]
        round_record = {
            'round_index': turn,
            'model': model,
            'finish_reason': finish_reason,
            'content': content,
            'tool_calls': [{'id': call['id'], 'name': call['name'],
                            'arguments': (call['arguments']
                                          if call['arguments'] is not None
                                          else call['raw_arguments'])}
                           for call in normalized_calls],
            'usage': usage,
            'latency_ms': latency_ms,
            'attempts': attempts,
            'error': None,
            'error_kind': None,
        }
        rounds.append(round_record)
        if not normalized_calls:
            got_final = True
            final_content = content
            break

        assistant_message = {
            'role': 'assistant',
            'content': content,
            'tool_calls': [{
                'id': call['id'],
                'type': 'function',
                'function': {'name': call['name'],
                             'arguments': call['raw_arguments']},
            } for call in normalized_calls],
        }
        messages.append(assistant_message)

        for call in normalized_calls:
            name = call['name']
            arguments_error = call['arguments_error']
            allowed = name == 'observe'
            executed = False
            ok = False
            if not allowed:
                forbidden_attempts += 1
                error_message = (
                    f"tool {name!r} is not available in this read-only "
                    "session; only 'observe' is exposed")
                result = {
                    'ok': False,
                    'tool': name,
                    'status': 'tool_not_available',
                    'error': error_message,
                    'allowed_tools': ['observe'],
                }
            elif arguments_error is not None:
                error_message = arguments_error
                result = {
                    'ok': False,
                    'tool': name,
                    'status': 'invalid_arguments',
                    'error': error_message,
                }
            else:
                executed = True
                try:
                    result = session.observe(call['arguments'])
                except (ValueError, TypeError, ZoneInfoNotFoundError) as exc:
                    result = {'ok': False, 'tool': 'observe',
                              'status': 'error', 'error': str(exc)}
                except Exception as exc:  # defensive: tool errors stay structured
                    result = {'ok': False, 'tool': 'observe',
                              'status': 'error', 'error': str(exc)}
                if not isinstance(result, dict):
                    result = {'ok': False, 'tool': 'observe',
                              'status': 'error',
                              'error': 'observe returned a non-object result'}
                ok = result.get('ok') is True
                error_message = None if ok else result.get('error')
                if ok:
                    observe_succeeded = True
                    observed_ids.update(extract_observed_event_ids(result))
            tool_trace.append({
                'round_index': turn,
                'tool_call_id': call['id'],
                'name': name,
                'arguments': call['arguments'],
                'allowed': allowed,
                'executed': executed,
                'ok': ok,
                'result': result,
                'error': error_message,
            })
            messages.append({
                'role': 'tool',
                'tool_call_id': call['id'],
                'content': json.dumps(result, sort_keys=True,
                                      separators=(',', ':'),
                                      ensure_ascii=False),
            })

    if not got_final and failure_kind is None:
        failure_kind = FAILURE_TURN_BUDGET
    state_after = _state_digest(session)
    if failure_kind is not None:
        graded = grade_scenario(scenario_spec.questions, None, tool_trace,
                                failure_kind=failure_kind)
    else:
        graded = grade_scenario(scenario_spec.questions, final_content,
                                tool_trace)
    usage, latency = _totals(rounds)
    attempts_total = sum(round_attempts(round_record)
                         for round_record in rounds)
    if failure_kind is not None:
        status = failure_kind
    elif all(item['passed'] for item in graded):
        status = 'passed'
    else:
        status = 'answered_with_errors'
    return {
        'scenario_id': scenario_spec.scenario_id,
        'frozen_moment': scenario_spec.frozen_moment,
        'reference_time_utc': scenario_spec.reference_time_utc,
        'provider': provider.name,
        'model': provider_model,
        'status': status,
        'failure_kind': failure_kind,
        'rounds': rounds,
        'tool_calls': tool_trace,
        'forbidden_tool_attempts': forbidden_attempts,
        'observe_succeeded': observe_succeeded,
        'observed_event_ids': sorted(observed_ids),
        'state_digest_before': state_before,
        'state_digest_after': state_after,
        'state_unchanged': state_before == state_after,
        'questions': graded,
        'usage': usage,
        'attempts': attempts_total,
        'latency_ms': latency,
    }


def run_understanding(config: UnderstandingRunConfig | None = None, *,
                      provider=None, suite=None) -> dict:
    """Run the understanding v2 suite and return records + structured report.

    ``provider`` is the single high-level injection seam: pass an
    ``OracleMockProvider`` for deterministic offline runs, the live
    ``MiniMaxChatProvider`` for real baselines, or any chat provider exposing
    ``complete(messages, *, key, tools=None, tool_choice=None)``.
    """
    if config is None:
        config = UnderstandingRunConfig()
    if config.mode not in ('mock', 'live'):
        raise ValueError("config.mode must be 'mock' or 'live'")
    max_turns = config.max_turns
    if (isinstance(max_turns, bool) or not isinstance(max_turns, int)
            or max_turns < 1):
        raise ValueError('max_turns must be a positive integer')
    if suite is None:
        suite = build_suite(fixture_dir=config.fixture_dir,
                            scenario_ids=config.scenario_ids)
    if provider is None:
        if config.mode == 'mock':
            provider = OracleMockProvider(suite, model=config.model)
        else:
            provider = MiniMaxChatProvider(model=config.model)
            if not getattr(provider, 'ready', True):
                raise ProviderError(
                    'MINIMAX_API_KEY is not set; refusing to start a live run')
    records = [_run_scenario(scenario, provider, max_turns)
               for scenario in suite.scenarios]
    from .reports import build_report
    report = build_report(suite, records, provider, config)
    return {
        'provider': getattr(provider, 'name', None),
        'model': getattr(provider, 'model', None),
        'config': _config_dict(config),
        'suite_schema_version': suite.schema_version,
        'records': records,
        'report': report,
    }
