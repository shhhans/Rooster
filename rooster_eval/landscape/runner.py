"""Landscape evaluation runner with injectable LLM provider.

Track A exposes only ``observe`` + ``inspect_landscape``; Track B exposes
``observe`` + ``inspect_landscape`` + ``modify_landscape`` + ``modify_sleep``.
Every session is the real ``app.planner.tools.PlannerToolSession`` and every
Track B score uses the real ``app.planner.landscape.evaluate_waking_weight``.
Provider failures/timeouts are scored as 0 and never hidden.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from zoneinfo import ZoneInfoNotFoundError

from app.planner.tools import (TOOL_SCHEMA_BY_NAME, _resolve_interval)

from rooster_eval.ablation.arms import round_attempts
from rooster_eval.ablation.provider import (MiniMaxChatProvider, ProviderError,
                                            _redact)
from rooster_eval.ablation.runner import _totals
from rooster_eval.understanding.grading import extract_observed_event_ids

from .constants import (DEFAULT_MAX_TURNS, FAILURE_PROVIDER_ERROR,
                        FAILURE_PROVIDER_TIMEOUT, FAILURE_TURN_BUDGET,
                        PASS_THRESHOLD, TRACK_A_TOOLS, TRACK_B_TOOLS)
from .grading import grade_track_a_case
from .prompts import build_case_messages
from .providers import OracleMockProvider
from .reports import build_report
from .scoring import (canonical_landscape_state, canonical_sleep_state,
                      score_track_b_case)
from .session import create_landscape_session
from .suite import LandscapeSuite, build_suite


@dataclass
class LandscapeRunConfig:
    """Configuration for one landscape Track A + B evaluation run."""
    mode: str = 'mock'                    # 'mock' | 'live'
    model: str | None = None
    fixture_dir: str | None = None
    scenario_ids: tuple | None = None
    case_ids: tuple | None = None
    track: str = 'all'                    # 'all' | 'A' | 'B'
    max_turns: int = DEFAULT_MAX_TURNS
    threshold: float = PASS_THRESHOLD


def _config_dict(config: LandscapeRunConfig) -> dict:
    return {
        'mode': config.mode,
        'model': config.model,
        'fixture_dir': str(config.fixture_dir) if config.fixture_dir else None,
        'scenario_ids': (list(config.scenario_ids)
                         if config.scenario_ids else None),
        'case_ids': list(config.case_ids) if config.case_ids else None,
        'track': config.track,
        'max_turns': int(config.max_turns),
        'threshold': float(config.threshold),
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
        return raw_arguments, json.dumps(
            raw_arguments, sort_keys=True, separators=(',', ':'),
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
    function = (call.get('function')
                if isinstance(call.get('function'), dict) else {})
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
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    return 1


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    text = str(exc).lower()
    return 'timeout' in text or 'timed out' in text


def _resolve_modify_target(session, arguments):
    if not isinstance(arguments, dict):
        return None, None
    if arguments.get('action') != 'upsert_pull':
        return None, None
    try:
        interval = _resolve_interval(
            session.kernel, arguments,
            default_timezone=session.timezone_name)
        return int(interval['start_us']), int(interval['end_us'])
    except Exception:
        return None, None


def _run_case(case, provider, max_turns, threshold):
    session = create_landscape_session(case.scenario, case.augmentation)
    initial_landscape = deepcopy(session.landscape)
    initial_sleep_state = canonical_sleep_state(session.sleep_draft)
    state_before = _state_digest(session)
    messages = build_case_messages(case)
    follow_ups = list(getattr(case, 'follow_up_prompts', ()) or ())
    is_a = not hasattr(case, 'gold_landscape')
    allowed_tools = TRACK_A_TOOLS if is_a else TRACK_B_TOOLS
    tools = [deepcopy(TOOL_SCHEMA_BY_NAME[name])
             for name in allowed_tools if name in TOOL_SCHEMA_BY_NAME]
    rounds = []
    tool_trace = []
    observed_ids = set()
    observe_succeeded = False
    inspect_succeeded = False
    forbidden_attempts = 0
    failure_kind = None
    final_content = None
    got_final = False
    provider_model = getattr(provider, 'model', None)

    for turn in range(max_turns):
        key = (case.case_id, 'landscape', 0, turn)
        try:
            response = provider.complete(
                deepcopy(messages), key=key, tools=deepcopy(tools),
                tool_choice='auto')
        except Exception as exc:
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
        rounds.append({
            'round_index': turn,
            'model': model,
            'finish_reason': finish_reason,
            'content': content,
            'tool_calls': [{
                'id': call['id'],
                'name': call['name'],
                'arguments': (call['arguments']
                              if call['arguments'] is not None
                              else call['raw_arguments']),
            } for call in normalized_calls],
            'usage': usage,
            'latency_ms': latency_ms,
            'attempts': attempts,
            'error': None,
            'error_kind': None,
        })
        if not normalized_calls:
            if follow_ups:
                messages.append({'role': 'assistant', 'content': content})
                messages.append({'role': 'user', 'content': follow_ups.pop(0)})
                continue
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
            allowed = name in allowed_tools
            executed = False
            ok = False
            target_start_us = None
            target_end_us = None
            if not allowed:
                forbidden_attempts += 1
                error_message = (
                    f"tool {name!r} is not available in this landscape "
                    f"session; allowed tools: {list(allowed_tools)}")
                result = {
                    'ok': False,
                    'tool': name,
                    'status': 'tool_not_available',
                    'error': error_message,
                    'allowed_tools': list(allowed_tools),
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
                if name == 'modify_landscape':
                    target_start_us, target_end_us = _resolve_modify_target(
                        session, call['arguments'])
                try:
                    method = getattr(session, name)
                    result = method(call['arguments'])
                except (ValueError, TypeError, KeyError,
                        ZoneInfoNotFoundError) as exc:
                    result = {'ok': False, 'tool': name,
                              'status': 'error', 'error': str(exc)}
                except Exception as exc:
                    result = {'ok': False, 'tool': name,
                              'status': 'error', 'error': str(exc)}
                if not isinstance(result, dict):
                    result = {'ok': False, 'tool': name,
                              'status': 'error',
                              'error': f'{name} returned a non-object result'}
                ok = result.get('ok') is True
                error_message = None if ok else result.get('error')
                if ok and name == 'observe':
                    observe_succeeded = True
                    observed_ids.update(extract_observed_event_ids(result))
                elif ok and name == 'inspect_landscape':
                    inspect_succeeded = True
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
                'target_start_us': target_start_us,
                'target_end_us': target_end_us,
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
    usage_totals, latency_totals_ms = _totals(rounds)
    attempts_total = sum(round_attempts(item) for item in rounds)
    record = {
        'case_id': case.case_id,
        'track': 'A' if is_a else 'B',
        'scenario_id': case.scenario_id,
        'category': case.category,
        'prompt': case.prompt,
        'provider': getattr(provider, 'name', None),
        'model': provider_model,
        'status': None,
        'failure_kind': failure_kind,
        'rounds': rounds,
        'tool_calls': tool_trace,
        'forbidden_tool_attempts': forbidden_attempts,
        'observe_succeeded': observe_succeeded,
        'inspect_landscape_succeeded': inspect_succeeded,
        'state_digest_before': state_before,
        'state_digest_after': state_after,
        'state_unchanged': state_before == state_after,
        'usage': usage_totals,
        'attempts': attempts_total,
        'latency_ms': latency_totals_ms,
    }
    if is_a:
        graded = grade_track_a_case(
            case, final_content, tool_trace,
            observed_ids=observed_ids,
            observe_succeeded=observe_succeeded,
            inspect_succeeded=inspect_succeeded,
            failure_kind=failure_kind,
            forbidden_attempts=forbidden_attempts,
            state_unchanged=state_before == state_after)
        record.update(graded)
        if failure_kind is not None:
            record['status'] = failure_kind
        elif graded['passed']:
            record['status'] = 'passed'
        else:
            record['status'] = 'failed'
        record['failure_reasons'] = list(graded['errors'])
    else:
        diagnostics = score_track_b_case(
            case,
            landscape=session.landscape,
            sleep_draft=session.sleep_draft,
            geometry=session.geometry,
            initial_landscape=initial_landscape,
            initial_sleep_state=initial_sleep_state,
            tool_trace=tool_trace,
            final_content=final_content,
            failure_kind=failure_kind,
            observe_succeeded=observe_succeeded,
            forbidden_attempts=forbidden_attempts,
            threshold=threshold)
        record.update(diagnostics)
        record['question_type'] = 'terrain_edit'
        record['landscape_changed'] = (
            canonical_landscape_state(session.landscape)
            != canonical_landscape_state(initial_landscape))
        record['sleep_draft_changed'] = (
            canonical_sleep_state(session.sleep_draft) != initial_sleep_state)
        record['initial_landscape'] = canonical_landscape_state(
            initial_landscape)
        record['final_landscape'] = canonical_landscape_state(
            session.landscape)
        record['gold_landscape'] = canonical_landscape_state(
            case.gold_landscape)
        if failure_kind is not None:
            record['status'] = failure_kind
        elif not diagnostics['hard_gate_passed']:
            record['status'] = 'hard_gate_failed'
        elif (diagnostics.get('zero_net_change')
              and diagnostics.get('score_failures')):
            record['status'] = 'zero_branch_failed'
        elif not diagnostics['passed']:
            record['status'] = 'below_threshold'
        else:
            record['status'] = 'passed'
        record['failure_reasons'] = list(
            diagnostics.get('hard_gate_failures') or []
        ) + list(diagnostics.get('score_failures') or [])
    return record


def _select_cases(suite, config):
    cases = list(suite.cases)
    if config.track not in ('all', 'A', 'B', None):
        raise ValueError("track must be 'all', 'A' or 'B'")
    if config.track in ('A', 'B'):
        if config.track == 'A':
            cases = [case for case in cases
                     if not str(case.case_id).startswith('b-')]
        else:
            cases = [case for case in cases
                     if str(case.case_id).startswith('b-')]
    if config.case_ids:
        wanted = set(config.case_ids)
        cases = [case for case in cases if case.case_id in wanted]
    if not cases:
        raise ValueError('no landscape cases selected')
    if len(cases) == len(suite.cases):
        return suite
    return LandscapeSuite(schema_version=suite.schema_version,
                          cases=tuple(cases))


def run_landscape(config: LandscapeRunConfig | None = None, *,
                  provider=None, suite=None) -> dict:
    """Run the landscape suite and return records + structured report.

    ``provider`` is the single high-level injection seam: pass an
    ``OracleMockProvider`` for deterministic offline runs, the live
    ``MiniMaxChatProvider`` for real baselines, or any chat provider exposing
    ``complete(messages, *, key, tools=None, tool_choice=None)``.
    """
    if config is None:
        config = LandscapeRunConfig()
    if config.mode not in ('mock', 'live'):
        raise ValueError("config.mode must be 'mock' or 'live'")
    max_turns = config.max_turns
    if (isinstance(max_turns, bool) or not isinstance(max_turns, int)
            or max_turns < 1):
        raise ValueError('max_turns must be a positive integer')
    threshold = config.threshold
    if (isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not (0.0 <= float(threshold) <= 1.0)):
        raise ValueError('threshold must be a number in [0, 1]')
    if suite is None:
        suite = build_suite(fixture_dir=config.fixture_dir,
                            scenario_ids=config.scenario_ids)
    suite = _select_cases(suite, config)
    if provider is None:
        if config.mode == 'mock':
            provider = OracleMockProvider(suite, model=config.model)
        else:
            provider = MiniMaxChatProvider(model=config.model)
            if not getattr(provider, 'ready', True):
                raise ProviderError(
                    'MINIMAX_API_KEY is not set; refusing to start a live run')
    records = [
        _run_case(case, provider, max_turns, float(threshold))
        for case in suite.cases
    ]
    report = build_report(suite, records, provider, config)
    return {
        'provider': getattr(provider, 'name', None),
        'model': getattr(provider, 'model', None),
        'config': _config_dict(config),
        'suite_schema_version': suite.schema_version,
        'records': records,
        'report': report,
    }
