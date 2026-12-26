"""Injectable-provider runner for the M4 six-tool MVP NL evaluation suite.

Every case is driven through the real production ``SchedulingAgent`` with
``PRODUCTION_SYSTEM_PROMPT`` and all six ``PLANNER_TOOL_SCHEMAS`` over a
fresh isolated ``PlannerToolSession`` built from committed Eva fixtures.
Every provider call is captured at the provider boundary by
:class:`~rooster_eval.mvp_agent.capture.CapturingProvider`.  No evaluation-only
system instruction or completion marker is injected anywhere.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
from typing import Any, Mapping, Sequence

from app.planner.agent import (DEFAULT_MAX_STEPS, AgentProviderError,
                               SchedulingAgent)

from rooster_eval.ablation.provider import MiniMaxChatProvider, ProviderError

from .capture import CapturedRequest, CapturingProvider, PayloadCapture
from .constants import (DEFAULT_PASS_THRESHOLD, MOCK_MODEL_NAME,
                        REPORT_SCHEMA_VERSION, SUITE_SCHEMA_VERSION)
from .grading import grade_mvp_case, snapshot_state
from .providers import OracleMockProvider
from .session import create_mvp_session
from .suite import MvpAgentCase, MvpAgentSuite, build_suite


@dataclass
class MvpAgentRunConfig:
    """Configuration for one offline (mock) or live M4 suite run."""

    mode: str = 'mock'                    # 'mock' | 'live'
    model: str | None = None
    fixture_dir: str | None = None
    scenario_ids: tuple | None = None
    case_ids: tuple | None = None
    max_steps: int = DEFAULT_MAX_STEPS
    pass_threshold: float = DEFAULT_PASS_THRESHOLD
    provider_max_retries: int = 0


def _config_dict(config: MvpAgentRunConfig) -> dict[str, Any]:
    return {
        'mode': config.mode,
        'model': config.model,
        'fixture_dir': str(config.fixture_dir) if config.fixture_dir else None,
        'scenario_ids': (list(config.scenario_ids)
                         if config.scenario_ids else None),
        'case_ids': list(config.case_ids) if config.case_ids else None,
        'max_steps': int(config.max_steps),
        'pass_threshold': float(config.pass_threshold),
        'provider_max_retries': int(config.provider_max_retries),
    }


def _select_suite(suite: MvpAgentSuite, config: MvpAgentRunConfig
                  ) -> MvpAgentSuite:
    cases = list(suite.cases)
    if config.scenario_ids:
        wanted = set(config.scenario_ids)
        cases = [case for case in cases if case.scenario_id in wanted]
    if config.case_ids:
        wanted_ids = set(config.case_ids)
        cases = [case for case in cases if case.case_id in wanted_ids]
    if not cases:
        raise ValueError('no mvp_agent cases selected')
    if len(cases) == len(suite.cases):
        return suite
    return MvpAgentSuite(schema_version=suite.schema_version,
                         cases=tuple(cases))


def _record_tool_calls(turn_index: int, result: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for item in getattr(result, 'tool_results', ()) or ():
        tool_result = item.get('result')
        if not isinstance(tool_result, Mapping):
            tool_result = {'ok': False, 'status': 'non_object_result',
                           'result': tool_result}
        calls.append({
            'turn_index': int(turn_index),
            'round_index': int(item.get('step', 0) or 0),
            'name': str(item.get('tool') or ''),
            'arguments': deepcopy(item.get('arguments') or {}),
            'ok': bool(tool_result.get('ok')),
            'result': deepcopy(dict(tool_result)),
        })
    return calls


def run_mvp_case(case: MvpAgentCase, provider: Any, *,
                 max_steps: int = DEFAULT_MAX_STEPS,
                 threshold: float = DEFAULT_PASS_THRESHOLD,
                 capture: PayloadCapture | None = None,
                 provider_max_retries: int = 0) -> dict[str, Any]:
    """Run one case through the production agent and grade its state diff."""
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) \
            or max_steps < 1:
        raise ValueError('max_steps must be a positive integer')
    if isinstance(provider_max_retries, bool) \
            or not isinstance(provider_max_retries, int) \
            or provider_max_retries < 0:
        raise ValueError('provider_max_retries must be a non-negative integer')
    session = create_mvp_session(
        case.scenario, case.preseed_landscape_ops)
    initial_landscape = deepcopy(session.landscape)
    initial_sleep_seed = deepcopy(session.sleep_draft)
    initial_observe = session.observe()
    initial_state = snapshot_state(session, initial_observe)
    if dict(initial_observe.get('profile') or {}).get(
            'home_timezone') != 'Asia/Shanghai':
        raise ValueError('fixture profile must use Home Port Asia/Shanghai')

    local_capture = PayloadCapture()
    capturing = CapturingProvider(
        provider, local_capture,
        max_retries=int(provider_max_retries))
    turn_records: list[dict[str, Any]] = []
    turn_states: list[dict[str, Any]] = []
    all_tool_calls: list[dict[str, Any]] = []
    failure_kind: str | None = None

    for turn_index, message in enumerate(case.turns):
        capturing.begin_turn(turn_index)
        context = None
        if turn_index > 0:
            context = {'previous_user_turns': list(case.turns[:turn_index])}
        try:
            agent = SchedulingAgent(capturing, max_steps=max_steps)
            result = agent.run(
                session, message, context=context,
                key=('mvp-agent', case.case_id, turn_index))
        except AgentProviderError:
            failure_kind = 'provider_error'
            break
        except Exception:
            failure_kind = 'agent_error'
            break
        turn_calls = _record_tool_calls(turn_index, result)
        all_tool_calls.extend(turn_calls)
        observe = session.observe()
        turn_state = snapshot_state(session, observe)
        turn_states.append(turn_state)
        turn_records.append({
            'turn_index': turn_index,
            'message': message,
            'content': result.content,
            'steps': int(result.steps),
            'stop_reason': result.stop_reason,
            'model': result.model,
            'tool_calls': deepcopy(turn_calls),
        })

    final_observe = session.observe()
    final_state = snapshot_state(session, final_observe)
    final_content = (turn_records[-1]['content']
                     if turn_records else '')
    bundle = {
        'failure_kind': failure_kind,
        'initial_state': initial_state,
        'final_state': final_state,
        'initial_observe': initial_observe,
        'final_observe': final_observe,
        'turn_records': turn_records,
        'turn_states': turn_states,
        'tool_calls': all_tool_calls,
        'final_content': final_content,
        'initial_landscape': initial_landscape,
        'final_landscape': deepcopy(session.landscape),
        'initial_sleep_seed': initial_sleep_seed,
        'geometry': session.geometry,
    }
    graded = grade_mvp_case(case, bundle, threshold=threshold)
    if failure_kind is not None:
        status = failure_kind
    elif graded['passed']:
        status = 'passed'
    else:
        status = 'failed'
    provider_requests = [record.to_dict()
                         for record in local_capture.records]
    if capture is not None:
        capture.extend(local_capture.records)
    return {
        'case_id': case.case_id,
        'category': case.category,
        'scenario_id': case.scenario_id,
        'provider': getattr(provider, 'name', None),
        'model': getattr(provider, 'model', None),
        'status': status,
        'failure_kind': failure_kind,
        'score': float(graded['score']),
        'passed': bool(graded['passed']),
        'hard_failures': list(graded['hard_failures']),
        'checks': deepcopy(graded['checks']),
        'turns': [
            {'index': index, 'message': message}
            for index, message in enumerate(case.turns)
        ],
        'turn_records': turn_records,
        'turn_states': deepcopy(turn_states),
        'tool_calls': all_tool_calls,
        'initial_state': initial_state,
        'final_state': final_state,
        'provider_requests': provider_requests,
        'final_content': final_content,
    }


def build_report(suite: MvpAgentSuite, records: Sequence[Mapping[str, Any]],
                 provider: Any, config: MvpAgentRunConfig) -> dict[str, Any]:
    total = len(records)
    passed = sum(1 for record in records if record.get('passed'))
    scores = [float(record.get('score', 0.0)) for record in records]
    by_category: dict[str, dict[str, Any]] = {}
    for record in records:
        category = str(record.get('category') or '')
        bucket = by_category.setdefault(
            category, {'total': 0, 'passed': 0, 'scores': []})
        bucket['total'] += 1
        bucket['passed'] += int(bool(record.get('passed')))
        bucket['scores'].append(float(record.get('score', 0.0)))
    for bucket in by_category.values():
        bucket['mean_score'] = (sum(bucket['scores'])
                                / max(1, len(bucket['scores'])))
        del bucket['scores']
    return {
        'schema_version': REPORT_SCHEMA_VERSION,
        'suite_schema_version': suite.schema_version,
        'provider': getattr(provider, 'name', None),
        'model': getattr(provider, 'model', None),
        'config': _config_dict(config),
        'summary': {
            'total_cases': total,
            'passed': passed,
            'pass_rate': (passed / total) if total else 0.0,
            'mean_score': (sum(scores) / total) if total else 0.0,
            'failed': total - passed,
        },
        'by_category': by_category,
        'cases': [
            {
                'case_id': record.get('case_id'),
                'category': record.get('category'),
                'status': record.get('status'),
                'score': record.get('score'),
                'passed': record.get('passed'),
                'hard_failures': record.get('hard_failures', []),
            }
            for record in records
        ],
    }


def run_mvp_agent(config: MvpAgentRunConfig | None = None, *,
                  provider: Any = None,
                  suite: MvpAgentSuite | None = None,
                  capture: PayloadCapture | None = None) -> dict[str, Any]:
    """Run the M4 suite with an injected provider and optional capture hook."""
    if config is None:
        config = MvpAgentRunConfig()
    if config.mode not in ('mock', 'live'):
        raise ValueError("config.mode must be 'mock' or 'live'")
    if isinstance(config.max_steps, bool) or not isinstance(
            config.max_steps, int) or config.max_steps < 1:
        raise ValueError('config.max_steps must be a positive integer')
    threshold = float(config.pass_threshold)
    if isinstance(config.pass_threshold, bool) \
            or not (0.0 <= threshold <= 1.0):
        raise ValueError('config.pass_threshold must be in [0, 1]')
    if suite is None:
        suite = build_suite(fixture_dir=config.fixture_dir,
                            scenario_ids=config.scenario_ids)
    suite = _select_suite(suite, config)
    if provider is None:
        if config.mode == 'mock':
            provider = OracleMockProvider(suite, model=config.model)
        else:
            provider = MiniMaxChatProvider(model=config.model)
            if not getattr(provider, 'ready', True):
                raise ProviderError(
                    'MINIMAX_API_KEY is not set; refusing to start a live run')
    records = [
        run_mvp_case(
            case, provider, max_steps=config.max_steps,
            threshold=threshold, capture=capture,
            provider_max_retries=config.provider_max_retries)
        for case in suite.cases
    ]
    report = build_report(suite, records, provider, config)
    return {
        'schema_version': SUITE_SCHEMA_VERSION,
        'provider': getattr(provider, 'name', None),
        'model': getattr(provider, 'model', None),
        'config': _config_dict(config),
        'records': records,
        'report': report,
    }


def render_report_markdown(report: Mapping[str, Any]) -> str:
    summary = report.get('summary') or {}
    lines = [
        '# rooster_eval M4 MVP Agent Report',
        '',
        f"- Cases: {summary.get('total_cases', 0)}",
        f"- Passed: {summary.get('passed', 0)}",
        f"- Mean score: {float(summary.get('mean_score', 0.0)):.3f}",
        '',
        '| Case | Category | Status | Score | Hard failures |',
        '| --- | --- | --- | ---: | --- |',
    ]
    for item in report.get('cases', ()):
        failures = ', '.join(item.get('hard_failures') or []) or '-'
        lines.append(
            f"| {item.get('case_id')} | {item.get('category')} | "
            f"{item.get('status')} | {float(item.get('score') or 0.0):.3f} | "
            f"{failures} |")
    return '\n'.join(lines) + '\n'


def write_outputs(output_dir, bundle: Mapping[str, Any]) -> None:
    from pathlib import Path

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    report = bundle['report']
    (directory / 'report.json').write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2),
        encoding='utf-8')
    (directory / 'report.md').write_text(
        render_report_markdown(report), encoding='utf-8')
    with (directory / 'traces.jsonl').open('w', encoding='utf-8',
                                           newline='\n') as handle:
        for record in bundle['records']:
            handle.write(json.dumps(record, ensure_ascii=False,
                                    sort_keys=True) + '\n')


__all__ = [
    'MvpAgentRunConfig', 'run_mvp_case', 'run_mvp_agent', 'build_report',
    'render_report_markdown', 'write_outputs', 'MOCK_MODEL_NAME',
]
