"""Understanding v2 evaluation suite (Eva A-F x T1-T7, observe-only).

Public seam: deterministic suite builder + ``run_understanding`` with an
injectable chat provider (``OracleMockProvider`` for offline mock runs,
``MiniMaxChatProvider`` for live baselines) + strict grader/report/CLI.
"""
from rooster_eval.ablation.provider import (MiniMaxChatProvider, ProviderError,
                                            ProviderResponse)

from .cli import build_parser, main
from .grading import (compare_answer, extract_observed_event_ids, grade_scenario,
                      strict_json_loads, trace_observation, validate_schema)
from .prompts import SYSTEM_PROMPT, build_scenario_messages, build_user_prompt
from .providers import MOCK_MODEL_NAME, OracleMockProvider, gold_batch_content
from .reports import REPORT_SCHEMA_VERSION, build_report, render_markdown
from .runner import (DEFAULT_MAX_TURNS, FAILURE_PROVIDER_ERROR,
                     FAILURE_PROVIDER_TIMEOUT, FAILURE_TURN_BUDGET,
                     UnderstandingRunConfig, run_understanding)
from .session import baseline_sleep_plan, create_scenario_session
from .suite import (EXPECTED_QUESTION_COUNT, EXPECTED_SCENARIO_COUNT,
                    QUESTION_TYPES, QUESTIONS_PER_SCENARIO, SUITE_SCHEMA_VERSION,
                    T7_FLOAT_FIELDS, T7_FLOAT_TOLERANCE, QuestionSpec,
                    ScenarioSpec, UnderstandingSuite, build_suite, default_suite)

__all__ = [
    'SUITE_SCHEMA_VERSION', 'REPORT_SCHEMA_VERSION', 'QUESTION_TYPES',
    'QUESTIONS_PER_SCENARIO', 'EXPECTED_SCENARIO_COUNT',
    'EXPECTED_QUESTION_COUNT', 'T7_FLOAT_TOLERANCE', 'T7_FLOAT_FIELDS',
    'DEFAULT_MAX_TURNS', 'FAILURE_PROVIDER_TIMEOUT', 'FAILURE_PROVIDER_ERROR',
    'FAILURE_TURN_BUDGET', 'SYSTEM_PROMPT', 'MOCK_MODEL_NAME',
    'QuestionSpec', 'ScenarioSpec', 'UnderstandingSuite',
    'UnderstandingRunConfig', 'OracleMockProvider', 'MiniMaxChatProvider',
    'ProviderError', 'ProviderResponse',
    'build_suite', 'default_suite', 'baseline_sleep_plan',
    'create_scenario_session', 'build_scenario_messages', 'build_user_prompt',
    'gold_batch_content', 'strict_json_loads', 'validate_schema',
    'compare_answer', 'extract_observed_event_ids', 'trace_observation',
    'grade_scenario', 'run_understanding', 'build_report', 'render_markdown',
    'build_parser', 'main',
]
