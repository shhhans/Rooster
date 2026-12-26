"""M4 six-tool MVP pure natural-language evaluation suite.

Public entry points:

- :func:`build_suite` / :func:`default_suite` — deterministic 12-case suite;
- :func:`run_mvp_agent` / :func:`run_mvp_case` — injectable-provider runner
  over the real production ``SchedulingAgent`` + ``PlannerToolSession``;
- :class:`PayloadCapture` / :class:`CapturingProvider` / :func:`scan_capture`
  — provider-boundary full-round request capture and anti-leak scanner;
- :func:`grade_mvp_case` — equivalence-aware state-diff grader;
- :func:`export_blind_pack` — anonymized shuffled blind-judgment material.
"""
from .blind import build_blind_pack, export_blind_pack, summarize_initial_observe
from .capture import (CapturedRequest, CapturingProvider, PayloadCapture,
                      leak_tokens_for_suite, scan_capture, scan_payload)
from .constants import (DEFAULT_PASS_THRESHOLD, EXPECTED_CASE_COUNT,
                        FORBIDDEN_REPLY_TOKENS, HOME_TIMEZONE,
                        MOCK_MODEL_NAME, REPORT_SCHEMA_VERSION,
                        SUITE_SCHEMA_VERSION, US_PER_MINUTE)
from .grading import (canonical_commitments, canonical_landscape_state,
                      canonical_sleep_state, grade_mvp_case, snapshot_state)
from .providers import OracleMockProvider
from .runner import (MvpAgentRunConfig, build_report, render_report_markdown,
                     run_mvp_agent, run_mvp_case, write_outputs)
from .session import create_mvp_session, load_scenario_map
from .suite import (MvpAgentCase, MvpAgentSuite, build_suite, default_suite,
                    local_interval, SEARCH_ARGS)

__all__ = [
    'SUITE_SCHEMA_VERSION',
    'REPORT_SCHEMA_VERSION',
    'EXPECTED_CASE_COUNT',
    'HOME_TIMEZONE',
    'DEFAULT_PASS_THRESHOLD',
    'FORBIDDEN_REPLY_TOKENS',
    'MOCK_MODEL_NAME',
    'SEARCH_ARGS',
    'US_PER_MINUTE',
    'MvpAgentCase',
    'MvpAgentSuite',
    'MvpAgentRunConfig',
    'build_suite',
    'default_suite',
    'local_interval',
    'load_scenario_map',
    'create_mvp_session',
    'OracleMockProvider',
    'CapturedRequest',
    'CapturingProvider',
    'PayloadCapture',
    'scan_payload',
    'scan_capture',
    'leak_tokens_for_suite',
    'canonical_commitments',
    'canonical_landscape_state',
    'canonical_sleep_state',
    'snapshot_state',
    'grade_mvp_case',
    'run_mvp_case',
    'run_mvp_agent',
    'build_report',
    'render_report_markdown',
    'write_outputs',
    'summarize_initial_observe',
    'build_blind_pack',
    'export_blind_pack',
]
