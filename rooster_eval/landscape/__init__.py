"""Landscape evaluation suite: Track A (read-only rule judgment) + Track B
(Target-Baseline Signed Dice terrain scoring).

Public seam: deterministic suite builder + ``run_landscape`` with an injectable
chat provider (``OracleMockProvider`` for offline mock runs,
``MiniMaxChatProvider`` for live baselines) + strict graders/scorer/report/CLI.
"""
from rooster_eval.ablation.provider import (MiniMaxChatProvider, ProviderError,
                                            ProviderResponse)

from .cli import build_parser, main
from .constants import (AUGMENT_A, AUGMENT_E, AUGMENT_NONE, DEFAULT_MAX_TURNS,
                        EXPECTED_TRACK_A_CASE_COUNT,
                        EXPECTED_TRACK_B_CASE_COUNT, FAILURE_PROVIDER_ERROR,
                        FAILURE_PROVIDER_TIMEOUT, FAILURE_TURN_BUDGET,
                        GRID_POINT_COUNT, GRID_STEP_HOURS, HORIZON_HOURS,
                        PASS_THRESHOLD, REPORT_SCHEMA_VERSION, SCORE_BANDS,
                        SUITE_SCHEMA_VERSION, TRACK_A_TOOLS, TRACK_B_TOOLS,
                        ZERO_DELTA_EPS)
from .grading import grade_track_a_case
from .prompts import SYSTEM_PROMPT, build_case_messages, build_user_prompt
from .providers import MOCK_MODEL_NAME, OracleMockProvider, mock_usage
from .reports import build_report, render_markdown, score_band
from .runner import LandscapeRunConfig, run_landscape
from .scoring import (canonical_landscape_state, canonical_sleep_state,
                      sample_waking_curve, score_track_b_case)
from .session import (augmented_events, augmented_snapshot, baseline_sleep_plan,
                      create_landscape_session)
from .suite import (LandscapeSuite, TrackACaseSpec, TrackBCaseSpec, build_suite,
                    default_suite)

__all__ = [
    'SUITE_SCHEMA_VERSION', 'REPORT_SCHEMA_VERSION', 'GRID_POINT_COUNT',
    'GRID_STEP_HOURS', 'HORIZON_HOURS', 'PASS_THRESHOLD', 'ZERO_DELTA_EPS',
    'SCORE_BANDS', 'EXPECTED_TRACK_A_CASE_COUNT',
    'EXPECTED_TRACK_B_CASE_COUNT', 'DEFAULT_MAX_TURNS',
    'FAILURE_PROVIDER_TIMEOUT', 'FAILURE_PROVIDER_ERROR',
    'FAILURE_TURN_BUDGET', 'TRACK_A_TOOLS', 'TRACK_B_TOOLS', 'AUGMENT_NONE',
    'AUGMENT_A', 'AUGMENT_E', 'SYSTEM_PROMPT', 'MOCK_MODEL_NAME',
    'TrackACaseSpec', 'TrackBCaseSpec', 'LandscapeSuite',
    'LandscapeRunConfig', 'OracleMockProvider', 'MiniMaxChatProvider',
    'ProviderError', 'ProviderResponse', 'build_suite', 'default_suite',
    'augmented_events', 'augmented_snapshot', 'baseline_sleep_plan',
    'create_landscape_session', 'build_case_messages', 'build_user_prompt',
    'mock_usage', 'grade_track_a_case', 'canonical_landscape_state',
    'canonical_sleep_state', 'sample_waking_curve', 'score_track_b_case',
    'score_band', 'run_landscape', 'build_report', 'render_markdown',
    'build_parser', 'main',
]
