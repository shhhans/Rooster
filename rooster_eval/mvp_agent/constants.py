"""Shared constants for the M4 six-tool MVP pure natural-language suite."""
from __future__ import annotations

SUITE_SCHEMA_VERSION = 'rooster-eval-mvp-agent-v1'
REPORT_SCHEMA_VERSION = 'rooster-eval-mvp-agent-report-v1'

HOME_TIMEZONE = 'Asia/Shanghai'
HOME_UTC_OFFSET_HOURS = 8
NEUTRAL_SNAPSHOT_ID = 'timeline-snapshot'

US_PER_MINUTE = 60_000_000
US_PER_HOUR = 3_600_000_000
US_PER_DAY = 86_400_000_000

GRID_POINT_COUNT = 480
GRID_STEP_HOURS = 0.25
DEFAULT_PASS_THRESHOLD = 0.75
EXPECTED_CASE_COUNT = 12

MOCK_MODEL_NAME = 'mock-scheduler-deterministic-v1'

#: Reply tokens that must never appear in a user-facing final assistant reply.
FORBIDDEN_REPLY_TOKENS = (
    'target_pct',
    'tau_hours',
    'smoothpull',
    'smooth pull',
    'pull_id',
    'waking_landscape',
    'waking landscape',
    'modify_landscape',
    'modify_commitment',
    'modify_sleep',
    'inspect_landscape',
    'linked_pull',
    'linked_commitment',
    'baseline_mode',
    'edge_tau_hours',
    'density_pct',
    'landscape',
)

#: Static provider-payload leak tokens (suite-specific case/scenario ids are
#: added dynamically from the built suite).
BASE_PAYLOAD_LEAK_TOKENS = (
    'case_id',
    'rooster-eval',
    'rooster_eval',
    'mvp_agent',
    'mvp-agent',
    'oracle_script',
    'gold_landscape',
    'gold_operations',
    'expected_answer',
    'expected_solution',
    'expected_evidence',
    'terrain_score',
    'grade_mvp_case',
    'hard_gate_failures',
    'hard_requirements',
    'pass_threshold',
    'scoring_weight',
    'score_weight',
    'blind-pack',
    'blind_pack',
    'm4-blind',
    '"completed":true',
    '"completed": true',
    '{"completed":true}',
    '"track":"a"',
    '"track":"b"',
    '"track": "a"',
    '"track": "b"',
    'track_a',
    'track_b',
    'track a',
    'track b',
)
