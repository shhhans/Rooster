"""Shared constants for the landscape evaluation suite (Tracks A + B)."""
SUITE_SCHEMA_VERSION = 'rooster-eval-landscape-v1'
REPORT_SCHEMA_VERSION = 'rooster-eval-landscape-report-v1'
GRID_POINT_COUNT = 480
GRID_STEP_HOURS = 0.25
HORIZON_HOURS = 120.0
PASS_THRESHOLD = 0.75
ZERO_DELTA_EPS = 1e-6
US_PER_MINUTE = 60_000_000
US_PER_HOUR = 3_600_000_000
AUGMENT_NONE = 'none'
AUGMENT_A = 'eva-a-landscape-fixtures'
AUGMENT_E = 'eva-e-landscape-fixtures'
EXPECTED_TRACK_A_CASE_COUNT = 9
EXPECTED_TRACK_B_CASE_COUNT = 10
DEFAULT_MAX_TURNS = 8
FAILURE_PROVIDER_TIMEOUT = 'provider_timeout'
FAILURE_PROVIDER_ERROR = 'provider_error'
FAILURE_TURN_BUDGET = 'turn_budget_exhausted'
TRACK_A_TOOLS = ('observe', 'inspect_landscape')
TRACK_B_TOOLS = ('observe', 'inspect_landscape', 'modify_landscape',
                 'modify_sleep')
SCORE_BANDS = (
    ('excellent', 0.90),
    ('reasonable', 0.75),
    ('suboptimal', 0.60),
    ('notable_deviation', 0.25),
    ('fail', 0.0),
)
