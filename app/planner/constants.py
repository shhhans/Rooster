"""Deterministic physiological Pareto planning constants (Layer 3).

Only engineering parameters of the search live here. Physiological limits are
imported from the public Layer 2 facade (``app.evaluation``) or the registered
public Layer 1 constant subentry (``app.sleep_model.literature``), so model
thresholds cannot drift from their source.
"""
from app.sleep_model.literature import BIFURCATION_LONG_HOURS

#: Layer 1 Eq (3) long-sleep side boundary (``BIFURCATION_LONG_HOURS`` = 6 h):
#: spontaneous durations above this are on the main-sleep side.
EQ3_LONG_SLEEP_SIDE_HOURS = BIFURCATION_LONG_HOURS

#: Shared Eq (3) search window (mirrors Layer 2
#: ``app.evaluation.constants.NATURAL_SEARCH_MIN_HOURS`` = 18 h; that constant
#: is not re-exported by the ``app.evaluation`` public facade in this slice).
#: The gate resolves Eq 3 against the same 18 h floor, so Stage 1 screening
#: and Layer 2 verification agree.
EQ3_SEARCH_HOURS = 18.0

#: Default public planning horizon/parameters.
DEFAULT_HORIZON_HOURS = 120.0
DEFAULT_SCAN_STEP_MINUTES = 30.0
DEFAULT_BEAM_WIDTH = 6
DEFAULT_REFINE_TOP_K = 3
DEFAULT_REFINE_ROUNDS = 2
DEFAULT_MAX_EVALUATED_CANDIDATES = 8

#: Deterministic coordinate shifts used by Stage 2 (minutes).
REFINE_SHIFT_MINUTES = (-30.0, -15.0, 15.0, 30.0)

#: Stage 1 planned main-sleep duration grid (minutes); matches the local
#: 15 min boundary refinement step.
MAIN_SLEEP_GRID_MINUTES = 15.0

#: Small safety margin (hours) keeping datetime microsecond rounding from
#: pushing a boundary just past a strict physiological inequality (Eq 17 /
#: sleep efficiency). It is not a cliff safety margin.
BOUNDARY_EPSILON_HOURS = 1e-6
