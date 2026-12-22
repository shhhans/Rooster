"""Deterministic physiological Pareto planning constants (Layer 3).

Only engineering parameters of the search live here. Every physiological
limit is imported from the Layer 2 public facade (``app.evaluation``); the
Eq 3 long-sleep side threshold mirrors Layer 1's ``BIFURCATION_LONG_HOURS``
because Layer 3 reaches Layer 1 exclusively through the public
``app.sleep_model.api`` surface.
"""
#: Layer 1 Eq (3) long-sleep side boundary (``BIFURCATION_LONG_HOURS`` = 6 h):
#: spontaneous durations above this are on the main-sleep side.
EQ3_LONG_SLEEP_SIDE_HOURS = 6.0

#: Shared Eq (3) search window (mirrors Layer 2 ``natural_search_hours()`` =
#: ``NATURAL_SEARCH_MIN_HOURS`` = 18 h). The gate resolves Eq 3 against the
#: same 18 h floor, so Stage 1 screening and Layer 2 verification agree.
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
