"""Deterministic physiological Pareto planning constants (Layer 3).

Only engineering parameters of the search live here. Physiological limits are
imported from the public Layer 2 facade (``app.evaluation``) or the registered
public Layer 1 constant subentry (``app.sleep_model.literature``), so model
thresholds cannot drift from their source.
"""
from __future__ import annotations

import math

from app.evaluation import INERTIA_BUFFER_HOURS, NAP_MAX_HOURS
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

#: Internal block roles. ``main`` is a main-sleep block; ``strategic_nap``
#: matches the Layer 2 strategic-nap track vocabulary.
MAIN_SLEEP_ROLE = 'main'
STRATEGIC_NAP_ROLE = 'strategic_nap'

#: Controlled Strategic Nap opportunity bounds (minutes). The upper bound is
#: the Layer 2 NASA controlled-rest ``NAP_MAX_HOURS``; the 30-40 min lower
#: trigger band mirrors the operational controlled-rest window.
NAP_MIN_DURATION_MINUTES = 30.0
NAP_MAX_DURATION_MINUTES = NAP_MAX_HOURS * 60.0
NAP_DURATION_GRID_MINUTES = 5.0

#: Minimum free-window length that can hold a Strategic Nap plus the mandatory
#: post-wake inertia buffer before the next Duty / fixed Commitment.
NAP_MIN_WINDOW_HOURS = (NAP_MIN_DURATION_MINUTES / 60.0
                        + INERTIA_BUFFER_HOURS)

#: Geometric floor for a main-sleep opportunity: the smallest 15 min grid
#: planned duration strictly above ``NAP_MAX_HOURS`` (45 min) plus the one-grid
#: Stage 1 headroom kept by :meth:`PlannerContext.main_sleep_bounds` (15 min).
_MAIN_SLEEP_GRID_HOURS = MAIN_SLEEP_GRID_MINUTES / 60.0
MAIN_SLEEP_MIN_WINDOW_HOURS = (
    (math.floor(NAP_MAX_HOURS / _MAIN_SLEEP_GRID_HOURS) + 1)
    * _MAIN_SLEEP_GRID_HOURS
    + _MAIN_SLEEP_GRID_HOURS
)

#: Pre-Duty prophylactic nap trigger: elevated continuous wakefulness before
#: an early/overnight Duty (home-local start hour in [21:00, 24:00) or
#: [00:00, 09:00)).
PRE_DUTY_NAP_MIN_WAKE_HOURS = 6.0
NIGHT_OR_EARLY_DUTY_START_HOUR = 21.0
NIGHT_OR_EARLY_DUTY_END_HOUR = 9.0

#: Small safety margin (hours) keeping datetime microsecond rounding from
#: pushing a boundary just past a strict physiological inequality (Eq 17 /
#: sleep efficiency). It is not a cliff safety margin.
BOUNDARY_EPSILON_HOURS = 1e-6
