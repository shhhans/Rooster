"""Layer 2 evaluation constants: primary-source physiological values and
explicit display-engineering boundaries.

Every number in this module is exactly one of two things, mirroring
``docs/adr/0002-decouple-physiology-metrics-and-policy.md``:

1. A **primary-source physiological constant** with its literature citation
   (Vital-Lopez 2021a/b, Ohayon et al. 2017 NSF, Basner & Dinges 2011,
   Rosekind et al. 1994/1995, Fischer et al. 2016), or
2. A **display-engineering boundary**: an explicitly recorded presentation
   choice (grid, kernel, normalization anchor) that never feeds back into
   Layer 1 and never mixes with the primary-source constants.

No other magic numbers exist in this package.
"""
from app.sleep_model.literature import D0, MODE_BPRIME  # noqa: F401  (re-exported)

# ---------------------------------------------------------------------------
# Primary-source physiological constants
# ---------------------------------------------------------------------------

#: PVT mean response time impairment threshold, the 0.06% BAC equivalent of
#: the UMP population calibration (Vital-Lopez, Balkin & Reifman 2021b,
#: "Optimal sleep and work schedules to maximize alertness", Sleep 44(11):
#: zsab144; UMP lineage Ramakrishnan et al. 2016b, Sleep 39(1)). Roughly
#: equivalent to 19 h of continuous wakefulness with a 2x crash-risk increase.
PVT_IMPAIRMENT_RT_MS = 340.0

#: Sleep-onset latency hard gate (minutes). Ohayon et al. 2017 (National Sleep
#: Foundation sleep-quality recommendations, Sleep Health 3(1)) place the
#: adult SOL boundary between normal and difficult onset at 30 min. The hard
#: gate sits at 30 min -- not 15 min -- because the zsaa263 SOL model carries
#: a 4.0 min mean (5.4 min global) RMSE (Vital-Lopez et al. 2021a, Sleep
#: 44(5):zsaa263), which lacks the statistical resolution to hard-reject at
#: the 15 min optimal band edge.
SOL_HARD_GATE_MINUTES = 30.0

#: Sleep-onset latency optimal band (minutes), Ohayon et al. 2017: adult
#: SOL <= 15 min marks high-quality initiation. Informational: the band is
#: reported per block (``sol_optimal``) and never hard-gates by itself.
SOL_OPTIMAL_BAND_MINUTES = 15.0

#: zsab144 Equation (18) hard constraint: a block whose predicted SOL is
#: >= 15 min must plan at least 1.0 h, so a high-latency onset cannot be
#: woken before any effective sleep has accrued.
EQ18_SOL_MINUTES = 15.0
EQ18_MIN_PLAN_HOURS = 1.0

#: zsab144 Equation (17) hard constraint: planned sleep duration must not
#: exceed the model-predicted maximum spontaneous sleep duration
#: (``planned_hours <= spontaneous_duration_hours``). No numeric constant:
#: the comparison itself is the constraint, evaluated through the public
#: ``spontaneous_sleep_duration_hours`` kernel (Eq 3, zsaa263).

#: Adult sleep-efficiency lower bound, Ohayon et al. 2017 NSF consensus
#: (SE = TST/TIB >= 85%). Layer 2 deducts SOL at most once:
#: ``realized_sleep = max(0, min(planned - SOL, spontaneous_duration))``.
SLEEP_EFFICIENCY_MIN = 0.85

#: NASA controlled-rest / strategic-nap opportunity bound: planned cockpit
#: rest <= 40 min (Rosekind et al. 1994, NASA TM-108839; Rosekind et al.
#: 1995, J Sleep Res 4(S2):62-66; average obtained sleep 26 min).
NAP_MAX_HOURS = 40.0 / 60.0

#: Post-wake sleep-inertia buffer before Duty / fixed Commitments (minutes):
#: the operational 15 min wake-and-brief transition that accompanies the
#: NASA 40 min controlled-rest bound (Rosekind et al. 1994/1995).
INERTIA_BUFFER_HOURS = 15.0 / 60.0

# ---------------------------------------------------------------------------
# Model-derived anchors (computed from the locked Layer 1 kernel, MODE_BPRIME)
# ---------------------------------------------------------------------------

#: Well-rested initial sleep debt of the UMP kernel, d0 = L0/U = 140/497
#: (re-exported from ``app.sleep_model.literature``).
D0 = D0

#: Analytic MODE_BPRIME 4 h/night steady-state slow-debt deviation. At any
#: fixed point the exact 24 h cycle mean of ``d`` is
#: ``(wake_hours + sleep_hours * d_sleep) / 24`` with the plan-B' asymptote
#: ``d_sleep = 3*d0 - 2``; for 20 h wake / 4 h sleep this is
#: ``(20 + 4*(3*d0 - 2))/24 - d0 = (1 - d0)/2 ~= 0.3592``. This is the
#: ReserveScore normalization scale.
D_4H = (1.0 - D0) / 2.0

#: Well-rested Habitual Schedule waking mean PVT RT (ms) under MODE_BPRIME:
#: the exact analytic time-average of ``P = S + kappa*C`` over the 16 h-wake
#: span of the 8 h/night (16w/8s) plan-B' cycle fixed point. Design anchor
#: 226.9 ms; the exact analytic derivation from the locked kernel gives
#: ~227.5 ms (the difference is the integration convention of a display
#: normalization and is immaterial for the clip below). Recorded as a display
#: engineering boundary; ``tests`` pin it to the kernel derivation within
#: 2 ms.
RT_RESTED_MS = 226.9

# ---------------------------------------------------------------------------
# Display-engineering boundaries
# ---------------------------------------------------------------------------

#: Evaluation grid step (hours): the 15 min lattice of the recovery curve and
#: waking-quality sampling. A presentation resolution, not a physiology
#: constant; the slow-debt curve itself is integrated exactly per segment.
GRID_STEP_HOURS = 0.25

#: Pre-t0 history shown by the recovery curve (hours): the grid spans
#: ``[t0 - CURVE_HISTORY_HOURS, t0 + horizon]``.
CURVE_HISTORY_HOURS = 48.0

#: Required observed-history warm-up (hours): the snapshot's observed sleep
#: history must reach at least this far before the reference time so the
#: causal 24 h averaging window at t0 is grounded in real history rather than
#: the habit prior alone.
WARMUP_REQUIREMENT_HOURS = 24.0

#: Pre-fixed local daytime activity window of the ``w_local`` kernel (local
#: clock hours). Deliberately wall-clock based and never derived from body
#: CBT (which would double-count the UMP kernel's kappa*C circadian term).
W_LOCAL_DAY_START_HOUR = 7.0
W_LOCAL_DAY_END_HOUR = 23.0

#: Event kinds treated as immovable Duty for the hard constraints and the
#: non-duty awake set. Flights are duty elements (the legacy scheduling
#: policy treats them identically).
DUTY_EVENT_KINDS = ('duty', 'flight')

#: Observed-wake event kinds subtracted from the habit prior when the
#: history replay mask is built (an explicit waking report corrects the
#: habit, mirroring the documented Layer 1 normalization semantics).
OBSERVED_WAKE_KINDS = ('wake_actual', 'wake_inferred')

#: Location-bearing event kinds consulted for the crew's local wall clock at
#: an instant (the ``w_local`` kernel and the local daytime coverage). The
#: profile ``home_timezone`` is the fallback whenever the active location
#: events do not agree on a single timezone.
LOCATION_EVENT_KINDS = ('location', 'environment')
