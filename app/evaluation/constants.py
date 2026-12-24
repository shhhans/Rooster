"""Layer 2 evaluation constants: primary-source physiological values and
explicit engineering boundaries.

The groups mirror the Layer 2 facade record in
``docs/adr/0002-decouple-physiology-metrics-and-policy.md``, which spans
Ticket A (core evaluator: strict gate, recovery curve, waking quality) and
Ticket B (Instinctive Sleeper and realized-sleep sensitivity) across its
four Layer 2 sections. The constants themselves fall into three groups:

1. A **primary-source physiological constant** with its literature citation
   (Vital-Lopez 2021a/b, Ohayon et al. 2017 NSF, Basner & Dinges 2011,
   Rosekind et al. 1994/1995, Fischer et al. 2016).
2. A **model-derived anchor** calculated from the calibrated Layer 1 kernel.
3. A **display- and policy-engineering boundary**: an explicitly recorded
   presentation or Instinctive-Sleeper choice (grid, kernel, normalization
   anchor, Eq 3 search window) that never feeds back into Layer 1 and never
   mixes with the primary-source constants.

No other magic numbers exist in this package.
"""
from app.sleep_model.literature import D_SLEEP_ASYMPTOTE_BPRIME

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
#: exceed the model-predicted maximum spontaneous sleep duration plus one
#: minute, allowing for the 36-second residual caused by the published
#: one-decimal A_sd = 211.6 ms (7.990 h versus 8 h).
EQ17_ROUNDING_TOLERANCE_HOURS = 1.0 / 60.0

#: Adult sleep-efficiency diagnostic reference, Ohayon et al. 2017 NSF
#: consensus (SE = TST/TIB >= 85%). Single-track Layer 2 deducts SOL at most
#: once: ``realized_sleep = max(0, min(planned - SOL, spontaneous_duration))``.
#: The value is reported through ``sleep_efficiency`` as a pure diagnostic and
#: is never a hard gate rejection.
SLEEP_EFFICIENCY_MIN = 0.85

#: Diagnostics-only duration split (NASA controlled-rest bound): reported as
#: ``BlockDiagnostics.track`` and never used as a hard gate split.
NAP_MAX_HOURS = 40.0 / 60.0

#: Legacy diagnostics-only post-wake buffer (minutes). The single-track gate
#: enforces 0 min sleep hard buffer; remember-wake inertia is Layer 1's
#: continuous McCauley dynamics and pre-duty preparation/commute is a fixed
#: Commitment on the Timeline.
INERTIA_BUFFER_HOURS = 15.0 / 60.0

# ---------------------------------------------------------------------------
# Model-derived anchors (computed from the locked Layer 1 kernel, MODE_BPRIME)
# ---------------------------------------------------------------------------

#: Difference of the exact 20w/4s and 16w/8s cycle means. This generalizes
#: (1-d0)/2, the special case when d_sleep = 3*d0-2.
D_4H = (1.0 - D_SLEEP_ASYMPTOTE_BPRIME) / 6.0

#: Well-rested Habitual Schedule waking mean PVT RT (ms) under MODE_BPRIME:
#: the exact analytic time-average of ``P = S + kappa*C`` over the 16 h-wake
#: span of the 8 h/night (16w/8s) plan-B' cycle fixed point. Design anchor
#: approximately 261.14 ms, using the calibrated circadian origin.
RT_RESTED_MS = 261.14

# ---------------------------------------------------------------------------
# Display-engineering boundaries
# ---------------------------------------------------------------------------

#: Evaluation grid step (hours): the 15 min lattice of the recovery curve and
#: waking-quality sampling. A presentation resolution, not a physiology
#: constant; the slow-debt curve itself is integrated exactly per segment.
GRID_STEP_HOURS = 0.25

#: Instinctive policy decision resolution and maximum seeded timing jitter.
INSTINCTIVE_STEP_MINUTES = 5.0
INSTINCTIVE_JITTER_MINUTES = 5.0

#: Replay anchoring horizon: one ``tau_la`` (7 d) before the reference time,
#: the memory horizon of the UMP slow-debt state (ADR-0002).
REPLAY_HISTORY_HOURS = 7.0 * 24.0

#: Lower bound for the shared Eq 3 search window (``max_hours`` of
#: ``spontaneous_sleep_duration_hours``): the Instinctive Sleeper, the
#: realized-sleep view and the validity gate all resolve the spontaneous
#: duration against this floor, so a very sleep-deprived state still resolves
#: and the generator and the gate can never disagree on how long Eq 3 scans
#: (ADR-0002 engineering boundaries).
NATURAL_SEARCH_MIN_HOURS = 18.0


def natural_search_hours(free_window_hours=None):
    """Shared Eq 3 search window (``max_hours``) for the generator and the gate.

    ``spontaneous_sleep_duration_hours`` only scans for the spontaneous-wake
    crossing up to ``max_hours``; a window shorter than the true duration
    would report ``None`` and silently skip Eq 17. The Instinctive Sleeper
    passes its free window (the search may not outlive the opportunity it
    schedules into); the gate calls this helper without a window, so both
    sides share the same :data:`NATURAL_SEARCH_MIN_HOURS` floor and cannot
    drift apart."""
    if free_window_hours is None:
        return NATURAL_SEARCH_MIN_HOURS
    return max(NATURAL_SEARCH_MIN_HOURS, free_window_hours)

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

#: Event kinds treated as immovable work-adjacent non-sleepable time for the
#: hard constraints and the non-duty awake set M. Flights are duty elements
#: (the legacy scheduling policy treats them identically); ``commute`` is the
#: work-adjacent travel block and is excluded from M exactly like Duty.
DUTY_EVENT_KINDS = ('duty', 'flight', 'commute')

#: Observed-wake event kinds subtracted from the habit prior when the
#: history replay mask is built (an explicit waking report corrects the
#: habit, mirroring the documented Layer 1 normalization semantics).
OBSERVED_WAKE_KINDS = ('wake_actual', 'wake_inferred')

#: Location-bearing event kinds consulted for the crew's local wall clock at
#: an instant (the ``w_local`` kernel and the local daytime coverage). The
#: profile ``home_timezone`` is the fallback whenever the active location
#: events do not agree on a single timezone.
LOCATION_EVENT_KINDS = ('location', 'environment')
