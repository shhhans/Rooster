# Decouple physiology prediction, outcome metrics, and planning policy

We separate Rooster's computation into three strictly one-way layers instead of mixing biological equations, subjective penalties, and search heuristics in the same modules:

1. **Physiology Model**: Pure objective state simulation from history and planned inputs (sleep pressure, circadian phase/amplitude, melatonin, sleep inertia, and **Sleep Feasibility**), with zero subjective weights, utility penalties, or duty-alertness loss terms.
2. **Outcome Metrics**: Transparent, uncombined per-dimension measurements computed from the physiology trace and **Timeline**—off-duty awake energy/duration, sleep quality and integrity, circadian recovery speed, and deviation from **Habit** / **Commitment**s—alongside per-dimension deltas against the user's **Habitual Schedule**.
3. **Policy / Agent**: Consumes the **Validity** gate (hard constraints + **Sleep Feasibility**) and the multi-dimensional **Efficacy** deltas to make and explain trade-offs, rather than relying on a single black-box scalar utility score.

## Consequences

- The physiology model can be calibrated and verified independently against sleep-science literature without planning heuristics distorting its outputs.
- Schedule verification uses a binary **Validity** gate plus transparent multi-dimensional deltas vs. **Habitual Schedule** (allowing clear Pareto wins and explicit surfacing of trade-offs) instead of brittle magic weights.
- Existing coupled scoring paths (`physiological_loss` integrated over `duty` spans, `utility = 100 * (1 - total)` in `engine.py`, and `S`-only `sleep_feasibility.py`) are treated as legacy debt to be migrated to this boundary.

## Layer 2 facade (Route 2, Ticket A + Ticket B): strict gate, causal recovery curve, waking quality, Instinctive Sleeper, realized sensitivity

The Layer 2 facade lives in the `app.evaluation` package (`evaluate_sleep_plan`,
`compare_sleep_plans`, `simulate_instinctive_schedule`), decoupled from the legacy
`app/planning/evaluation.py` / `engine.py` scoring
paths (zero legacy blast radius; all legacy tests untouched). It spans Ticket A (the core
evaluator: strict gate, causal recovery curve, waking quality) and Ticket B (the Instinctive
Sleeper and the realized-sleep sensitivity view). It consumes Layer 1's public APIs
verbatim -- `MODE_BPRIME`, `advance_ump`, `alertness_impairment`, `sleep_latency_minutes`,
`spontaneous_sleep_duration_hours`, `cliff_analysis`, and the `api.compute` trajectory rows that
carry the entrained-baseline `delta_phi` -- and never reaches model internals.

**Replay and causality contract.** The default view assumes planned sleep occurs in full. The UMP slow-debt state is replayed through the public
analytic kernel over a sleep mask that fills unobserved history with the profile's habitual schedule
(the UMP analogue of Layer 1's habit prior), overlays observed sleep, and lets explicit observed-wake
reports subtract habit sleep where they contradict it. The replay is anchored on the habit-cycle
fixed point (converged via `advance_ump`) at the last habitual wake boundary one `tau_la` (7 d) --
the kernel's memory horizon -- before the reference time, so a well-rested **Habitual Schedule**
reproduces the exact plan-B' cycle. For the canonical 16w/8s Habitual Schedule every causal
24 h average of `d` equals the calibrated 16w/8s mean `D_MEAN_HABITUAL_BPRIME`
(about 0.31457595), giving `|D_bar| < 1e-12`; other habitual sleep lengths have their
own steady-state offset relative to this reference.
The instantaneous endpoint deviation instead uses `d(t_end) - d0`, with `d0 = 140/497`.
The evaluator requires the snapshot's observed sleep
history to reach at least 24 h before the reference time so the causal window at t0 is grounded in
real history; the curve spans `[t0 - 48 h, t0 + horizon]` with exact per-segment analytic
integration (never a Riemann sum), and forks meet at t0 with a zero jump.
Overlapping candidate sleep blocks are rejected upfront with `ValueError` before invoking Layer 1.

### Layer 2 primary-source physiological constants

| Constant | Value | Source |
|---|---|---|
| PVT mean RT impairment threshold (0.06% BAC) | `340 ms` (about 19 h continuous wake; 2x crash risk) | Vital-Lopez, Balkin & Reifman 2021b, *Sleep* 44(11):zsab144 (UMP lineage: Ramakrishnan et al. 2016b, *Sleep* 39(1)) |
| SOL hard gate / optimal band (adult) | `30 min` hard, `15 min` optimal | Ohayon et al. 2017, NSF sleep-quality recommendations, *Sleep Health* 3(1) |
| Hard-gate placement rationale | The zsaa263 SOL model carries a 4.0 min mean (5.4 min global) RMSE, so the hard gate sits at 30 min -- not at the 15 min optimal edge -- because a 15/15.5 min hard split lacks statistical resolution | Vital-Lopez et al. 2021a, *Sleep* 44(5):zsaa263 |
| Eq 17 (main sleep) | `planned_hours <= spontaneous_duration_hours + 1/60 h` | zsab144, Eq (17); the one-minute tolerance absorbs the 36-second residual from published `A_sd = 211.6 ms` (7.990 h vs 8 h) |
| Eq 18 (high-latency minimum) | `SOL >= 15 min => planned_hours >= 1.0 h` | zsab144, Eq (18) hard constraint |
| Adult sleep efficiency | diagnostic reference `SE = realized/planned` with SOL deducted at most once; **not** a single-track hard gate rejection | Ohayon et al. 2017 NSF |
| PVT response speed | duration-weighted mean of `1000 / RT(t)` (s^-1) over M, a continuous-time adaptation | Basner & Dinges 2011, *Sleep* 34(5) |
| Diagnostics-only duration label | `track = strategic_nap` for planned `<= 40 min`, else `main_sleep`; label only, no hard track split | Rosekind et al. 1994 (NASA TM-108839), 1995 (*J Sleep Res* 4(S2)) |
| Sleep hard buffer | `0 min`; all Sleep Blocks are judged by one single-track rule set (hard non-overlap, SOL <= 30 min, Eq 18, Eq 17) | zsab144; post-wake inertia is Layer 1 continuous McCauley dynamics |
| Circadian misalignment metric | internal-phase Composite Phase Deviation (daily displacement + day-to-day jump) computed directly on Layer 1's `delta_phi(t)` | Fischer, Vetter & Roenneberg 2016, *Sci Rep* 6:38601 |
| Multidimensional sleep-health framing | outcome dimensions reported separately (no single utility scalar) | Buysse 2014, *Sleep* 37(1) (RU-SATED) |
| Well-rested slow-debt level | `d0 = 140/497`, `d_sleep = -1.05627216`, habitual cycle mean `0.31457595` | calibrated Layer 1, ADR-0003 |
| 4 h/night steady-state deviation | `D_4h = (1 - d_sleep)/6 ~= 0.342712`, the difference between 20w/4s and 16w/8s cycle means | analytic; generalizes `(1-d0)/2`, the special case `d_sleep = 3*d0-2` |
| Well-rested waking mean RT | `RT_rested = 261.14 ms`, analytic 07:00–23:00 mean of `P = S + kappa*C` | calibrated MODE_BPRIME, circadian origin 5.0 h |

### Display engineering boundaries (never mixed with the constants above)

- `ReserveScore(t) = 100 * exp(-max(0, D_bar(t)) / D_4h)`: a 0-100 presentation mapping of the
  causal slow-debt curve; reaches 100 on a well-rested **Habitual Schedule**.
- `W_eff = integral over M of w_local(t) * clip((340 - RT(t)) / (340 - RT_rested), 0, 1) dt` over
  the non-duty awake set `M`, with `w_local` the pre-fixed local daytime activity window (07:00-23:00
  local wall clock at each instant, declared location events with the home timezone as fallback).
  Work-adjacent non-sleepable spans — **Duty**, `flight` and `commute` (`kind == 'commute'`) — plus
  fixed **Commitment**s are excluded from `M`, and any planned sleep is excluded too.
  `w_local` is deliberately wall-clock based and never derived from body CBT: the UMP kernel's
  `kappa * C(t)` circadian term is already inside `RT`, so a CBT-based kernel would double-count it.
  The clip makes the anti-gaming property exact: waking hours at or above 340 ms contribute zero.
- The 15 min (`0.25 h`) evaluation grid is a display resolution; waking-quality statistics (mean,
  P95, peak, response speed) sample each grid-aligned piece of `M` at its midpoint, while the
  slow-debt curve itself is integrated exactly per segment.
- Internal-day anchoring of the CPD windows at the reference time (internal time, not wall clock)
  eliminates timezone-switch artifacts and avoids any small-denominator blowup (means and
  differences only).

### Instinctive Sleeper and realized-sleep engineering boundaries

The Instinctive Sleeper checks a five-minute decision grid with a default 30 min SOL
trigger and a configurable 15 min trigger. It admits a sleep opportunity only on
the long-sleep side of Layer 1's `BIFURCATION_LONG_HOURS` (6 h) boundary -- or where
Eq 3 finds no spontaneous termination within the shared search window (`natural is None`:
the onset is admitted as an open-ended opportunity clipped to the free window) -- because
SOL alone can be low while the model predicts a short daytime sleep. Generated blocks
are clipped to work-adjacent Duty / flight / commute / fixed Commitment / horizon
boundaries and are judged by the same single-track gate as every other plan (no extra
85% SE admission; Eq 18 applies when SOL >= 15 min; zero post-wake sleep hard buffer).
Seeded runs use a local random generator with 0-5 min onset delay and 0-5 min wake
advance. No eligible block reports the failure kind `no_valid_sleep_placement`; a
generated plan failing the gate reports the kind `gate_failure` together with the unique
gate failure codes. The kinds are the `FailureKind` str enum (`app.evaluation.FailureKind`),
and the kind is never reused as a reason code: `failure_reasons` carries only
ValidityGate failure codes (empty for `no_valid_sleep_placement`). This long-sleep
policy is an engineering choice using a model boundary, not a clinical rule; short
strategic naps are not generated by it. `simulate_instinctive_schedule` defaults
`enable_sleep_inertia=True` (calibrated McCauley et al. 2024 overlay) with an explicit
boolean switch to disable it.

**Shared Eq 3 search window.** `NATURAL_SEARCH_MIN_HOURS = 18.0` is the shared lower
bound of the Eq 3 spontaneous-duration search (`max_hours` of
`spontaneous_sleep_duration_hours`). The Instinctive Sleeper searches
`natural_search_hours(free_window_hours)` (the search never outlives the opportunity it
schedules into); the gate calls `natural_search_hours()` with no explicit window, so the
generator and the gate resolve Eq 3 against the same 18 h floor and cannot drift apart.
This is an engineering choice, not a physiology constant.

**Single-track Validity Gate (Issue #24).** The former 40 min hard track split,
the NSF `SE >= 85%` hard rejection (`sleep_efficiency_below_85`) and the 15 min
post-wake hard buffer (`nap_inertia_buffer_violation`) are removed. Every Sleep
Block uniformly obeys: hard non-overlap with Duty / flight / commute / fixed
Commitment; `SOL <= 30 min`; Eq 18 (`SOL >= 15 min => planned >= 1.0 h`); and
Eq 17 (`planned <= D_max + 1 min tolerance`). `BlockDiagnostics.track`,
`sleep_efficiency` and `inertia_buffer_ok` remain backward-compatible pure
diagnostic fields, and the legacy `ValidityGate.criteria` keys stay true for
schema stability. `kind == 'commute'` is treated as work-adjacent non-sleepable
time exactly like Duty (hard no-overlap and excluded from `M`/`W_eff`).
`evaluate_sleep_plan`, `simulate_instinctive_schedule`, `plan_sleep_schedules`
and `FastKernel` default `enable_sleep_inertia=True` (calibrated McCauley 2024
Eq 7+9 overlay) while retaining an explicit boolean switch to disable it.
Duty-adjacent short main-sleep fragments (`1.0-1.7 h`) are no longer buffered by
a gate hard rule; their wake inertia is carried continuously by Layer 1 `h(t)`,
and pre-duty preparation/commute belongs to a fixed Commitment on the Timeline.

**Cliff-margin clock frame.** `cliff_analysis` receives `wake_start` projected into the
planned onset's fixed UTC offset, so `state_clock_hours` and `planned_onset_clock_hours`
live in one continuous clock frame where the planned-onset projection can exceed 24.
`cliff_margin_hours = planned onset - critical onset` is therefore the **physical hour
difference** between the two onsets (positive: long-sleep side; negative: short-nap side);
it is frame-invariant across DST. Consumers needing a wall-clock hour take the value
`mod 24`.

The optional realized-sleep view advances wakefulness through SOL, then evaluates
Eq 3 from the actual onset state and clock. It propagates only the resulting sleep
intervals, recomputing the phase track and waking mask; these are sensitivity
estimates, not observed sleep. The planned report remains unchanged.

### Documented interaction of Eq 17 with the plan-B' fixed point

At the calibrated 16w/8s fixed point, a 23:00 onset has approximately 11.7 min SOL,
7.990 h spontaneous duration, and 97.6% sleep efficiency. The one-minute Eq 17 tolerance
allows the canonical 8 h night to pass; substantially over-long sleeps still fail.

The evaluator replays the public MODE_BPRIME kernel from a habitual-cycle fixed point,
whereas `api.compute` initializes its UMP trace from the Layer 1 prior and its own history
window. These distinct initialization and history conventions can yield different states;
gate diagnostics and recovery metrics both use the same evaluator replay. `physiology_config`
affects the `api.compute` circadian simulation and its phase track used by CPD and RT;
the slow-debt replay retains the locked MODE_BPRIME constants. Flexible Commitment overlap
is the duration of planned sleep intersecting flexible Commitments. For the calibrated
canonical fixture at its first 23:00 onset, the Layer 1 trace predicts 7.988533872 h
and the evaluator replay predicts 7.988533892 h of spontaneous sleep; differences can
be larger when the available history or initialization differs.
