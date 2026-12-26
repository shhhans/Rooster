# Rooster

Rooster is a user-centric reactive sleep and recovery scheduling system for aviation crew and shift workers. Rather than optimizing flight-duty alertness for an airline, it acknowledges immovable work duties, personal commitments, and human habits so users can rest well and live well during their off-duty time.

## Language

### Timeline & Constraints

**Session Draft**:
The in-memory shared working copy of a **Timeline** plus its **Commitment**s, **Waking Landscape** and **Sleep Plan** draft inside one deterministic tool session. Every `modify_commitment` mutation rebuilds the physiology kernel, horizon geometry and snapshot identity through one atomic transaction, increments the session draft revision, re-validates the landscape and warm-start seed, and invalidates stale search results; the caller's input snapshot is never mutated and no database write occurs before **Proposal** acceptance. `modify_sleep` edits the draft sleep seed and `modify_landscape` edits independent preferences in the same draft.
_Avoid_: Database, saved plan, mutable input snapshot

**Timeline**:
A user's unified, timezone-aware record spanning past facts and future plans.
_Avoid_: Calendar, global schedule

**Track**:
An opt-in domain lane on a **Timeline** that a user may choose to delegate to Rooster (such as sleep as the core lane, or optional lanes like melatonin or exercise).
_Avoid_: Channel, storage track

**Roster**:
An external work schedule issued by an airline or employer, containing flights as well as company-assigned activities such as training or assessments.
_Avoid_: Flight list, work calendar

**Duty**:
An individual work obligation parsed from a **Roster** (such as a flight, training session, or assessment) that acts as an immovable external boundary and may carry roster-specific context such as timezone transitions or layovers.
_Avoid_: Shift event, work block

**Commitment**:
A user's non-**Duty** personal-life arrangement (such as personal plans or family time), classified as either `fixed` (immovable **Physical Feasibility Gate** boundary) or `flexible` (negotiable), representing part of living well off-duty. `modify_commitment` creates, updates and deletes Commitments in the **Session Draft** with explicit `timing` and an optional absolute `target_pct` on the `0–200%` scale (default `150%`; no `alertness` enum). Every active Commitment maintains exactly one automatic commitment-linked **SmoothPull** peak keyed by stable logical activity identity with fixed `τ = 0.5h`; both `fixed` and `flexible` Commitments retain that linked peak, and toggling `flexible ↔ fixed` changes Gate authority only. Rejections are atomic with zero mutation and structured conflict intervals.
_Avoid_: Hard event, soft event, generic event, commute

**Commute**:
A work-adjacent travel interval to or from **Duty** that is an immovable, non-sleepable hard boundary like **Duty** itself, but is not counted as personal-life awake time or living-well time.
_Avoid_: Commitment, personal time, duty

**Habit**:
A user's recurring sleep-wake routine and behavioral inertia (such as typical bedtime and wake window) that a **Sleep Plan** should respect unless recovery needs justify deviating.
_Avoid_: Preference, soft event

### Sleep & Planning

**Actual Sleep**:
Recorded past sleep that has already occurred; read-only historical fact that scheduling cannot alter.
_Avoid_: Historical sleep, occurred sleep

**Habitual Schedule**:
The user's unadjusted default routine sleep pattern -- the recurring sleep-wake rhythm they would follow without Rooster's intervention -- inferred from **Actual Sleep** or seeded from user-provided defaults when history is sparse. It anchors Layer 1's entrained baseline (zero `delta_phi`) and Layer 2's well-rested reference state: a reference frame for physiology and evaluation, never an evaluation control group.
_Avoid_: Baseline, default plan, routine schedule

**Sleep Plan**:
A user's active, forward-looking set of **Sleep Block**s maintained within the feasible space left by **Duty**, **Commute**, and fixed **Commitment**s.
_Avoid_: Sleep event, suggested sleep

**Sleep Block**:
A single planned sleep interval within a **Sleep Plan** that a user can follow (becoming **Actual Sleep**), defer, or skip as **Reference Time** approaches. Concrete **Sleep Block** draft seeds and pinned blocks are edited only by `modify_sleep`, which never modifies the **Waking Landscape**; a flexible nap-window preference belongs to `modify_landscape`. Every draft Sleep Block carries a stable logical `block_id`, and pins are tracked by stable block identity (`pinned_block_ids`, verified by `(block_id, start, end, role)`) with backward-compatible `pinned` / `pinned_block_indices` inputs, so prepending a nap or reordering/cold-starting never mis-pins or drops locks.
_Avoid_: Sleep slot, sleep item

**Pinned Sleep Block**:
A **Sleep Block** explicitly locked by the user via `modify_sleep` (`pinned` / `pinned_block_ids`). A pinned block is immutable across warm-start repair, discrete search, continuous polish and cold-start; `search` must never silently move, shrink or drop it. A new `fixed` **Commitment** overlapping a pinned block is explicitly flagged as `pinned_sleep_conflict`, and `search` refuses to violate it instead of auto-repairing.
_Avoid_: Locked slot, hard sleep block

**Strategic Nap**:
A short planned sleep of at most 40 min -- the NASA controlled-rest bound (Rosekind et al. 1994/1995) -- admitted under the same single-track physical-feasibility rules as every **Sleep Block**: zero intrusion into **Duty**, **Commute**, or fixed **Commitment**s, a 0 min hard post-wake buffer, and post-wake sleep inertia carried directly in the continuous alertness trajectory. The legacy 15 min hard buffer, 40 min dual-track hard split, and 85% sleep-efficiency hard gate are retired; prophylactic naps are not rejected by obsolete track-split or efficiency cliffs.
_Avoid_: Power nap, long nap

**Proposal**:
A candidate cross-track batch of changes to the **Session Draft** (both **Commitment** / schedule edits and **Sleep Plan** edits) submitted by Rooster for user review; it does not take effect until accepted, and nothing is written to the database before acceptance. Acceptance defaults to preserving **Commitment** `timing` as `flexible` (default-Flexible acceptance), while explicit user locking/unlocking changes authority only.
_Avoid_: Suggestion, plan diff

**Issue**:
A detected conflict or physiological risk on the active **Sleep Plan** or **Habitual Schedule** (such as an overlap, low sleep pressure, or sleep deficit) that may trigger a **Proposal**.
_Avoid_: Bug, warning, alert

**UMP Kernel**:
The Route 1 default Layer 1 physiology kernel (Ramakrishnan 2016b Unified Model of Performance with the Vital-Lopez 2021 sleep-latency and sleep-duration equations and the plan-B' anti-drift asymptote), wired as the pipeline's default physiology kernel (with the older published feasibility models remaining selectable research comparisons). Produces continuous alertness (PVT mean RT), sleep-onset latency, and spontaneous sleep duration.
_Avoid_: New model, replacement model

**Sleep Debt**:
The UMP kernel's slow dimensionless state `d` (lower asymptote `L = U*d`); it rises toward +1 in wakefulness and recovers during sleep toward the plan-B' asymptote (the Issue #13 closed form that pins the 16w/8s fixed point's 07:00 wake state on the published well-rested level `d0 = L0/U`), with a protective floor for extreme over-sleep. Every 07:00 wake state of the 8 h/night steady state sits exactly on `d0`.
_Avoid_: Sleep pressure, fatigue score

**Entrained Baseline**:
The CBTmin local hour and limit cycle that the same Forger99 oscillator used by the habit initialization settles on under a profile's habitual sleep hours and home light prior. It anchors the kernel's delta_phi: zero on the baseline orbit for any habitual schedule without travel or phase shift, classic jet-lag lead/lag (eastward negative, westward positive) after a real relocation or light shift.
_Avoid_: Hard-coded alertness-peak anchor, measured CBTmin

**Circadian Intervention**:
A deliberate external stimulus applied to the circadian pacemaker to change its phase or amplitude rather than to acutely mask sleepiness; common forms include timed bright or dim light exposure and exogenous melatonin administration.
_Avoid_: Sleeping pill, sedative, acute hypnotic, sleep aid

**Phase Shift**:
The displacement of an internal circadian event (such as the core-body-temperature minimum or the evening melatonin rise) earlier or later in clock time relative to its unperturbed timing. A shift earlier is an advance (the internal clock runs ahead of local time); a shift later is a delay (the internal clock lags). Cross-timezone travel, light exposure, and **Circadian Intervention**s all express themselves through these same two directions.
_Avoid_: Jet lag (the travel condition itself), time-zone change, rescheduling

**Soft Feasibility**:
The continuous, published-equation view of **Sleep Feasibility**: predicted onset latency in minutes, spontaneous sleep duration, the unfilled-plan gap (`unfilled_plan_hours`: plan beyond natural sleep) versus the truncation deficit (`truncation_deficit_hours`: natural sleep lost to duty truncation), and the bifurcation (cliff) margin around each planned onset -- graded into structured soft advisories (`soft_issues`) with a composite status, reported alongside the legacy hard-threshold issues without replacing them.
_Avoid_: Binary feasibility, pass/fail check

### Time Boundaries & Evaluation

**Reference Time**:
The point in time anchoring an observation, planning run, or evaluation; records before it are immutable history, and intervals after it are open to scheduling.
_Avoid_: Now, wall clock, frozen now

**Planning Horizon**:
The forward time window starting at **Reference Time** within which Rooster actively evaluates risks and plans sleep.
_Avoid_: Lookahead, forecast window

**Sleep Feasibility**:
Whether a user can physiologically fall asleep and stay asleep during a **Sleep Block** under ideal sleep-environment conditions (quiet, dark, comfortable temperature), determined solely by history-driven sleep pressure, circadian phase, and relevant enabled-**Track** intake (such as melatonin).
_Avoid_: Sleepability, sleep pressure check

**Physical Feasibility**:
Whether a **Sleep Block** passes the strict single-track physical gate: zero intrusion into **Duty**, **Commute**, or fixed **Commitment**s, plus the literature-anchored physiological limits (the sleep-onset-latency hard gate and informational optimal band, the spontaneous-duration and minimum-plan bounds, and the **Sleep Block** role rules). The Layer 2 gate governs **Sleep Block** feasibility only: it never reads the Waking Landscape's `SmoothPull` terrain and never adjudicates conflicting awake activities; even with no pulls or with a 200% peak, a fixed **Commitment** remains non-sleepable. Post-wake sleep inertia is accounted for directly in the continuous alertness trajectory rather than as a hard post-wake buffer, and sleep efficiency is diagnostic rather than a hard gate. Replaces the older Validity vocabulary.
_Avoid_: Validity, correctness, legality

**Baseline**:
Reserved exclusively for offline evaluation control groups: a reference plan that a candidate **Sleep Plan** is compared against pairwise (such as a deterministic no-proactive-planning schedule or a deferred **Proposal**), never the user's routine pattern (the **Habitual Schedule**).
_Avoid_: Habitual Schedule, default plan, routine schedule

**Instinctive Sleeper**:
A threshold-driven offline **Baseline** and fallback that schedules physiologically sustainable sleep in time free of **Duty**, **Commute**, and fixed **Commitment**s, with an explicit failure result if it cannot produce a physically feasible plan.
_Avoid_: Habitual Schedule, observed sleep

**Slow-Debt Recovery Curve**:
The strictly causal 24 h moving average of the UMP **Sleep Debt** deviation from the calibrated 16w/8s habitual cycle mean, evaluated on a 15 min grid over [**Reference Time** - 48 h, **Reference Time** + **Planning Horizon**] with exact per-segment integration -- history and forked forward proposals meet at **Reference Time** with zero jump and zero future leakage.
_Avoid_: Sleep debt score, fatigue curve

**ReserveScore**:
The 0-100 display mapping of the **Slow-Debt Recovery Curve**, `100 * exp(-max(0, deviation) / D_4h)` with the analytic 4 h/night steady-state deviation `D_4h = (1 - d_sleep) / 6` (about 0.342712), where `d_sleep` (about -1.0563) is the calibrated MODE_BPRIME sleep-debt asymptote. It reaches 100 under a well-rested **Habitual Schedule** and is an explicit display engineering boundary, not a clinical measure.
_Avoid_: Fitness score, readiness score

**Cliff Margin**:
The signed physical-hour difference between a planned sleep onset and the critical onset of the UMP kernel's sleep-duration bifurcation (Vital-Lopez 2021b Eq 3 cliff), positive on the long-sleep side and negative on the short-nap side. Both onsets are projected into the planned onset's fixed UTC offset, so the margin is frame-invariant across DST and the planned-onset projection may legitimately exceed 24 clock hours; take the value `mod 24` for a wall-clock hour.
_Avoid_: Cliff distance in wall-clock hours, DST-shifted margin

**Realized Sensitivity**:
The optional offline view that advances wakefulness through predicted sleep-onset latency, then evaluates the spontaneous sleep duration from the actual onset state and clock and propagates only the resulting sleep intervals -- recomputing the phase track and waking mask -- to estimate how a plan would score if sleep occurred later or shorter than planned. It is a sensitivity estimate, never observed sleep, and never alters the planned report.
_Avoid_: Observed sleep, actual sleep, ground truth

**Composite Phase Deviation**:
The internal-phase circadian misalignment summary (Fischer et al. 2016, CPD) computed directly on Layer 1's circadian phase shift: each internal day contributes one vector length combining the displacement from the entrained reference and the day-to-day phase jump. Internal-phase anchoring eliminates wall-clock timezone-switch artifacts.
_Avoid_: Jet lag score, social jetlag

**Off-Duty Waking Quality**:
The objective measurement of waking life outside **Duty**, **Commute**, and planned sleep: primary-source metrics (non-duty awake hours; supra-340 ms 0.06% BAC exceedance hours and AUC; PVT mean/P95/peak RT with the Basner & Dinges 2011 response speed `1000/RT`; and flexible **Commitment** / **Habit** / local-daytime compatibility) plus the `W_eff` display integral anchored to the 340 ms threshold and a pre-fixed local daytime window, never body CBT.
_Avoid_: Alertness score, duty performance

**Waking Landscape**:
The continuous waking-value terrain over the planning horizon that rewrites only the first dimension of the intent view: a smooth circadian baseline that switches with rhythm intent, plus convexly composed smooth pull peaks and valleys whose width is explicit and whose slope is fixed at `τ = 0.5h` for commitment-linked peaks (independent `modify_landscape` pulls remain backward compatible with slope presets). Heights are absolute `target_pct` values on the `0–200%` scale (`150%` means a `150%` target, not `+150` points; overlapping peaks compose smoothly). `modify_landscape` adjusts waking-value density `w(t)` over the personal waking samples `M = Horizon \ (Duty ∪ Commute ∪ Candidate Sleep)`: a fixed **Commitment** stays inside `M`, so raising weight there prioritizes alertness during the appointment and lowering weight reduces waking-value priority without permitting sleep or waiving severe-fatigue exceedance. Commitment-linked peaks are owned by `modify_commitment` and preserved by `modify_landscape` `reset` / blocked from independent overwrite or deletion; deleting a Commitment removes only its linked peak and never touches an independent pull in the same window. Nominal `0%` / `100%` baseline day/night plateaus are smooth circadian baselines rather than hard boundaries, and interpreting user wall-clock time in the Home Port timezone does not implicitly mutate `baseline_mode` or raw local-daytime `W_eff`. Explicit **Sleep Block** draft seeds and pinned blocks belong to `modify_sleep`, which never modifies the Waking Landscape; a flexible nap-window preference is an independent Waking Landscape pull via `modify_landscape`, not a sleep block edit. One vocabulary expresses raising a peak, digging a valley, night activity, a flexible-schedule gentle peak, and a wide peak inferred from vague phrasing; inferred wide peaks carry explicit inference provenance. The terrain never changes physical feasibility, the raw objective dimensions, or the independent objective judgment.
_Avoid_: Objective function, utility score, hard constraint

**Cold Start**:
The planning action that searches forward from deterministic fresh seeds derived from the scenario's free windows and habits, evaluating candidates on the Layer 1 physics and Layer 2 gate without seeding the passive **Instinctive Sleeper** baseline into the candidate pool.
_Avoid_: Default plan, baseline seeding

**Warm Start**:
The planning action that starts from an explicitly supplied existing plan with recorded provenance (user-accepted or model-draft), replays it onto a fresh snapshot by absolute time, and keeps edits within the seed's explicitly granted authority and pinned blocks.
_Avoid_: Baseline, cached plan

**Bounded Repair**:
The finite deterministic planning action that diagnoses a **Warm Start** plan, proposes authority-respecting fixes in a bounded queue, re-evaluates every node on the full trajectory, and returns a distinct outcome such as accepted as-is, repaired within authority, requires confirmation, proven infeasible, budget exhausted, or stale snapshot.
_Avoid_: Auto-fix, unbounded retry

**Continuous Polish**:
The fixed-topology deterministic local refinement action that adjusts free block boundaries by finite-difference cooperative steps under physical/gate guardrails and cliff backtracking, leaving pinned blocks untouched.
_Avoid_: Local search, gradient descent

**More Daytime (白天多些时间)**:
The deterministic 3D lifestyle pick that first maximizes off-duty waking quality (effective daytime waking), then minimizes severe-fatigue exceedance, then maximizes **ReserveScore**.
_Avoid_: Waking-first, duty alertness pick

**Less Fatigue (少些疲惫)**:
The deterministic 3D lifestyle pick that first minimizes severe-fatigue exceedance duration, then maximizes off-duty waking quality, then maximizes **ReserveScore**.
_Avoid_: Recovery-first, safety score pick

**Reserve First (留足后劲)**:
The deterministic 3D lifestyle pick that first maximizes endpoint **ReserveScore**, then minimizes severe-fatigue exceedance, then maximizes off-duty waking quality.
_Avoid_: Sleep-bank pick, readiness max

**Efficacy**:
The demonstrable improvement of a **Sleep Plan** over a **Baseline** across the decoupled Layer 2 dimensions -- strict **Physical Feasibility** gate passage, the causal **Slow-Debt Recovery Curve** and **ReserveScore**, internal-phase **Composite Phase Deviation**, and **Off-Duty Waking Quality** -- reported as transparent per-dimension deltas rather than a single duty-coupled scalar utility.
_Avoid_: Optimality, duty alertness score, single utility score
