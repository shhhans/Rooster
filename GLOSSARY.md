# Rooster

Rooster is a user-centric reactive sleep and recovery scheduling system for aviation crew and shift workers. Rather than optimizing flight-duty alertness for an airline, it acknowledges immovable work duties, personal commitments, and human habits so users can rest well and live well during their off-duty time.

## Language

### Timeline & Constraints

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
A user's non-**Duty** life arrangement (such as commuting or personal plans), classified as either fixed (immovable) or flexible (negotiable), representing part of living well off-duty.
_Avoid_: Hard event, soft event, generic event

**Habit**:
A user's recurring sleep-wake routine and behavioral inertia (such as typical bedtime and wake window) that a **Sleep Plan** should respect unless recovery needs justify deviating.
_Avoid_: Preference, soft event

### Sleep & Planning

**Actual Sleep**:
Recorded past sleep that has already occurred; read-only historical fact that scheduling cannot alter.
_Avoid_: Historical sleep, occurred sleep

**Baseline**:
The default sleep pattern representing what a user would naturally follow without Rooster's intervention, inferred from **Actual Sleep** or seeded from user-provided defaults when history is sparse.
_Avoid_: Default plan, routine schedule

**Sleep Plan**:
A user's active, forward-looking set of **Sleep Block**s maintained within the feasible space left by **Duty** and fixed **Commitment**s.
_Avoid_: Sleep event, suggested sleep

**Sleep Block**:
A single planned sleep interval within a **Sleep Plan** that a user can follow (becoming **Actual Sleep**), defer, or skip as **Reference Time** approaches.
_Avoid_: Sleep slot, sleep item

**Proposal**:
A candidate batch of changes to a **Sleep Plan** submitted by Rooster for user review; it does not take effect until accepted.
_Avoid_: Suggestion, plan diff

**Issue**:
A detected conflict or physiological risk on the active **Sleep Plan** or **Baseline** (such as an overlap, low sleep pressure, or sleep deficit) that may trigger a **Proposal**.
_Avoid_: Bug, warning, alert

**UMP Kernel**:
The Route 1 default Layer 1 physiology kernel (Ramakrishnan 2016b Unified Model of Performance with the Vital-Lopez 2021 sleep-latency and sleep-duration equations and the plan-B' anti-drift asymptote), exposed through `app/sleep_model/literature.py` and wired as the pipeline's default `physiology_kernel = 'ump_vl2021'` (per-row `ump_*` fields; `dbb84`/`ba99`/`pr07` remain selectable research comparisons). Produces continuous alertness (PVT mean RT), sleep-onset latency, and spontaneous sleep duration.
_Avoid_: New model, replacement model

**Sleep Debt**:
The UMP kernel's slow dimensionless state `d` (lower asymptote `L = U*d`); it rises toward +1 in wakefulness and recovers during sleep toward the plan-B' asymptote `3*d0 - 2`, with a protective floor for extreme over-sleep. The 8 h/night steady state centers exactly on the well-rested level `d0 = L0/U`.
_Avoid_: Sleep pressure, fatigue score

**Entrained Baseline**:
The CBTmin local hour and limit cycle that the same Forger99 oscillator used by the habit initialization settles on under a profile's habitual sleep hours and home light prior (`app/sleep_model/entrainment.py`). It anchors the kernel's `delta_phi`: zero on the baseline orbit for any habitual schedule without travel or phase shift, classic jet-lag lead/lag (eastward negative, westward positive) after a real relocation or light shift.
_Avoid_: Hard-coded 03:30 anchor, measured CBTmin

**Circadian Intervention**:
A deliberate, user-initiated input intended to shift the circadian system rather than mask sleepiness, such as timed bright or dim light or exogenous melatonin taken ahead of the target bedtime. Rooster models such interventions only through their chronobiotic phase-shifting effect on the internal clock, with fixed population pharmacokinetics; it never models acute sedation, never recommends or optimizes doses, and treats any dose record as user-provided fact on the **Timeline**.
_Avoid_: Sleeping pill, sedative, acute hypnotic, sleep aid

**Phase Shift**:
The displacement of an internal circadian event (such as the core-body-temperature minimum or the evening melatonin rise) earlier or later in clock time relative to its unperturbed timing. A shift earlier is an advance (the internal clock runs ahead of local time); a shift later is a delay (the internal clock lags). Cross-timezone travel, light exposure, and **Circadian Intervention**s all express themselves through these same two directions, read against the **Entrained Baseline**.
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

**Validity**:
Whether a **Sleep Plan** meets baseline feasibility—no intrusion into **Duty** or fixed **Commitment**s, and passing **Sleep Feasibility**.
_Avoid_: Correctness, legality

**Efficacy**:
The demonstrable improvement of a **Sleep Plan** over the user's **Baseline** across off-duty recovery quality (awake energy/duration, sleep integrity, circadian recovery speed) and life compatibility (**Habit** and **Commitment**s).
_Avoid_: Optimality, duty alertness score, single utility score
