# ADR-0006: Scheduling agent and continuous Waking Landscape

Status: Accepted (Step B stage 3A). Supersedes the 4D-projection default of
ADR-0005 while retaining ADR-0005's deterministic solver core, one-way
Layer 1/2 dependency boundary and independent positive evaluation.

## Context

The early Layer 3 planner optimizes four coupled proxy dimensions (`W_eff`,
`ReserveScore`, `-CPD` and habit/flexible overlap) with a deterministic beam
search. It cannot express a crew member's natural-language intent ("keep my
evenings free", "I want more daytime", "protect my reserve") without either
turning vague intent into hidden hard constraints or freezing a brittle
binary set of boolean preferences. Step B separates three concerns that were
previously mixed:

1. objective physical feasibility and outcome judgment stay independent;
2. user/agent intent becomes a continuous, smooth terrain over waking value;
3. the solver exposes bounded, auditable actions on top of the same physics.

## Decision

### 1. Objective 3D physical frontier, isolated from the intent view

The authoritative physical frontier remains purely objective and reported by
the independent Layer 2 judge. It has three dimensions:

| Dimension | Direction | Authoritative Layer 2 field |
|---|---|---|
| Effective waking time during non-duty periods | maximize | `waking_quality.w_eff` |
| Severe fatigue (`> 340 ms`) exceedance during non-duty periods | minimize | `waking_quality.supra_exceedance_hours` |
| End-of-horizon long-term sleep reserve | maximize | `recovery_curve.reserve_score[-1]` |

Every candidate must pass the single-track **Physical Feasibility** gate
(zero intrusion into Duty / Commute / fixed Commitments, SOL hard gate, Eq 17
and Eq 18 bounds; 0 min hard post-wake buffer; sleep inertia carried directly
in the alertness trajectory). The deterministic picks on this frontier are
`more_daytime` (白天多些时间: W_eff max, exceedance min, reserve max),
`less_fatigue` (少些疲惫: exceedance min, W_eff max, reserve max),
`reserve_first` (留足后劲: reserve max, exceedance min, W_eff max) and the
min-max normalized Utopia-knee `balanced` point.

The **intent view** is computed over the same evaluated candidate pool and
the same physical gate, but replaces only its first dimension with the
intent-weighted waking value integrated over retained awake samples. The raw
view never reads the landscape: changing any Waking Landscape input can
change candidates only in the intent view, never the physical gate, the raw
three-dimensional objective, severe-fatigue accounting, or the independent
judge. A zero-weight intent period still charges its raw severe-fatigue
exceedance.

### 2. Continuous Waking Landscape and SmoothPull

The Waking Landscape extends the frozen `SchedulingLandscape` contract
(version 1) with continuous `pulls` alongside the existing discrete `bands`,
attendance conditions, explicit stage-1 rejection of `phase` / `change`, and
a baseline selector `baseline_mode = 'local_daytime' | 'home_daytime'`
(default `local_daytime`). The baseline `base(t)` is the smooth circadian
daytime terrain: 0% outside the selected local or home daytime window and
100% inside it, overridden by any explicit band density.

Each `SmoothPull(start_us, end_us, tau_us, target_pct, evidence_id,
inferred=False)` is a width- and slope-decoupled smooth primitive. With
`sigma(x) = 1 / (1 + exp(-x))`, `mid = (start + end) / 2`, and
`tau_us > 0`, `start_us < end_us`, `0 <= target_pct <= 200`:

```
g_k(t) = sigma((t - start_k) / tau_k) * sigma((end_k - t) / tau_k) / g_k(mid_k)
```

so `g_k(mid_k) = 1`, `0 <= g_k(t) <= 1` and `g_k` is `C^infty`. Multiple
primitives compose by the smooth convex membership law

```
M(t) = 1 - product_k (1 - g_k(t))          in [0, 1]
w(t) = (1 - M(t)) * base(t)
       + M(t) * (sum_k g_k(t) * target_k) / (sum_k g_k(t))
```

The composition is commutative (the result is independent of primitive
order), infinitely differentiable, and strictly bounded to `[0%, 200%]`
because it is a convex combination of bounded targets and baseline values.
A night `base(t) = 0%` valley can be raised directly to a 200% peak, and a
daytime `base(t) = 100%` period can be dug to a 30% or 0% valley without
negative weight (a zero-weight sample still counts severe-fatigue
exceedance through the independent raw metric). One vocabulary expresses
raising a peak, digging a valley, night activity, a flexible-schedule gentle
peak, and a wide peak inferred from vague phrasing; width (`start`/`end`) and
slope (`tau`) stay independent parameters.

`evaluate_waking_weight(...)` evaluates `w(t)` in percent; the dual-view
reprojection integrates it deterministically over retained waking samples
and leaves the raw objective untouched.

### 3. Four-tool scheduling agent framework

The user-facing agent interacts with the deterministic Layer 3 core through
four explicit tools:

- `observe` — read the timeline, physical feasibility, raw objective
  frontier and current intent view;
- `modify_landscape` — add, update or remove continuous Waking Landscape
  primitives (`bands` / `attendance` remain discrete constraint-like intent
  controls; `pulls` carry continuous preferences);
- `modify_sleep` — edit sleep blocks or warm-start seeds within explicit
  edit authority and pinned-block guards;
- `search` — run the deterministic solver, defaulting to **Warm Start**
  when an accepted/draft plan exists (`Cold Start` otherwise, `Bounded
  Repair` and `Continuous Polish` for authorized fixes).

The agent may propose a wide peak from vague language, but must mark it as an
explicit inference hypothesis (`inferred=True`) and attach its `evidence_id`;
it must never fabricate hard constraints, duties, commitments or physical
limits. Only the timeline and explicit authority grant hard boundaries.
The protocol is stateless and incremental: each turn returns the changed
landscape/sleep view plus the new deterministic search result, and reserves
explicit `context` / `memory` injection slots for the future production
deployment rather than hiding conversation state inside the solver.

The independent judge (Layer 2 `evaluate_sleep_plan`) is strictly isolated
from agent state, landscape intent and prompt text: it sees only the
candidate sleep blocks and the factual timeline snapshot, so an agent's
phrasing can never inflate the official objective or bypass the physical
gate. Slice 3B will empirically compare this fixed bounded pipeline against
a ReAct-style tool loop on the same tool contracts and judge.

### 4. Archived legacy comparison

The archived ADR-0005 `beam` search and legacy 4D policy are isolated in
`app/planner/legacy/` and selected only through an explicit legacy
experiment (`PlannerExperimentConfig(search_backend='beam',
policy_version='old_4d')` / `plan_sleep_schedules_legacy`). The production
`plan_sleep_schedules()` default is the enhanced deterministic
`event_search` (all four PR #78 gap-closure switches plus
`max_evaluations=240`) followed by authoritative Layer 2 verification and
the 3D frontier above.

## Consequences

- Intent is negotiable on a continuous terrain without contaminating
  physical feasibility or the objective judge.
- Every candidate and pick remains auditable through the same Layer 2
  `SleepPlanReport`; the raw 3D frontier is invariant to every landscape.
- Vague intent is represented honestly as inferred hypotheses rather than
  disguised hard constraints.
- The legacy beam + 4D comparison remains reproducible but cannot be reached
  accidentally by new production code.
