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
in the alertness trajectory). The Layer 2 gate governs **Sleep Block**
feasibility only: it never reads `SmoothPull` terrain and never adjudicates
conflicting awake activities, so a fixed Commitment stays non-sleepable even
when no pulls exist or a peak asks for 200% alertness. The deterministic picks
on this frontier are
`more_daytime` (白天多些时间: W_eff max, exceedance min, reserve max),
`less_fatigue` (少些疲惫: exceedance min, W_eff max, reserve max),
`reserve_first` (留足后劲: reserve max, exceedance min, W_eff max) and the
min-max normalized Utopia-knee `balanced` point.

The **intent view** is computed over the same evaluated candidate pool and
the same physical gate, but replaces only its first dimension with the
intent-weighted waking value integrated over retained awake samples, i.e.
`w(t)` over the personal waking sample set
`M = Horizon \ (Duty ∪ Commute ∪ Candidate Sleep)`. A fixed Commitment stays
inside `M`; raising weight over a fixed Commitment prioritizes alertness
there, while lowering weight there reduces waking-value priority without
permitting sleep or waiving severe-fatigue exceedance. The raw view never
reads the landscape: changing any Waking Landscape input can change candidates
only in the intent view, never the physical gate, the raw
three-dimensional objective, severe-fatigue accounting, or the independent
judge. A zero-weight intent period still charges its raw severe-fatigue
exceedance.

`modify_landscape` owns the Waking Landscape terrain over `M`: it adjusts
`w(t)` with smooth pulls, including peaks and valleys inside a fixed
Commitment, and rejects an `upsert_pull` only when its requested window is
100% covered by the union of non-personal Duty/Flight/Commute spans
(`outside_personal_waking_domain`). Partial overlap is written intact without
truncating the window and returns coverage diagnostics. `modify_sleep` is
strictly separate: it edits concrete Sleep Block draft seeds or pinned block
indices only and never modifies the Waking Landscape. A flexible nap-window
preference belongs to `modify_landscape`; an explicit Sleep Block draft or
pinning belongs to `modify_sleep`; only the Physical Feasibility Gate decides
whether a Sleep Block can execute.

### 2. Continuous Waking Landscape and SmoothPull

The Waking Landscape extends the frozen `SchedulingLandscape` contract
(version 1) with continuous `pulls` alongside the existing discrete `bands`,
attendance conditions, explicit stage-1 rejection of `phase` / `change`, and
a baseline selector `baseline_mode = 'local_daytime' | 'home_daytime'`
(default `local_daytime`). The baseline `base(t)` is the smooth circadian
daytime terrain: nominal 0% outside the selected local or home daytime window
and 100% inside it, overridden by any explicit band density. The nominal
0% / 100% plateaus are smooth circadian baselines, not hard feasibility
bounds; interpreting a user's wall-clock time in their Home Port timezone
does not implicitly mutate `baseline_mode` or raw local-daytime `W_eff` (an
explicit baseline edit switches the selector).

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

### 3. Six-tool scheduling agent framework (M1 MVP foundation)

The user-facing agent interacts with the deterministic Layer 3 core through
six explicit tools over one shared in-memory **Session Draft**:

- `observe` — read the timeline, Commitments, physical feasibility, raw
  objective frontier, active intent landscape and draft revision/sleep
  conflict status (`needs_repair` / `pinned_sleep_conflict`);
- `inspect_landscape` — sample the composed intent terrain over a local window;
- `modify_commitment` — create, update or delete user-visible Commitments
  (`timing = 'fixed' | 'flexible'`) with explicit absolute `target_pct` in
  `[0%, 200%]` (default `150%`, no `alertness` field and no slope parameter);
- `modify_landscape` — add, update or remove **independent** continuous Waking
  Landscape pulls (`bands` / `attendance` remain discrete constraint-like
  intent controls), including peak/valley pulls over fixed Commitments; only
  100%-covered non-personal Duty/Flight/Commute windows are rejected; partial
  overlap is written intact without truncating the window. Commitment-linked
  peaks are single-writer owned by `modify_commitment` and are rejected by
  independent `upsert_pull` / `remove_pull` and preserved by `reset`;
- `modify_sleep` — edit concrete Sleep Block draft seeds with stable logical
  `block_id`s and pins (`pinned_block_ids` or legacy `pinned` /
  `pinned_block_indices`) within explicit edit authority and pinned-block
  guards; never modifies the Waking Landscape, and flexibly preferred nap
  windows remain `modify_landscape` pulls;
- `search` — run the deterministic solver, defaulting to **Warm Start**
  when an accepted/draft plan exists (`Cold Start` otherwise, `Bounded
  Repair` and `Continuous Polish` for authorized fixes), preserving pinned
  blocks by stable identity across warm-start, discrete search, polish and
  cold-start.

#### Commitment-linked peaks and fixed `τ = 0.5h`

Every Commitment, whether `fixed` or `flexible`, automatically maintains one
linked `SmoothPull` keyed by stable logical activity identity (`pull_id =
commitment:<id>:peak`, `linked_commitment_id = <id>`) with fixed
`τ = 0.5h` (`DEFAULT_COMMITMENT_TAU_HOURS = 0.5`) and absolute `target_pct`
on the `0–200%` scale. Toggling `flexible ↔ fixed` changes only Physical
Feasibility Gate authority and retains the same linked peak. Moving or
changing height replaces the linked peak in place with zero old-peak residue;
deleting a Commitment removes only its linked peak and never touches an
independent `modify_landscape` pull in the same window. Acceptance of a
Proposal defaults to keeping Commitment timing `flexible` (default-Flexible
acceptance); explicit user locking/unlocking changes authority only.

#### Deterministic conflict matrix and atomic session refresh

All conflict intervals use UTC half-open `[start, end)` (touching endpoints
are legal):

- a `fixed` Commitment overlapping Duty/Flight/Commute or an existing `fixed`
  Commitment is rejected with `code = 'schedule_overlap'`, structured
  conflict IDs/kinds/overlap intervals and zero mutation (including a failed
  `update` preserving the original state);
- a `flexible` Commitment 100% covered by the union `Duty ∪ Commute ∪ fixed
  Commitment` is rejected with `code = 'fully_covered_by_hard_spans'`; partial
  overlap is accepted with a remaining-open diagnostic; `flexible` +
  `flexible` overlap is allowed;
- a new `fixed` Commitment overlapping an existing `flexible` Commitment is
  accepted and reports the affected `flexible` window without moving or
  deleting it;
- a new/updated `fixed` Commitment overlapping an unpinned sleep draft stages
  the Commitment, flags `sleep_status = 'needs_repair'`, and a subsequent
  `search` repairs authorized sleep blocks to 0 conflicts; overlap with a
  **Pinned Sleep Block** is explicitly flagged as `pinned_sleep_conflict` and
  `search` refuses to silently move, shrink or drop the pinned block.

Every successful `modify_commitment` mutation runs through one centralized
atomic session-draft transaction: it synthesizes the updated snapshot from the
immutable input snapshot plus current draft Commitments, rebuilds `FastKernel`,
geometry and a fresh `snapshot_id`, increments the draft revision, re-validates
the Waking Landscape and WarmStartSeed (including pinned block identity), and
invalidates stale `last_search_result`. The caller's input `timeline_snapshot`
and `.db` files are never mutated; all changes stay in memory until a future
Proposal is accepted.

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
- Fixed Commitments remain non-sleepable in the Physical Feasibility Gate
  while accepting Waking Landscape peaks and valleys; a valley only lowers
  waking-value priority and never permits sleep or waives severe-fatigue
  exceedance.
- Every Commitment owns exactly one stable linked peak (`τ = 0.5h`) with
  single-writer ownership, so rescheduling leaves no residue and independent
  `modify_landscape` preferences are never destroyed by overlapping edits.
- Session tools operate on an atomic in-memory Session Draft with a fresh
  kernel/snapshot identity and stable pinned Sleep Block identity; no DB write
  happens before Proposal acceptance.
- Pinned Sleep Block conflicts are surfaced explicitly rather than silently
  repaired, while unpinned sleep conflicts are flagged `needs_repair` and
  repaired by the next authorized `search`.
- The repository-root `EVAL.md` audit gate records the required blind first
  pass, provider-boundary leak interception, deterministic mock acceptance,
  and PR sign-off table for future evaluation slices.
- Every candidate and pick remains auditable through the same Layer 2
  `SleepPlanReport`; the raw 3D frontier is invariant to every landscape.
- Vague intent is represented honestly as inferred hypotheses rather than
  disguised hard constraints.
- The legacy beam + 4D comparison remains reproducible but cannot be reached
  accidentally by new production code.
