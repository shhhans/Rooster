# Layer 3 deterministic physiological Pareto planner (`app/planner/`)

> **Evolution status (ADR-0006):** this ADR records the original ADR-0005
> 3-stage beam + 4D policy baseline and remains the frozen historical
> comparison. The production default is now the enhanced deterministic
> `event_search` (all four PR #78 gap-closure switches + `max_evaluations=240`)
> with authoritative Layer 2 verification and the explicit 3D physical frontier
> (`W_eff` ↑, severe-fatigue exceedance hours ↓, endpoint `ReserveScore` ↑)
> plus the `more_daytime` / `less_fatigue` / `reserve_first` lifestyle picks.
> The archived beam + legacy 4D policy is reachable only through the explicit
> legacy comparison entry. Continuous intent support lives in the Waking
> Landscape and agent architecture of
> [ADR-0006](0006-scheduling-agent-and-landscape.md).

Rooster's Layer 3 policy searches for a user's forward **Sleep Plan** inside
the free space left by immovable **Duty** and fixed **Commitment**s, then hands
each surviving candidate to the authoritative Layer 2 evaluator. It follows
ADR-0001 (optimize off-duty wellbeing, not duty alertness) and ADR-0002
(decouple physiology, outcome metrics, and policy): physiology equations stay
in Layer 1, transparent per-dimension metrics and the strict **Validity** gate
stay in Layer 2, and Layer 3 only searches and explains trade-offs.

## Decision

### 1. Hybrid split: deterministic physiological solver core + future semantic shell

The scheduling core is a deterministic physiological solver. It owns the
physical feasible-region search, Layer 2 **Validity** verification, and the
multi-dimensional Pareto trade-off surface. A future LLM shell may sit on top
of this core for natural-language intent parsing, plan explanation, and
preference negotiation, but it must never guess sleep timings directly: every
planning claim must come from this solver and its Layer 2 reports.

### 2. Strict one-way dependency boundary and independent positive evaluation

`app/planner/` imports only the public Layer 1 interface (`app.sleep_model.api` plus the registered public model-constant subentry `app.sleep_model.literature` for published bounds such as `BIFURCATION_LONG_HOURS`) and the public Layer 2 facade (`app.evaluation`). It has zero imports or references to the retired legacy `app.planning/` package. The package exposes one top-level facade:

```python
plan_sleep_schedules(
    timeline_snapshot,
    *,
    reference_time_utc,
    horizon_hours=120.0,
    physiology_config=None,
    beam_width=6,
    scan_step_minutes=30.0,
    refine_top_k=3,
    refine_rounds=2,
    max_evaluated_candidates=8,
    action_expanders=(),
) -> PlannerResult
```

By default Stage 1 mounts both `MainSleepActionExpander` and the joint
causal `StrategicNapActionExpander` (`<= 40 min`); `action_expanders` remains
the extension point for additional action families.

The solver never imports or calls `simulate_instinctive_schedule` and never
seeds the **Instinctive Sleeper** into its candidate pool. Passive physiology
is a separate offline **Baseline**, not a hidden solver fallback: future
`rooster_eval` ablations must be able to measure honestly whether active
physiological search beats passive scheduling on the same scenario.

### 3. Three deterministic stages

**Stage 1 — physics-pruned progressive beam search.** From
`[reference_time_utc, reference_time_utc + horizon_hours]` subtract
work-adjacent non-sleepable **Duty** (`duty`, `flight` and `commute` events)
and fixed **Commitment**s (locked commitments, locked by default) to obtain
chronological free windows. Inside each free window, scan onsets on a 15–30 min
grid using Layer 1 `advance_ump` along the waking branch, predict SOL with the
Eq 2 latency equation, and admit only onsets with `SOL <= 30 min` that sit on
the Eq 3 long-sleep side (`spontaneous duration > 6 h`, or open-ended when Eq 3
finds no termination within its 18 h search window). Every onset's `delta_phi`
(and therefore SOL and Eq 3 duration) is read from the real Layer 1 trajectory
of the candidate prefix's already-placed sleep blocks via the public
`api.compute` facade, never from an all-awake reference trace; prefix phase
tracks are cached and addressed by real row timestamps so multi-day
sleep-gated darkness is reflected before each later onset. Feasible planned
durations respect the single-track Layer 2 physical rules (Eq 17 cap, Eq 18
minimum; no 40 min hard track split, no 85% SE admission, 0 min post-wake
sleep hard buffer) and the containing free window. Each window
expands deterministic place/skip branches; prefixes are deduplicated and
pruned with Pareto fronts over a three-dimensional local physiological proxy
(recovery, alertness, **Habit** alignment), retaining dimension extremes and
a normalized knee within the beam width. The action space is decoupled from
the beam skeleton: a `WindowActionExpander` receives the physiological state
at the window start and the candidate prefix blocks, and returns actions whose
`blocks` tuple carries the ordered placed sleeps (empty skip, one main sleep,
or a composite) together with the real post-sleep physiological state at the
window end. `MainSleepActionExpander` and `StrategicNapActionExpander` run
side by side in every free window, so the **Strategic Nap** branch is never
inserted post hoc: the nap advances the real `(S(t), d(t))` state and
subsequent chronological windows plan main sleep from that true post-nap
state. Controlled high-value nap triggers are (a) a pre-**Duty** prophylactic
nap when continuous wakefulness is elevated (`>= 6 h`, measured from the
latest observed sleep end / wake start at or before the reference time,
falling back to the reference time only when no such history exists) and the
window leads into an early/overnight **Duty** (home-local start in
21:00–09:00), and (b) tight inter-**Duty** gaps with no feasible main-sleep
placement that are long enough to hold a 30–40 min nap (this gap trigger
carries no wakefulness precondition). Every candidate nap satisfies the
single-track Layer 2 Sleep Block rules (`<= 40 min` action role, SOL hard
gate, Eq 18 — so its operative SOL bound is `< 15 min` for a sub-hour nap —
Eq 17, and 0 min post-wake sleep hard buffer before **Duty** / flight /
commute / fixed **Commitment**s). The former planner-only 85% SE admission is
removed to keep Stage 1/2 feasibility aligned with the authoritative gate.
The anti-fragmentation rule allows at most one **Strategic Nap** between
consecutive main-sleep blocks (and before the first / after the last main
sleep).

**Stage 2 — deterministic local boundary refinement.** For the top K Stage 1
terminal candidates, try one- and two-round coordinate shifts of block start
and end boundaries by `±15 min` and `±30 min`. **Strategic Nap** blocks use
the same `±15`/`±30 min` shifts as whole-block translations within the
30–40 min controlled-rest band, with the role-aware single-track Layer 1
validity screen (SOL, Eq 18, Eq 17, zero buffer). A move is retained only if the
block stays inside its own free window, blocks remain non-overlapping, the
plan stays inside the horizon, the cheap Layer 1 validity screen still holds
using the moved block's phase-correct prior-prefix trajectory, and the plan
strictly Pareto-improves (or equivalently improves without regressing any
proxy dimension) its three-dimensional local proxy. Cumulative boundary
displacement stays within `±30 min` of the Stage 1 terminal. All
deduplicated Stage 1 terminals remain in the Stage 3 candidate pool even when
`refine_top_k` selects only a subset (including `refine_top_k=0`, which simply
skips refinement).

**Stage 3 — authoritative Layer 2 verification and 4D Pareto frontier.** Every
deduplicated terminal candidate (capped deterministically by proxy Pareto
diversity) is evaluated with the full Layer 2 `evaluate_sleep_plan`. Any
candidate whose **Validity** gate does not report `passed == True` is
discarded. From the valid reports extract four objective dimensions:

| Dimension | Layer 2 field | Direction |
|---|---|---|
| **Off-Duty Waking Quality** | `report.waking_quality.w_eff` | maximize |
| **Slow-Debt** recovery | endpoint **ReserveScore** `report.recovery_curve.reserve_score[-1]` | maximize |
| internal-phase **CPD** | `report.circadian_alignment.mean_cpd_hours` | minimize |
| **Habit** / flexible **Commitment** fit | `-(report.waking_quality.habit_deviation_hours + report.waking_quality.flexible_commitment_overlap_hours)` | maximize |

The oriented 4D vectors (`W_eff`, `ReserveScore`, `-CPD`, `Habit/flexible fit`)
form a strict Pareto non-dominated frontier: no returned candidate dominates
another.

### 4. Min-max normalized Utopia Knee Point, named policy points, and tie-breaking

Zero black-box scalar weights are used. On the strict frontier each dimension
is min-max normalized into `[0, 1]`; a zero-span (degenerate) dimension maps
every frontier point to `1.0` rather than dividing by zero. The `balanced`
policy point is the candidate with minimum exact Euclidean distance to the
Utopia ideal point `(1, 1, 1, 1)` in that normalized space. Three named
single-dimension extremes are also exposed: `waking_first`, `recovery_first`,
and `habit_aligned`. Deterministic tie-breaking is explicit:

- single-dimension extremes break ties by the remaining oriented dimensions in
  the fixed order `(W_eff, ReserveScore, -CPD, Habit/flexible fit)`, then by
  the lexicographically smaller canonical block signature
  `((start_utc, end_utc), ...)`;
- `balanced` breaks distance ties by the lexicographically larger oriented raw
  4D vector, then by the lexicographically smaller canonical block signature.

If no candidate passes the **Validity** gate (an extremely infeasible input),
the result is a well-defined empty frontier with `None` policy points and
solve statistics, never a crash. The Instinctive Sleeper is never injected to
guarantee a non-empty result.

### 5. Cliff robustness evolution: no magic margin constant in v1

Version 1 does not hard-code any arbitrary **Cliff Margin** safety buffer.
Stage 1 filters physically to the Eq 3 long-sleep side and Stage 2 verifies
strict validity; the exact bifurcation boundary remains Layer 1's published
physics. The principled future evolution is to replace the hard placeholder
with an onset-time uncertainty treatment: integrate the probability
distribution of actual sleep onset versus planned onset across the Eq 3
termination boundary, so the expected hour of realized sleep varies smoothly
across the cliff instead of imposing an arbitrary deterministic buffer. That
roadmap belongs to a later slice; it is not silently approximated here.

### 6. Determinism and performance boundary

The solver is 100% deterministic: identical inputs produce bit-identical
plans, metrics, frontier ordering, and named policy picks (no randomness, no
set-order-dependent iteration, no wall-clock branches). Stage 1/2 use only
cheap analytic Layer 1 advances; exhaustive Layer 2 evaluation is capped by
`max_evaluated_candidates`. A 120 h synthetic scenario runs within the
5–15 s local target.

## Consequences

- Every returned candidate carries its complete Layer 2 `SleepPlanReport`, so
  the frontier and policy points are auditable against the same **Validity**
  gate and outcome metrics used everywhere else.
- **Strategic Nap** support (#59) is wired through the existing window action
  expander contract alongside main sleep; independent offline benchmarking
  against the **Instinctive Sleeper** and ablation wiring remain in #60
  (`rooster_eval`), not here.
- This slice does not add production HTTP `/reactive/*` routes, an LLM shell,
  or light/melatonin interventions.
- Future scenario calibration, ablation, and preference negotiation can
  inspect the invariant 4D Pareto surface without hidden scalar weights or
  baseline seeding.
