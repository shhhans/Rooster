# rooster-panel-v1: read-only View-Model contract for the Physiology & Schedule Visualization Panel

Rooster needs a standalone visualization surface for its coupled outputs: real
multi-day transmeridian **Roster**s, the locked Layer 1 **UMP Kernel**
trajectories, and the decoupled Layer 2 evaluation facade (**Validity**,
**Slow-Debt Recovery Curve**, **ReserveScore**, **Composite Phase Deviation**,
**Off-Duty Waking Quality**, **Instinctive Sleeper**, **Realized
Sensitivity**). Today those outputs live only in raw JSONL traces and Markdown
tables, so external readers cannot see what Rooster models and Layer 3
developers have no diagnostic microscope.

This ADR records the read-only JSON View-Model contract (`rooster-panel-v1`),
its offline Python exporter, and the visual/data separation boundary it
enforces. It is a presentation-layer contract only: it never mutates Layer 1
physics (ADR-0003), the Layer 2 gate rules (ADR-0002, #24), or any evaluation
semantics.

## Decision

### 1. One read-only JSON View-Model, exported offline, consumed statically

`rooster-panel-v1` is a sanitized, self-contained JSON snapshot produced by
the read-only exporter
(`python -m rooster_eval.ablation export-panel-data`, public API
`rooster_eval.ablation.panel_export.export_panel_data`). The static React +
TypeScript panel (`web/physiology-panel/`) loads the snapshot over plain
static file serving (`public/data/panel-data.json`) with zero backend. The
same contract is deliberately reusable by a future official Rooster app
against a live backend: the app would serve the same document per user, and
the view layer stays unchanged.

Decoupling rules:

- The exporter consumes only frozen scenario fixtures and ablation
  `traces.jsonl` records (any arm names found in the traces, registry
  agnostic -- `rooster_full` plugs in with zero exporter changes).
- The exporter re-derives continuous Layer 1 curves through the exact public
  APIs the Layer 2 evaluator uses (`api.compute` + `ReplayContext` +
  `PhaseTrack`), and takes every Layer 2 output from the evaluator's own
  reports, so panel numbers agree with `evaluate_sleep_plan` /
  `compare_sleep_plans` by construction and are re-verified by seam tests.
- The panel computes no physiology. It renders, slices, and formats; all
  numbers come from the snapshot.
- `schema_version: "rooster-panel-v1"` is additive-only: later slices extend
  the document with new optional fields and never reshape existing ones
  (same convention as the Layer 2 report structures).

### 2. Unified 15-minute grid

All trajectories live on one shared lattice anchored at the **Reference
Time** `t0`: `offset_hours` runs from `-48.0` to `+120.0` plus the optional
`[+120 h, +144 h]` Recovery Tail, i.e. 769 points at exactly 15-minute steps
(673 without the tail). The document pins `reference_index` (192),
`horizon_end_index` (672), `point_count_core` / `point_count_full`, and an
explicit `grid.offset_hours` array, so consumers never re-derive alignment.

- Every per-point array (`state`, `p_ms`, `s_ms`, `t_ms`, `d`,
  `delta_phi_h`, `sol_min`, `spontaneous_duration_h`, `d_bar`,
  `reserve_score`, `local_offset_minutes`) is exactly as long as its grid's
  `point_count` -- strict 1:1 alignment, no interpolation, no drift.
- Zero-jump continuity: the history segment `[t0 - 48 h, t0]` and the plan
  segment `[t0, t0 + 120 h]` come from one continuous causal replay (the
  evaluator's own `ReplayContext`), so the junction at `t0` has zero jump by
  construction; the tail segment `[+120 h, +144 h]` comes from the 144 h
  combined replay, whose causal mask up to `t0 + 120 h` is identical to the
  120 h replay, so the junction at `+120 h` is also zero-jump (the exporter
  cross-checks the two recovery curves at the junction and refuses to emit a
  discontinuous document).
- `state` per grid point is exactly one of `awake_off_duty | duty | sleep`
  (ADR-0001 vocabulary: **Duty** spans from the fixture roster, sleep from
  the causal replay mask, everything else awake off duty). Label precedence
  is `duty > sleep > awake_off_duty`: **Duty** is an immovable
  hard-constraint reality, so a violating Raw plan overlapping a flight can
  never relabel a duty span as `sleep` (compliant plans never overlap Duty,
  so their labels are unchanged).
- `local_offset_minutes` and the scenario-level timezone metadata
  (`home_timezone`, per-duty `origin_timezone` / `destination_timezone`) let
  the axis switch between Home / Local / UTC without recomputation.

### 3. Full Layer 1 + Layer 2 fields, per arm and sample

Per `(scenario, arm, sample_index)` the snapshot carries:

- **Raw view** -- the arm's native plan with its violations preserved:
  native **Sleep Block**s, the strict **Validity** gate verdict with
  structured failure codes, per-block diagnostics (SOL, planned vs
  spontaneous duration, sleep efficiency, **Cliff Margin**, inertia buffer,
  `PASS/FAIL`), KPIs, and the Layer 1 grid over the native plan. When a
  failed native plan is structurally unevaluable (overlapping or
  out-of-horizon blocks) the raw evaluation is honestly `null`.
- **Effective view** -- what the full-suite comparison actually scores: the
  native plan when it passes the gate, otherwise the scenario's **Instinctive
  Sleeper** fallback. `effective_source: "raw" | "baseline_fallback"` states
  which. KPIs, `cpd_daily` (per internal day `x`, `y`, `cpd`), the
  `compare_sleep_plans` deltas against the Instinctive Sleeper baseline
  (`delta_w_eff`, `delta_d_bar_end`, `delta_reserve_score_end`,
  `delta_exceedance_340ms_h`, `delta_pvt_p95_ms`, `delta_cpd_mean_h`, ...),
  and the 144 h tail KPIs (`kpi_144h`) ride on this view.
- **Realized view** (effective plans only) -- the **Realized Sensitivity**
  estimate: truncation-adjusted realized blocks, its KPIs, and its own
  15-minute grid over `[t0 - 48 h, t0 + 120 h]`.
- Scenario context: duties (with airport-pair labels like `HKG → LHR` and
  `window: planning | tail`), fixed/flexible **Commitment**s, **Actual
  Sleep** history clipped to `[t0 - 48 h, t0]`, pre-fixed local daytime
  windows, and bilingual (`en` / `zh`) scenario insight strings.
- Grid-level `dual_gate_windows`: contiguous lattice runs where the two
  admission gates hold simultaneously (`SOL <= 30 min` and Eq 3
  `spontaneous duration > 6.0 h`) -- the Track 1 feasibility shading, read
  straight off the grid arrays.

### 4. Volume control: grid deduplication + declared rounding

- Heavy per-point arrays are stored once in a top-level `grids` array;
  views reference them by `grid_id`. Content-identical trajectories (the
  replicated deterministic baseline, a fallback reused across samples, a
  passing plan whose Raw view equals its Effective view) share one entry.
- Floats are rounded by declared families: milliseconds 2 decimals, hours 3,
  dimensionless / slow-debt quantities 4, scores 2. The committed Eva
  baseline snapshot (6 scenarios x 2 arms x 3 samples, full grids) lands at
  roughly 2-3 MB.

### 5. ADR-0001 visual/data boundary (hard red line)

The panel shows Layer 1 `P(t)` for diagnosis, never as an optimization
target:

- `P(t)` during `state == "duty"` is reference-only. The panel renders it
  muted/dashed inside Duty spans, and the exported `state` array plus the
  duty spans give the renderer everything it needs to do so.
- `Off-Duty Waking Quality` (`W_eff`, `>340 ms` exceedance hours, PVT
  statistics) is computed by Layer 2 over the non-duty awake set only and is
  exported only as precomputed KPIs. Nothing in the document blends in-duty
  `P(t)` into off-duty scoring, and no consumer may recompute `W_eff` from
  the grid arrays (the grid's `p_ms` is a diagnostic curve, not the
  waking-quality sampler).
- **Duty** blocks are presented as immovable hard constraints (coral rose in
  the visual language), visually distinct from fixed **Commitment**s
  (indigo) and from sleep blocks (green = baseline arm, cobalt blue =
  comparison arm).

### 6. Sanitization red lines (fail-closed)

The snapshot never contains raw LLM prompts, raw model outputs / reasoning
traces, tool-call transcripts, token usage or latency counters, API keys,
tokens, or local filesystem / `.db` paths (no Windows drive-letter paths
such as `C:/` or `E:\`, no POSIX home prefixes such as `/Users/` or
`/home/`, no `.db` strings).
The exporter drops denylisted keys wherever they appear, redacts matching
string values, and finally scans the serialized document: any surviving leak
pattern aborts the export instead of writing the file. Provenance is limited
to non-sensitive metadata (mode, provider/model names, harness version,
snapshot time, unit counts). Committed snapshots must pass the seam-test
leak scan; `traces.jsonl`, `.db` files and secrets stay out of git.

## Consequences

- Layer 3 developers and external readers get one deterministic document
  that renders the full physiology + evaluation story with zero backend and
  zero re-computation; the panel and any future official app consume the
  identical contract.
- The exporter is read-only and additive: Layer 1 equations, Layer 2 gate
  rules, the runner, and existing traces stay untouched; a new arm appears
  in the panel by running the harness, not by changing the exporter.
- The contract freezes a presentation vocabulary (`state` labels, gate
  failure codes, KPI names) that downstream slices (#32: five synchronized
  tracks, crosshair, diagnostic card grid) and the README showcase build on;
  breaking changes require a new `schema_version`.
- The snapshot is a point-in-time diagnostic view, not a data source for
  re-deriving evaluations: consumers must not recompute gate verdicts or
  `W_eff` from the grid arrays.
