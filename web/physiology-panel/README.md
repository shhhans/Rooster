# Rooster Physiology & Schedule Visualization Panel (Slice 2)

Standalone static React + TypeScript + Vite panel consuming the read-only
`rooster-panel-v1` JSON View-Model (ADR-0004) exported by
`python -m rooster_eval.ablation export-panel-data`. Pure static — zero
backend service.

## Run

```bash
pnpm install
pnpm dev        # dev server, loads /data/panel-data.json
pnpm test       # Vitest + React Testing Library
pnpm build      # production static build into dist/
pnpm capture:screenshots   # high-DPI README screenshots into docs/assets/
```

## Data

`public/data/panel-data.json` is the sanitized Eva baseline snapshot
(6 scenarios × `instinctive` + `vanilla_llm` × 3 samples) exported from the
verified Round 2 live ablation traces. Regenerate with (from the repo root,
`205agent` environment):

```bash
python -m rooster_eval.ablation export-panel-data \
  --traces <traces.jsonl> \
  --fixture-dir rooster_eval/scenarios \
  --output web/physiology-panel/public/data/panel-data.json
```

The snapshot contains no prompts, raw model outputs, API keys, or local
paths (fail-closed scan in the exporter; see `docs/adr/0004-physiology-panel-view-model.md`).

## Slice 1 + 2 scope

- Top bar with read-only snapshot meta and `EN / 中文` toggle (default English,
  aligned with `GLOSSARY.md`).
- Top Eva A–F scenario pill switcher.
- View controls: comparison-arm select (multi-arm compatible), `Raw` vs
  `Effective (Fallback)`, `Home / Local / UTC` timezone frames, `144 h Tail`
  toggle, dual-arm overlay vs single-arm focus, Realized Sensitivity overlay
  toggle, and five per-track visibility switches.
- Right-side vertical sample tab bar (`Sample 0 / 1 / 2`) with immediate gate
  `PASS / FAIL` badges.
- Side-by-side KPI cards (baseline vs comparison) + `compare_sleep_plans`
  delta card (+ Realized Sensitivity KPI rows while the overlay is on).
- **Five synchronized tracks on the identical 15-min lattice** (pixel-level
  cross-track X alignment, shared Reference Time line, zone shading, time
  axis, crosshair):
  1. Track 1 — Schedule & Sleep Swimlanes: Duty flights with airport-pair
     labels, fixed Commitments, actual history sleep, dual-arm sleep blocks
     with duration / SE / `PASS|FAIL`, local daytime + dual-gate shading.
  2. Track 2 — Layer 1 UMP Alertness & Homeostasis: `P(t)` with the ADR-0001
     boundary rendered visually (Duty spans dashed reference-only, off-duty
     waking solid, sleep faint), the `340 ms (0.06% BAC)` coral dashed
     threshold with rose off-duty-only exceedance shading, plus `S(t)` /
     `T(t)` with per-curve toggles.
  3. Track 3 — Layer 1 Feasibility Sweep: Eq 2 `SOL(t)` (15 min optimal /
     30 min hard-gate reference lines) and Eq 3 spontaneous duration
     (6.0 h bifurcation line) as two tightly stacked sub-plots sharing the
     X scale — no dual-axis label collisions.
  4. Track 4 — Layer 2 Slow-Debt Recovery: `ReserveScore` 0–100 (left) with
     `d̄(t)` / `d(t)` (right, sleep-debt units, zero line marked).
  5. Track 5 — Circadian Phase Shift & Alignment: `Δφ(t)` curves + per-day
     Composite Phase Deviation dots (x / y / CPD in tooltips).
- Cross-track synchronized crosshair: pointer move snaps to the exact
  15-min lattice point, click / Enter locks, Escape unlocks, keyboard steps
  (`←`/`→` 15 min, `Shift` 1 h, `PageUp`/`PageDown` 6 h); a sticky
  monospace `tabular-nums` readout bar shows the crosshair instant
  (Home / Local / UTC), the duty / sleep / awake state, and both arms' key
  physiology values.
- 2-column per-block diagnostic card grid (SOL, planned vs spontaneous,
  sleep efficiency, Cliff Margin, inertia buffer, `PASS/FAIL` + structured
  failure codes with verbatim details) and the green-bordered scenario
  insight box with headline `compare_sleep_plans` deltas (EN / 中文).
- Reproducible high-DPI README screenshots: `pnpm capture:screenshots`
  (zero new npm dependencies — drives the locally installed Edge / Chrome
  over native CDP; hard-fails on any console error / pageerror and runs a
  programmatic text-bounds overlap check) writes `docs/assets/*.png`.
