# Rooster Physiology & Schedule Visualization Panel (Slice 1)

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

## Slice 1 scope

- Top bar with read-only snapshot meta and `EN / 中文` toggle (default English,
  aligned with `GLOSSARY.md`).
- Top Eva A–F scenario pill switcher.
- View controls: comparison-arm select (multi-arm compatible), `Raw` vs
  `Effective (Fallback)`, `Home / Local / UTC` timezone frames, `144 h Tail`
  toggle.
- Right-side vertical sample tab bar (`Sample 0 / 1 / 2`) with immediate
  gate `PASS / FAIL` badges.
- Side-by-side KPI cards (baseline vs comparison) + `compare_sleep_plans`
  delta card.
- Track 1 — Schedule & Sleep Swimlanes: Duty flights with airport-pair
  labels, fixed Commitments, actual history sleep, dual-arm sleep blocks
  with duration / SE / `PASS|FAIL`, local daytime + dual-gate shading, and
  the full legend.

Track 2–5 curves, crosshair, per-block diagnostic card grid and README
screenshots belong to Slice 2 (#32); the data contract already exports every
curve they need.
