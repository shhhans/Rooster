# Rooster

[![CI](https://github.com/shhhans/Rooster/actions/workflows/ci.yml/badge.svg)](https://github.com/shhhans/Rooster/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Rooster is a biomathematical sleep physiology engine, an off-duty wellbeing evaluation framework, and a schedule research platform for aviation crew and irregular shift schedules.**

> ### Scope & Non-Clinical Disclaimer
>
> Rooster serves crew members' **off-duty wellbeing and recovery** — it never optimizes flight-duty alertness for an airline ([ADR-0001](docs/adr/0001-optimize-off-duty-wellbeing.md)). Every output is a biomathematical model calculation intended for research and personal schedule reflection. Rooster is **not** a clinical tool: it provides no medical advice, no clinical fatigue assessment, and no fitness-for-duty determination.

## Sleep Physiology Model

Rooster's core is a three-layer, strictly one-way pipeline ([ADR-0002](docs/adr/0002-decouple-physiology-metrics-and-policy.md)): objective physiology simulation, decoupled evaluation, and (in progress) planning policy.

```mermaid
flowchart TD
    R["Roster (Duty and timezone transitions)"]
    HB["Habitual Schedule"]
    LX["Light exposure"]
    MEL["Optional oral melatonin (H3)"]

    subgraph L1["Layer 1: Physiology Dynamics"]
        FG["Forger99 circadian pacemaker"]
        BR["Breslow13 exogenous melatonin phase shift (PMC3733227, pure phase shift)"]
        UM["UMP Kernel (Ramakrishnan 2016b + Vital-Lopez 2021, Plan B' anti-drift asymptote)"]
        OUT["P(t) PVT mean RT, homeostatic S(t), wake threshold T(t), SOL(t), spontaneous sleep duration, instantaneous debt d(t), internal phase shift delta_phi(t)"]
        FG --> UM
        BR --> UM
        UM --> OUT
    end

    subgraph L2["Layer 2: Decoupled Evaluation and Feasibility"]
        VG["Validity gate (Strategic Nap track, Cliff Margin)"]
        RC["Slow-Debt Recovery Curve and ReserveScore (causal 24 h)"]
        CP["Composite Phase Deviation (CPD)"]
        WQ["Off-Duty Waking Quality (340 ms / 0.06% BAC exceedance, W_eff)"]
        RS["Realized Sensitivity"]
    end

    subgraph L3["Layer 3: Reactive and Proactive Scheduling (In Progress)"]
        PL["Reactive advisories and proactive planner"]
    end

    R --> L1
    HB --> L1
    LX --> L1
    MEL --> BR
    OUT --> VG
    OUT --> RC
    OUT --> CP
    OUT --> WQ
    OUT --> RS
    L2 --> L3
```

### Model Components & Literature Anchors

| Component | Role | Primary literature | Docs |
| --- | --- | --- | --- |
| Forger99 circadian pacemaker | Endogenous circadian oscillator; anchors the entrained baseline for `delta_phi(t)` | Forger, Jewett & Kronauer (1999) | [ADR-0003](docs/adr/0003-layer1-ump-and-exogenous-melatonin.md) |
| Breslow13 exogenous melatonin (`H3`) | Chronobiotic phase shift from optional oral melatonin; pure phase shift with no acute sleep-inducing term | Breslow et al. (2013), PMC3733227 | [ADR-0003](docs/adr/0003-layer1-ump-and-exogenous-melatonin.md) |
| UMP Kernel | Continuous `P(t)` (PVT mean RT), homeostatic `S(t)`, sleep debt `d(t)` with the plan-B' anti-drift asymptote | Ramakrishnan et al. (2016b), *Sleep* 39(1):249–262 | [Kernel doc](docs/ump-vl2021-kernel.md), [ADR-0003](docs/adr/0003-layer1-ump-and-exogenous-melatonin.md) |
| SOL Eq (2) & spontaneous duration Eq (3) | Predicted sleep-onset latency, spontaneous sleep duration, and the 6.0 h bifurcation cliff | Vital-Lopez et al. (2021), *Sleep* 44(5):zsaa263 | [Kernel doc](docs/ump-vl2021-kernel.md), [ADR-0002](docs/adr/0002-decouple-physiology-metrics-and-policy.md) |
| Validity gate thresholds | 340 ms PVT impairment threshold (0.06% BAC), SOL 15/30 min bands, **Strategic Nap** ≤ 40 min with a 15 min post-wake inertia buffer | Vital-Lopez et al. (2021b), *Sleep* 44(11):zsab144; Rosekind et al. (1994/1995) | [ADR-0002](docs/adr/0002-decouple-physiology-metrics-and-policy.md) |
| PVT response speed | Duration-weighted mean of `1000 / RT(t)` | Basner & Dinges (2011), *Sleep* 34(5) | [ADR-0002](docs/adr/0002-decouple-physiology-metrics-and-policy.md) |
| Composite Phase Deviation | Internal-phase circadian misalignment computed on `delta_phi(t)` | Fischer, Vetter & Roenneberg (2016), *Sci Rep* 6:38601 | [ADR-0002](docs/adr/0002-decouple-physiology-metrics-and-policy.md) |
| Panel view model | Read-only `rooster-panel-v1` JSON snapshot for the visualization panel | — | [ADR-0004](docs/adr/0004-physiology-panel-view-model.md) |

Exact equations, the two documented deviations from the printed supplementary material, circadian phase anchoring, and the soft-feasibility contract are recorded in the [Layer 1 kernel documentation](docs/ump-vl2021-kernel.md).

## Physiology & Schedule Visualization Panel

The repository ships a standalone read-only dashboard (`web/physiology-panel/`) that renders the exported `rooster-panel-v1` snapshot ([ADR-0004](docs/adr/0004-physiology-panel-view-model.md)): five synchronized tracks on one 15-minute lattice, a cross-track crosshair with a monospace readout bar, and per-block physiological diagnostic cards. It runs fully static, with zero backend.

![Rooster Physiology & Schedule Panel — five synchronized tracks for Eva D (SYD arrival): Vanilla LLM vs Instinctive Sleeper with the Realized Sensitivity overlay, 144 h Recovery Tail and the cross-track crosshair locked at an off-duty waking point where the Vanilla LLM plan crosses the 340 ms line](docs/assets/physiology-panel-5-tracks.png)

_Figure 1 — Five-track overview (Eva D · Vanilla LLM vs Instinctive Sleeper · Effective view · crosshair locked at +40 h). The UMP alertness track shows `P(t)` against the 340 ms impairment threshold, with **Duty** windows and off-duty intervals visually separated per [ADR-0001](docs/adr/0001-optimize-off-duty-wellbeing.md) / [ADR-0004](docs/adr/0004-physiology-panel-view-model.md); the Slow-Debt track draws the zero-jump causal **Slow-Debt Recovery Curve** with its **ReserveScore**; the phase track shows the internal phase shift `delta_phi(t)`; the dashed **Realized Sensitivity** overlay previews how the plan would score if sleep occurred later or shorter than planned, and the 144 h Recovery Tail extends the causal horizon past the planning window._

![Block diagnostics of the failing Eva A Vanilla LLM sample in Raw plan view: 2-column per-block cards with SOL, planned vs spontaneous duration, sleep efficiency, Cliff Margin, inertia buffer, PASS/FAIL badges and structured failure codes, plus the green-bordered scenario insight box](docs/assets/physiology-panel-diagnostics.png)

_Figure 2 — Per-block physiological diagnostics (Eva A failing sample · Raw plan view). Each **Sleep Block** card reports predicted SOL against the 15/30 min thresholds, planned vs spontaneous duration across the Eq 3 6.0 h bifurcation cliff with its signed **Cliff Margin**, sleep efficiency, and the post-wake inertia buffer, with structured gate-failure codes and verbatim details in the scenario insight box._

Local static preview:

```bash
cd web/physiology-panel
pnpm install
pnpm build && pnpm preview
```

## Quick Start

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Environment variables:

- `ROOSTER_TIMELINE_DB` — optional path to the SQLite timeline database. When unset, the backend uses `.timeline_kens/kernel.db` under the directory it is started from. To keep a reusable initial state intact, copy the database file first and point this variable at the copy.
- `MINIMAX_API_KEY` — required for roster preview (LLM-assisted parsing). A key is persisted to the timeline only after explicit user confirmation. Never commit API keys or database files.

For running the test suite, see [TESTING.md](TESTING.md).

## Architecture & Documentation Index

| Document | Contents |
| --- | --- |
| [GLOSSARY.md](GLOSSARY.md) | Canonical domain vocabulary for the whole project |
| [docs/ump-vl2021-kernel.md](docs/ump-vl2021-kernel.md) | Layer 1 kernel: equations, documented deviations, phase anchoring, verification |
| [docs/adr/0001-optimize-off-duty-wellbeing.md](docs/adr/0001-optimize-off-duty-wellbeing.md) | Off-duty wellbeing boundary (never optimizing flight-duty alertness) |
| [docs/adr/0002-decouple-physiology-metrics-and-policy.md](docs/adr/0002-decouple-physiology-metrics-and-policy.md) | Decoupled physiology / metrics / policy layers and gate thresholds |
| [docs/adr/0003-layer1-ump-and-exogenous-melatonin.md](docs/adr/0003-layer1-ump-and-exogenous-melatonin.md) | Layer 1 composition: Forger99 + Breslow13 feeding the UMP Kernel |
| [docs/adr/0004-physiology-panel-view-model.md](docs/adr/0004-physiology-panel-view-model.md) | Read-only `rooster-panel-v1` view-model contract |
| [docs/api/mvp-schedule-contract.md](docs/api/mvp-schedule-contract.md) | Code-verified MVP schedule, 3-gesture & local replan HTTP contract |
| [TESTING.md](TESTING.md) | Test tiers, fixtures, and how to run tests |
| [rooster_eval/README.md](rooster_eval/README.md) | Offline ablation harness + understanding v2 suite (`Eva A–F × T1–T7`, observe-only) |
| [LICENSE](LICENSE) | MIT License |

## Status & Roadmap

**Complete:**

- Layer 1 physiology kernel — UMP + Vital-Lopez (2021) with Forger99 + Breslow13 phase dynamics and the plan-B' anti-drift asymptote.
- Layer 2 decoupled evaluation facade — strict **Validity** gate, causal **Slow-Debt Recovery Curve** / **ReserveScore**, **Composite Phase Deviation**, **Off-Duty Waking Quality**, **Realized Sensitivity**, and the **Instinctive Sleeper** baseline.
- Standalone five-track visualization panel (`rooster-panel-v1`).

**In progress:**

- Layer 3 reactive & proactive planner (`rooster_full`).
- Full offline ablation benchmarks.

All model outputs are calculations, not clinical fatigue or fitness-for-duty judgments.
