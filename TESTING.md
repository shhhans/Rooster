# Rooster Testing Standard

Single source of truth for writing, organizing, running, and reviewing tests in `shhhans/Rooster`.
Configuration truth lives in `pyproject.toml` (markers, `addopts`, `ruff`) and `.github/workflows/ci.yml` (CI lanes); do not duplicate test counts, exclusion inventories, or pinned package versions here.

## 1. Intent Tiers & Budgets

Every test declares one clear proving target. Budgets below are single-process per-test targets (including exclusive setup; shared module/session setup is accounted separately). Exceeding a budget is a signal to check for an unintended ODE call or missing fixture sharing—not a reason to weaken assertions.

| Tier | Target | Proves | Must Keep Real | Constraints |
| --- | --- | --- | --- | --- |
| **Rule** | `≤ 100 ms` | Pure scheduling constraints, boundary logic, sorting, formatting | Real rule engine & domain invariants | Zero ODE, zero disk DB, zero network |
| **Mechanism & API** | `≤ 1 s` | FastAPI routes, SQLite persistence, JSONL `fsync`/resume, locks, CLI flags, retry/concurrency | Real HTTP/SQLite/filesystem/thread paths | Zero real ODE solves in test bodies (use `fast_ablation` or an equivalent isolated seam), zero real LLM/network |
| **Numeric & Integration** | `≤ 5 s` | Layer 1/2 model behavior and caller seams | Real solver on the shortest valid window | No redundant full-month or multi-scenario loops |
| **Scientific Regression & E2E** | Baseline-tracked | Step-halving convergence, literature PRC, full multi-scenario ablation smoke | Full real ODE & real scenario fixtures (mock LLM proves orchestration only) | Mark pure-physics/literature baselines `@pytest.mark.scientific` (path-aware PR CI); never copy into mechanism tests |

## 2. Canonical Assets, Testing Seams & What NOT to Test

### 2.1 Canonical Fixtures & Test Helpers

Reuse shared test assets instead of building ad-hoc heavy snapshots or calling full 120 h Eva scenarios from unit tests. All assets below landed with `#36`.

| Need | Canonical Asset | Scope / Contract |
| --- | --- | --- |
| Routine API / non-transmeridian logic | `tests/fixtures/scenarios/steady_day.json` (24-48 h) | Minimal deterministic schedule; no cross-timezone overhead |
| Overlap and gate failure | `tests/fixtures/scenarios/night_duty_conflict.json` | Contains duty overlap & short-fragment boundaries |
| Roster parser & HTTP route isolation | `tests/fixtures/scenarios/roster_minimal.json` | Lightweight synthetic roster input |
| Full-fidelity physiological / E2E smoke | `rooster_eval/scenarios/` (Eva 120 h) | **Scientific regression & limited E2E smoke only** |
| Ablation / CLI / resilience mechanics | `tests/conftest.py` `fast_ablation` (function) / `fast_ablation_module` (module) (doubles in `tests/helpers/fake_physics.py`) | Deterministic ms-level evaluator, instinctive stub, Layer 3 planner stub & panel-compute double preserving real geometric `duty_overlap` gate semantics; both fixtures share one activator and install Guard A; module-scoped fixtures computing ablation/panel data must depend on `fast_ablation_module`; locked by a parity test against the real gate across mock sample classes (`tests/test_fake_physics_parity.py`) |
| Isolated DB / FastAPI app | `tests/conftest.py` `isolated_db` / `isolated_app` | Forces `tmp_path`; never touches default disk DB |

### 2.2 Canonical Testing Seams

Every subsystem exposes one highest-level public seam. New tests target these entries; do not reach past them into private helpers unless the table explicitly names a lower-level public entry.

The table lists representative public entry points, not an exhaustive mirror of each module's exports; for Layer 1, `app.sleep_model.api.__all__` is the authoritative re-export list. When a symbol is re-exported by `app.sleep_model.api`, tests must import it from `app.sleep_model.api` rather than from the underlying kernel module. Any lower-level module contract that a kernel/component test genuinely needs beyond `api` must be registered below with its scope.

| Subsystem | Canonical public seam | Representative public entry points (not exhaustive) | Typical test location |
| --- | --- | --- | --- |
| **Layer 1** | `app.sleep_model.api` | `compute`, `initialize`, `advance_state`, `concatenate_traces`, `resolve_components`, `sleep_expectation`, `phase_markers`, `sleep_hours`, `soft_metrics_row`, `UNITS`, `resolve_layer1_kernel`, `LAYER1_KERNELS`, `DEFAULT_LAYER1_KERNEL`, `initial_ump_state`, `advance_ump`, `alertness_impairment`, `sleep_latency_minutes`, `spontaneous_sleep_duration_hours`, `cliff_analysis`, `circadian_phase_offset_hours`, `entrained_baseline`, `entrained_cbtmin_local_hour`, `kernel_label` | `tests/test_model_public_api.py`, `tests/test_sleep_model_v2.py`, `tests/test_ump_vl2021_kernel.py`, `tests/test_sleep_model_rollout.py` |
| **Layer 2** | `app.evaluation.facade` | `evaluate_sleep_plan`, `compare_sleep_plans` (re-exported by `app.evaluation` together with `simulate_instinctive_schedule` and report dataclasses) | `tests/test_layer2_evaluation.py`, `tests/test_layer2_instinctive_realized.py`, `tests/test_fake_physics_parity.py` |
| **Layer 3** | `app.planner` | `plan_sleep_schedules(timeline_snapshot, *, reference_time_utc, horizon_hours=120.0, physiology_config=None, max_evaluated_candidates=8, enable_sleep_inertia=True, experiment=None)` by default the enhanced deterministic `event_search` (all four PR #78 gap-closure switches + `max_evaluations=240`) + explicit 3D frontier returning `PlannerResult` (Pareto frontier `candidates` with full Layer 2 `SleepPlanReport` per candidate, lifestyle picks `more_daytime` / `less_fatigue` / `reserve_first`, `balanced`, deterministic `stats`); `plan_sleep_schedules_legacy` / explicit `PlannerExperimentConfig(search_backend='beam', policy_version='old_4d')` selects the archived ADR-0005 comparison | `tests/test_layer3_planner.py`, `tests/test_layer3_planner_boundaries.py` |
| **Read-only Observation** | `app.observation` | `observe_track`, `observe_event` | `tests/test_observation_tools.py` |
| **HTTP / Timeline API** | `app.main.create_app` + `fastapi.testclient.TestClient`; `app.invocation` direct-import surface | Timeline/sleep/roster/baseline/commute routes via `TestClient(create_app(tmp_db))`; invocation `ingest_*`, `correct_*`, `retract_*`, `list_*`, `get_*`, `reset_isolated_db` | `tests/validation/test_rooster_sleep.py`, `tests/validation/test_rooster_002_timeline.py`, `tests/test_schedule_correction_idempotency.py`, `tests/test_proposal_isolation.py`, `tests/roster_parser/test_roster_routes.py` |
| **`rooster_eval`** | `rooster_eval.ablation` package exports + CLI `python -m rooster_eval.ablation` (`rooster_eval.ablation.cli`); sandbox seam `rooster_eval.sandbox.create_sandbox`; understanding v2 exports `rooster_eval.understanding` (`build_suite`, `UnderstandingSuite`, `run_understanding`, `UnderstandingRunConfig`, `OracleMockProvider`, `MiniMaxChatProvider`, `grade_scenario`) + CLI `python -m rooster_eval.understanding`; landscape exports `rooster_eval.landscape` (`build_suite`, `LandscapeSuite`, `run_landscape`, `LandscapeRunConfig`, `OracleMockProvider`, `MiniMaxChatProvider`, `score_track_b_case`, `grade_track_a_case`) + CLI `python -m rooster_eval.landscape`; mvp_agent exports `rooster_eval.mvp_agent` (`build_suite`, `MvpAgentSuite`, `MvpAgentCase`, `run_mvp_agent`, `run_mvp_case`, `MvpAgentRunConfig`, `OracleMockProvider`, `PayloadCapture`, `CapturingProvider`, `scan_capture`, `grade_mvp_case`, `export_blind_pack`, `summarize_initial_observe`) + CLI `python -m rooster_eval.mvp_agent` | `run_ablation`, `RunConfig`, `read_trace_lines`, `write_outputs`, `load_scenario(s)`, `validate_scenario`, `extract_fixtures`, `default_registry`, `PlannerArm`/arm classes, `export_panel_data`, `write_panel_data`; understanding `build_suite`, `default_suite`, `run_understanding`, `OracleMockProvider`, `grade_scenario`, `build_report`, `render_markdown`, `main`; landscape `build_suite`, `default_suite`, `run_landscape`, `OracleMockProvider`, `grade_track_a_case`, `score_track_b_case`, `build_report`, `render_markdown`, `main`; mvp_agent `build_suite`, `default_suite`, `run_mvp_agent`, `run_mvp_case`, `OracleMockProvider`, `CapturingProvider`, `PayloadCapture`, `scan_capture`, `scan_payload`, `grade_mvp_case`, `export_blind_pack`, `summarize_initial_observe`, `main` | `tests/test_eval_ablation_*.py`, `tests/test_panel_export.py`, `tests/test_fake_physics_parity.py`, `tests/test_understanding_v2.py`, `tests/test_landscape_eval.py`, `tests/test_mvp_agent_eval.py` |
| **Frontend (`web/physiology-panel`)** | Root app `<PhysiologyPanelApp />` (`web/physiology-panel/src/PhysiologyPanelApp.tsx`) with Vitest + React Testing Library | `pnpm test` (`vitest run`, jsdom + `src/test/setup.ts`) | `web/physiology-panel/src/test/PhysiologyPanelApp.test.tsx` |
| **Frontend (`web/app`)** | Root app `<RoosterApp />` (`web/app/src/RoosterApp.tsx`) with Vitest + React Testing Library; only the injected `RoosterApi` HTTP client boundary is mocked | `pnpm test` (`vitest run`, jsdom + `src/test/setup.ts`) | `web/app/src/test/RoosterApp.test.tsx` |

**Seam rule**: new Specs (`/to-spec`) and test changes must reuse a seam registered in this table by default. If a spec genuinely requires a new seam, state the reason explicitly in the spec/PR and register that seam in this table in the same change. Tests changed in a PR must follow the registered seam and subentry rules above (no direct imports of unregistered lower-level modules, and no calls to private helper signatures).

**Layer 1 kernel public subentries** (registered lower-level contracts for kernel-level tests that cannot or should not go through `api.compute`):

- **`app.sleep_model.contracts`**: `DEFAULTS`, `PHYSIOLOGICAL_DEFAULTS`, `digest`, `physiological_configuration` — configuration separation, default-pinning, and artifact-digest contract tests.
- **`app.sleep_model.literature`** (re-exporting raw `app.sleep_model.ump` / anchor math where `api` does not re-export it): `NOMINAL_CBTMIN_LOCAL_HOUR`, `baseline_orbit_hours`, `sample_row_phase_offset`, `state_from_sleep_history`, `circadian_process`, `latency_band`, `sleep_termination_threshold_ms`, `soft_feasibility_score`, `UMP_PARAMETERS`, `VL2021_DURATION_PARAMETERS`, `VL2021_SOL_PARAMETERS`, `MODE_BPRIME`, `MODE_PAPER`, kernel constants/anchor values (`BIFURCATION_LONG_HOURS`, `CIRCADIAN_ORIGIN_HOURS`, `D0`, `D_MEAN_HABITUAL_BPRIME`, `D_SLEEP_ASYMPTOTE_BPRIME`, `D_SLEEP_ASYMPTOTE_PAPER`, `HABITUAL_SLEEP_HOURS`, `HABITUAL_WAKE_HOURS`, `HARMONIC_AMPLITUDES`, `SLEEP_DEBT_FLOOR`), `PR07_VARIANTS`, `dbb84_advance`, `pr07_rhs` — kernel equation, published-anchor, phase-offset, and body-orbit unit tests only. Symbols re-exported by `api` (`advance_ump`, `circadian_phase_offset_hours`, `sleep_latency_minutes`, `spontaneous_sleep_duration_hours`, `entrained_baseline`, `dbb84_feasibility`, `pr07_feasibility`, etc.) must still be imported from `app.sleep_model.api`.
- **`app.sleep_model.entrainment`**: non-re-exported alignment helpers (`MELATONIN_ALIGNMENT_LABEL`, `melatonin_aligned_clock_hours`, `melatonin_aligned_initial_state`, `melatonin_phase_offsets`) — endogenous/exogenous entrainment alignment tests.
- **`app.sleep_model.melatonin`**: component-level public configuration/constants and model helpers (`melatonin_configuration`, `MELATONIN_*`, `SOURCE_*`, `EXOGENOUS_*`, `ORAL_*`, `BLOOD_VOLUME_LITERS`, `PICO_MOLAR_PER_MG`, etc.) — melatonin component/channel contract tests; end-to-end computation stays on `app.sleep_model.api`.
- **`app.sleep_model.circadian`**, **`app.sleep_model.homeostat`**, **`app.sleep_model.light`**, **`app.sleep_model.normalize`**: lower-level Layer 1 equation/time/light primitives (`circadian.rhs`, `homeostat.advance`, `light_at`, `INDOOR_ACTIVITY_LUX`, `dt`) — equation, photopic-light, time-normalization unit tests, and re-export identity tests.
- **`app.sleep_model.experiments`**: `experiments.run` — explicit experiments-wrapper contract tests.
- **Layer 3 fast kernel & event search**: `app.planner.fast_kernel` (`FastKernel`, `FastEvaluation`) and `app.planner.event_search` (`run_event_search`, `EventSearchConfig`, `EventSearchResult`, `EventCandidate`, `EventSearchMetrics`, `ParetoArchive`) — pure-numeric 6D minute-kernel alignment against `evaluate_sleep_plan(..., enable_sleep_inertia=True)` and deterministic 4D Pareto event-search contract tests (`tests/test_fast_kernel.py`, `tests/test_event_search.py`). `app.planner.landscape` (`SchedulingLandscape`, `Band`, `SmoothPull`, `Attendance`, `PhaseAt`, `ChangeLimit`, `TAU_PRESETS`, `evaluate_waking_weight`, `validate_landscape`, `upsert_pull`, `remove_pull`, `reset_landscape`, `sample_landscape_window`, `reproject_dual_views`, geometry/candidate adapters) — frozen landscape contract validation, smooth baseline and continuous SmoothPull terrain, named pull CRUD reversibility, raw-view invariance and dual-view same-pool reprojection tests (`tests/test_planner_landscape.py`). `app.planner.warm_start` (`WarmStartBlock`, `WarmStartSeed`, `relocate_warm_start_seed`, `diagnose_warm_start_seed`, `repair_warm_start_seed`, `run_warm_start_search`, `continuous_cooperative_refine`, `authorized_transition_violations`) — frozen warm-start seed/authority validation, relocation/stale rejection, bounded authorized repair statuses, reserved budget accounting and fixed-topology cooperative refinement tests (`tests/test_planner_warm_start.py`). `app.planner.tools` (`PlannerToolSession`, `TOOL_SCHEMAS`, `get_tool_schemas`, `execute_tool`, `observe`, `inspect_landscape`, `modify_landscape`, `modify_sleep`, `search`) — deterministic five-tool executor/schema layer, 15-minute local landscape inspection, conflict-rejecting landscape CRUD, sleep draft/pinned handling and landscape-guided warm/cold search tests (`tests/test_planner_tools.py`). `app.planner.agent` (`SchedulingAgent`, `MockProvider`, `OpenAICompatibleProvider`, `PRODUCTION_SYSTEM_PROMPT`) — bounded six-tool loop, deterministic offline mock provider and context/memory injection hooks (`tests/test_schedule_agent_proposals.py`). Registered as explicit Layer 3 subentries because these modules are independent of the top-level `plan_sleep_schedules` loop, so their numerical-parity, gate, contract and determinism properties cannot be proven through that facade.
- **Shared time contract**: `app.contracts.time` / `app.contracts` (`dt`, `stamp`, `interval`, `overlap`, `merge`, `local_instant`, `clock_hours`) — neutral time primitive tests and legacy `app.sleep_model.normalize` re-export identity tests.
- **Timeline baseline setup**: `app.domain.timeline.baseline.generate_baseline` on an isolated `client.app.state.timeline_service.store` — baseline setup for HTTP/timeline route validation tests only.

### 2.3 What NOT to Test

- **No scientific/heuristic effectiveness assertions in unit tests**: never hard-code research goals such as "the solver must beat baseline X" into unit test assertions; those effectiveness comparisons belong in offline ablation reports and the visualization panel.
- **No brittle automation for one-off work or manual visual checks**: do not write fragile automated tests for one-off data extraction/repair scripts or scenarios a Spec explicitly marks for manual visual verification.
- **No PR/rework archaeology files**: never create test files named after a PR or rework round (e.g., `test_*_fix1_rework.py`); valid regressions must live in the corresponding domain behavior test file.
- **No bypassing public seams**: never lock private helper signatures, internal implementation details, or cross-platform bit-exact float hashes by reaching around a registered public seam.

## 3. Hard Guardrails

1. **No ODE tax in mechanism tests + Guard A (seam puncture)**: Tests proving persistence, resume, concurrency, CLI flags, HTTP routes, or rule checks must never run repeated real ODE solves in test bodies—use `fast_ablation` (function scope) or `fast_ablation_module` (module scope) from `tests/conftest.py`. Both fixtures share one patch list/activator and include **Guard A**: while either fixture is active, any accidental entry into the real Layer 1 ODE integration kernel raises a `RuntimeError` (`ODESolverGuardError`) immediately instead of silently running real physics. Module-scoped fixtures that compute ablation/panel data must depend on `fast_ablation_module` so the seam is active before module setup (a function-scoped `usefixtures('fast_ablation')` cannot protect module-scoped fixtures). Self-tests: `tests/test_harness_guards.py`, `tests/test_ode_solver_guard.py`; plus a parity test against the real gate (`tests/test_fake_physics_parity.py`).
2. **Database & `pytest-xdist` isolation**:
   - Never read or write the real `kernel.db` or the frozen sandbox DB `evaluation-initial-2026-11.db`; sandbox runs copy to a temp path and point `ROOSTER_TIMELINE_DB` there. Never commit `.db` files or secrets (`MINIMAX_API_KEY`).
   - Every DB test uses `:memory:`, `create_app(str(tmp_path / "<any-name>.db"))`, or `monkeypatch.setenv("ROOSTER_TIMELINE_DB", str(tmp_path / "kernel.db"))` + `app.invocation.reset_isolated_db()`.
   - Test startup installs a **default-DB guard** (`tests/conftest.py`, self-tested in `tests/test_default_db_guard.py`) that rejects opening any `.timeline_kens/kernel.db` layout or `evaluation-initial-2026-11.db` before SQLite connects.
   - All tests must be `pytest-xdist` worker-safe (no shared cwd files, fixed ports, or unisolated global mutable state).
3. **Cross-platform numerical assertions**:
   - Use exact equality for discrete outputs (including exact discrete/integer arrays), raw input/file hashes, and same-environment byte-identity contracts.
   - For cross-platform continuous quantities, assert with physically justified `atol` / `rtol` (`rel_tol=0` is valid when paired with a justified positive `abs_tol`, e.g., near zero; compare circadian phase by circular difference). Never round historical hashes to silence a mismatch.
   - Do not add `sha256(raw float trace)`, bit-exact float equality (`rel_tol=0` and `abs_tol=0`), or cross-BLAS floating-point `np.array_equal` to regression tests. Platform-bound provenance hashes are retired: the same portable test suite runs unchanged on Windows local and Linux CI.
4. **Markers — stratify only, never weaken**:
   - Keep only the three registered markers in `pyproject.toml` (`--strict-markers`): `slow`, `e2e_full` (exclusively on the full-fidelity mock ablation E2E, C2-A), and `scientific` (pure physiology/literature baseline regressions: step-halving convergence, Burgess PRC, literature benchmarks, exogenous melatonin). Do not invent per-tier markers.
   - Never delete, skip, or loosen assertions to make a test faster; keep a single minimal real-physics single-sample comparison where numeric parity must stay pinned to the real evaluator.
   - **`scientific` path-aware PR CI**: `pull_request` runs `-m "not e2e_full"` (including `scientific`) only when changed files touch `app/sleep_model/`, `pyproject.toml`, or `tests/conftest.py`; otherwise it runs `-m "not e2e_full and not scientific"` for a fast PR wall clock. Push to `main`, nightly `schedule` (02:00 UTC / 10:00 Beijing) and `workflow_dispatch` always run the full suite including `scientific` and `e2e_full` (C2-A, Hans decision).
   - **`slow` lifecycle**: `@pytest.mark.slow` is strictly an optional local TDD filter for heavyweight `>= 30 s` single-process scientific/E2E cases (the Burgess PRC literature regression, the half-step numerical-convergence rollout, and the full `e2e_full` smoke which also carries `e2e_full`); ordinary tests never need `slow`.
   - **Guard B (unmarked timeout red line)**: `tests/conftest.py` hooks `pytest_runtest_makereport` and fails any test not marked `slow` / `e2e_full` / `scientific` whose `setup + call` exceeds the fast-test budget (default `15s`, adjustable via `ROOSTER_FAST_TEST_BUDGET_S`). The failure hint points to a likely bypassed `fake_physics` seam or a missing explicit marker. Self-test: `tests/test_harness_guards.py`.

## 4. Running Tests Locally

Use the explicit `205agent` interpreter (never bare `python` on Windows) and set the public-invocation env vars when running validation or full suites:

```bash
export ROOSTER_IMPORT_PATH=app.invocation
export ROOSTER_RESET_FN=app.invocation.reset_isolated_db
PY="D:/Environments/Miniforge/envs/205agent/python.exe"
```

| Goal | Command |
| --- | --- |
| Targeted TDD loop (preferred during edits) | `$PY -m pytest tests/<file>.py -k "<expr>" -q` |
| Fast suite (parallel, Windows default `-n 4`) | `$PY -m pytest tests -n 4 --dist worksteal -m "not slow and not e2e_full and not scientific" --tb=short -q` |
| Full suite (parallel, Windows) | `$PY -m pytest tests -n 4 --dist worksteal --tb=short -q` |
| Full suite (Linux local) | `pytest tests -n auto --dist worksteal --tb=short -q` |
| Inspect slow tail | `$PY -m pytest tests --durations=20 -q` |
| Static checks | `$PY -m ruff check .` |

> Windows note: `-n auto` on high-core Windows hosts can hit the pagefile ceiling (`WinError 1455`); start at `-n 4` and lower to `-n 2` (or run targeted files) if memory is tight or other tasks run in parallel. Linux CI uses `-n auto`.

## 5. CI & Review Enforcement

- **CI gates** (`.github/workflows/ci.yml`, `ubuntu-latest`, fixed branch-protection names `checks` and `test`):
  - `checks`: runs `ruff check .` (ruff spec extracted from `requirements-dev.txt`, hardened against trailing comments and unmatched lines).
  - `test` on `pull_request`: path-aware marker scope on Ubuntu (`fetch-depth: 0`), with the public-invocation env vars (`ROOSTER_IMPORT_PATH` / `ROOSTER_RESET_FN`). When changed files match `app/sleep_model/`, `pyproject.toml`, or `tests/conftest.py`, it runs `-m 'not e2e_full'` (mechanism tests plus all real-physics `scientific` regressions); otherwise it runs `-m 'not e2e_full and not scientific'` (mechanism tests on the `fast_ablation`/`fast_ablation_module` seam), target ≤60 s. Unmarked tests over the Guard B budget fail the job.
  - `test` on `push` to `main`, nightly `schedule` (02:00 UTC = 10:00 Beijing) and `workflow_dispatch`: full `pytest tests -n auto --dist worksteal --tb=short -q --durations=15`, including `scientific` regressions and the 54-trajectory full-fidelity `e2e_full` mock ablation E2E (`tests/test_eval_ablation_cli.py::test_end_to_end_mock_full_suite`). **C2-A (Hans decision) is in effect**: the sole full-fidelity full-suite E2E is retained unchanged and runs on main/nightly/manual triggers, never removed or replaced by `fake_physics`; pull_request CI skips only that marker.
  - Honest baseline: `e2e_full` alone is minutes-scale on the CI runner; with C2-A pull_request runs the non-`e2e_full` suite (plus `scientific` only on physics-affecting path changes) while complete full-fidelity coverage stays on main/nightly/dispatch.
- **Standards Review blocking criteria** (cold-start PR review):
  - Mechanism/API/rule test running real Layer 1/2 ODE solves in its test body without justification;
  - Bare `create_app()` or unisolated disk DB / shared mutable state under `pytest-xdist`;
  - Stubbing the unit under test, deleting the sole real-physics coverage, or loosening numerical tolerances without physical justification;
  - Unit test asserting a scientific/heuristic effectiveness target (e.g., "solver must beat baseline X") instead of leaving it to offline ablation reports and visualization;
  - Brittle automated test for one-off data extraction/repair or a scenario explicitly marked for manual visual verification;
  - PR/rework-round test file (e.g., `test_*_fix1_rework.py`) instead of a domain behavior test;
  - Test bypassing a registered public seam to lock private helper signatures, internal implementation details, or cross-platform bit-exact float hashes;
  - New seam introduced without explicit justification and registration in Section 2.2;
  - Undeclared direct test dependencies missing from `requirements-dev.txt`.
