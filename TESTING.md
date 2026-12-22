# Rooster Testing Standard

Single source of truth for writing, organizing, running, and reviewing tests in `shhhans/Rooster`.
Configuration truth lives in `pyproject.toml` (markers, `addopts`, `ruff`) and `.github/workflows/ci.yml` (CI lanes); do not duplicate test counts, exclusion inventories, or pinned package versions here.

## 1. Intent Tiers & Budgets

Every test declares one clear proving target. Budgets below are single-process per-test targets (including exclusive setup; shared module/session setup is accounted separately). Exceeding a budget is a signal to check for an unintended ODE call or missing fixture sharing—not a reason to weaken assertions.

| Tier | Target | Proves | Must Keep Real | Constraints |
| --- | --- | --- | --- | --- |
| **Rule** | `≤ 100 ms` | Pure scheduling constraints, boundary logic, sorting, formatting | Real rule engine & domain invariants | Zero ODE, zero disk DB, zero network |
| **Mechanism & API** | `≤ 1 s` | FastAPI routes, SQLite persistence, JSONL `fsync`/resume, locks, CLI flags, retry/concurrency | Real HTTP/SQLite/filesystem/thread paths | Zero real ODE solves in test bodies (use `fast_ablation` / `stub_reactive_compute` or an equivalent isolated seam), zero real LLM/network |
| **Numeric & Integration** | `≤ 5 s` | Layer 1/2 model behavior and caller seams | Real solver on the shortest valid window | No redundant full-month or multi-scenario loops |
| **Scientific Regression & E2E** | Baseline-tracked | Step-halving convergence, literature PRC, full multi-scenario ablation smoke | Full real ODE & real scenario fixtures (mock LLM proves orchestration only) | Never copy into mechanism tests |

## 2. Canonical Fixtures & Test Helpers

Reuse shared test assets instead of building ad-hoc heavy snapshots or calling full 120 h Eva scenarios from unit tests. All assets below landed with `#36`.

| Need | Canonical Asset | Scope / Contract |
| --- | --- | --- |
| Routine API / non-transmeridian logic | `tests/fixtures/scenarios/steady_day.json` (24-48 h) | Minimal deterministic schedule; no cross-timezone overhead |
| Overlap, gate failure, reactive review | `tests/fixtures/scenarios/night_duty_conflict.json` | Contains duty overlap & short-fragment boundaries |
| Roster parser & HTTP route isolation | `tests/fixtures/scenarios/roster_minimal.json` | Lightweight synthetic roster input |
| Full-fidelity physiological / E2E smoke | `rooster_eval/scenarios/` (Eva 120 h) | **Scientific regression & limited E2E smoke only** |
| Ablation / CLI / resilience mechanics | `tests/conftest.py` `fast_ablation` (doubles in `tests/helpers/fake_physics.py`) | Deterministic ms-level evaluator & instinctive stub preserving real geometric `duty_overlap` gate semantics; locked by a parity test against the real gate across mock sample classes (`tests/test_fake_physics_parity.py`) |
| Reactive timeline rules without monthly ODE | `tests/conftest.py` `stub_reactive_compute` (helper in `tests/helpers/stub_reactive_compute.py`) | Replaces only `reactive_review.compute`; keeps `review()` and `check_plan()` real |
| Isolated DB / FastAPI app | `tests/conftest.py` `isolated_db` / `isolated_app` | Forces `tmp_path`; never touches default disk DB |

## 3. Hard Guardrails

1. **No ODE tax in mechanism tests**: Tests proving persistence, resume, concurrency, CLI flags, HTTP routes, or rule checks must never run repeated real ODE solves in test bodies—use `fast_ablation` / `stub_reactive_compute` (or equivalent isolated seams / module-scoped read-only baseline). `fast_ablation` includes a **fail-fast solver guard** (`tests/test_ode_solver_guard.py`) that raises immediately if a mechanism test accidentally invokes the real Layer 1/2 ODE solver, plus a parity test against the real gate (`tests/test_fake_physics_parity.py`).
2. **Database & `pytest-xdist` isolation**:
   - Never read or write the real `kernel.db` or the frozen sandbox DB `evaluation-initial-2026-11.db`; sandbox runs copy to a temp path and point `ROOSTER_TIMELINE_DB` there. Never commit `.db` files or secrets (`MINIMAX_API_KEY`).
   - Every DB test uses `:memory:`, `create_app(str(tmp_path / "<any-name>.db"))`, or `monkeypatch.setenv("ROOSTER_TIMELINE_DB", str(tmp_path / "kernel.db"))` + `app.invocation.reset_isolated_db()`.
   - Test startup installs a **default-DB guard** (`tests/conftest.py`, self-tested in `tests/test_default_db_guard.py`) that rejects opening any `.timeline_kens/kernel.db` layout or `evaluation-initial-2026-11.db` before SQLite connects.
   - All tests must be `pytest-xdist` worker-safe (no shared cwd files, fixed ports, or unisolated global mutable state).
3. **Cross-platform numerical assertions vs. bit-exact provenance**:
   - Use exact equality for discrete outputs (including exact discrete/integer arrays), raw input/file hashes, and same-environment byte-identity contracts.
   - For cross-platform continuous quantities, assert with physically justified `atol` / `rtol` (`rel_tol=0` is valid when paired with a justified positive `abs_tol`, e.g., near zero; compare circadian phase by circular difference). Never round historical hashes to silence a mismatch.
   - Do not add `sha256(raw float trace)`, bit-exact float equality (`rel_tol=0` and `abs_tol=0`), or cross-BLAS floating-point `np.array_equal` to portable regression tests. Separate portable semantic assertions from platform-bound bit-exact provenance checks; mark only the bit-exact portion `@pytest.mark.provenance_platform_bound` with evidence from CI and local frozen-toolchain verification (cross-platform governance tracked in `#35`).
4. **Markers — stratify only, never weaken**:
   - Keep only the two registered markers in `pyproject.toml` (`--strict-markers`): `slow` and `provenance_platform_bound`. Do not invent per-tier markers.
   - Never delete, skip, or loosen assertions to make a test faster.
   - **`slow` lifecycle**: CI runs the whole portable suite in a single `test` job (see Section 5). After that transition, `@pytest.mark.slow` is strictly an optional local TDD filter covering at most 5 eligible `>= 30 s` single-process scientific/E2E nodeids (currently: the 6-scenario full-fidelity mock ablation E2E, the Burgess PRC literature regression, and the half-step numerical-convergence rollout); ordinary tests never need `slow`.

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
| Fast suite (parallel, Windows default `-n 4`) | `$PY -m pytest tests -n 4 --dist worksteal -m "not slow" --tb=short -q` |
| Full suite (parallel, Windows) | `$PY -m pytest tests -n 4 --dist worksteal --tb=short -q` |
| Full suite (Linux local, includes platform-bound) | `pytest tests -n auto --dist worksteal --tb=short -q` |
| Portable suite (matches Linux CI scope) | `pytest tests -n auto --dist worksteal -m "not provenance_platform_bound" --tb=short -q` |
| Inspect slow tail | `$PY -m pytest tests --durations=20 -q` |
| Static checks | `$PY -m ruff check .` |

> Windows note: `-n auto` on high-core Windows hosts can hit the pagefile ceiling (`WinError 1455`); start at `-n 4` and lower to `-n 2` (or run targeted files) if memory is tight or other tasks run in parallel. Linux CI uses `-n auto`.

## 5. CI & Review Enforcement

- **CI gates** (`.github/workflows/ci.yml`, `ubuntu-latest`, fixed branch-protection names `checks` and `test`):
  - `checks`: runs `ruff check .` (ruff spec extracted from `requirements-dev.txt`, hardened against trailing comments and unmatched lines).
  - `test`: the single pytest lane — `pytest tests -n auto --dist worksteal -m "not provenance_platform_bound" --tb=short -q --durations=10` with the public-invocation env vars (`ROOSTER_IMPORT_PATH` / `ROOSTER_RESET_FN`). No `fast-test` / `slow-test` split: mechanism tests run on the `fast_ablation` seam, so the handful of `slow` scientific/E2E regressions fit inside the same parallel run.
  - Honest current baseline: the Linux CI single `test` job measures ~5 min total; the critical path is the full-fidelity-physics `test_end_to_end_mock_full_suite` alone (~225 s on the runner). Moving that E2E to nightly is the pending C2 decision, so the single `test` gate is collapsed first while keeping full-fidelity coverage.
- **Standards Review blocking criteria** (cold-start PR review):
  - Mechanism/API/rule test running real Layer 1/2 ODE solves in its test body without justification;
  - Bare `create_app()` or unisolated disk DB / shared mutable state under `pytest-xdist`;
  - Stubbing the unit under test, deleting the sole real-physics coverage, or loosening numerical tolerances without physical justification;
  - Adding `@pytest.mark.provenance_platform_bound` without cross-platform failure evidence + local frozen-toolchain pass evidence;
  - Undeclared direct test dependencies missing from `requirements-dev.txt`.
