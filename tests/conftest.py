"""Shared test session configuration (Issue #36).

Installs mechanical guards for every test process (including every
pytest-xdist worker) and publishes the canonical shared fixtures:

- **default-DB guard**: any ``sqlite3.connect`` attempt against the repo's
  default ``.timeline_kens/kernel.db`` layout (at any ``.timeline_kens``
  location, including ``<cwd>``) or against the frozen sandbox database
  ``evaluation-initial-2026-11.db`` raises ``DefaultDBAccessError`` BEFORE a
  connection (or file) is created. Isolated databases (``:memory:``,
  pytest ``tmp_path``, system temp) are unaffected. Self-test:
  ``tests/test_default_db_guard.py``.
- **Guard A (seam puncture)**: while ``fast_ablation`` or
  ``fast_ablation_module`` is active, entering the real Layer 1 ODE
  integration kernel raises a clear ``RuntimeError`` (``ODESolverGuardError``)
  instead of silently falling back to real physics.
- **Guard B (unmarked timeout red line)**: any ordinary test without
  ``slow`` / ``e2e_full`` / ``scientific`` whose ``setup + call`` exceeds the
  fast budget (default 15 s, override with ``ROOSTER_FAST_TEST_BUDGET_S``)
  is failed with a hint that it likely bypassed ``fake_physics`` or needs an
  explicit marker. Self-test: ``tests/test_harness_guards.py``.
- shared fixtures: ``isolated_db`` / ``isolated_app`` (forced ``tmp_path``
  isolation), ``fast_ablation`` (function-scoped) and
  ``fast_ablation_module`` (module-scoped) deterministic fake Layer 1/2
  physics + fail-fast ODE solver guard; see
  ``tests/helpers/fake_physics.py``.
"""
import os
import sqlite3

import pytest

# ---------------------------------------------------------------------------
# default-DB guard: reject the real kernel.db / frozen sandbox DB before connect
# ---------------------------------------------------------------------------

_PROTECTED_DIR_NAME = '.timeline_kens'
_PROTECTED_DB_NAMES = frozenset({'evaluation-initial-2026-11.db'})

_REAL_SQLITE3_CONNECT = sqlite3.connect


class DefaultDBAccessError(RuntimeError):
    """A test tried to open a protected on-disk database (guard tripped)."""


def _guarded_database_reference(database):
    """Normalize one ``sqlite3.connect`` first argument to a checkable form.

    Returns ``None`` for always-isolated references (``:memory:`` and empty
    temporary databases, including their ``file:`` URI forms) or a
    normalized, case-folded absolute path string. Windows case and separator
    differences are folded via ``os.path.normcase``.
    """
    if isinstance(database, (bytes, bytearray)):
        database = os.fsdecode(database)
    if not isinstance(database, (str, os.PathLike)):
        return None                                  # non-path argument: not our concern
    text = os.fspath(database)
    if not text or text == ':memory:':
        return None
    if text.startswith('file:'):                     # URI form: check the path part only
        text = text[len('file:'):]
        if '?' in text:
            text = text.split('?', 1)[0]
        if not text or text == ':memory:':
            return None
        if text.startswith('//'):                    # URI authority (file://host/path)
            text = text[2:].split('/', 1)[-1] if '/' in text[2:] else ''
            if not text:
                return None
        text = '/' + text.lstrip('/')
    return os.path.normcase(os.path.normpath(os.path.abspath(text)))


def _assert_isolated_database(database) -> None:
    """Raise ``DefaultDBAccessError`` before a protected DB is ever opened."""
    normalized = _guarded_database_reference(database)
    if normalized is None:
        return
    parts = normalized.split(os.sep)
    # Case-insensitive on every platform: the Windows filesystem folds case,
    # and the guard's contract must not depend on where it runs.
    if any(part.lower() == _PROTECTED_DIR_NAME for part in parts[:-1]):
        raise DefaultDBAccessError(
            f'refusing to open the protected default database location {database!r}: tests '
            f'must never touch the real {os.path.join(_PROTECTED_DIR_NAME, "kernel.db")} layout. '
            'Use :memory: or a tmp_path database, e.g. monkeypatch.setenv("ROOSTER_TIMELINE_DB", '
            'str(tmp_path / "kernel.db")) + app.invocation.reset_isolated_db(), or '
            'create_app(str(tmp_path / "timeline.db")).')
    if parts[-1].lower() in _PROTECTED_DB_NAMES:
        raise DefaultDBAccessError(
            f'refusing to open the frozen sandbox database {database!r} '
            f'({os.path.basename(normalized)!r}): copy it to a temp path and point '
            'ROOSTER_TIMELINE_DB there instead; never open the initial-state DB in tests.')


def _guarded_connect(database, *args, **kwargs):
    _assert_isolated_database(database)
    return _REAL_SQLITE3_CONNECT(database, *args, **kwargs)


_guard_installed = False


def install_default_db_guard() -> None:
    """Wrap ``sqlite3.connect`` for this process (idempotent, worker-safe)."""
    global _guard_installed
    if not _guard_installed:
        sqlite3.connect = _guarded_connect
        _guard_installed = True


install_default_db_guard()


# ---------------------------------------------------------------------------
# Canonical shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    """Isolated invocation-surface database at ``tmp_path`` (never the default).

    Points ``ROOSTER_TIMELINE_DB`` at ``<tmp_path>/kernel.db``, resets the
    public invocation surface onto it, and closes the service on teardown.
    Yields the database path.
    """
    db_path = tmp_path / 'kernel.db'
    monkeypatch.setenv('ROOSTER_TIMELINE_DB', str(db_path))
    import app.invocation as invocation
    invocation.reset_isolated_db()
    try:
        yield db_path
    finally:
        invocation.close()


@pytest.fixture
def isolated_app(tmp_path):
    """FastAPI app bound to a ``tmp_path`` database (never the default).

    Yields an entered ``TestClient`` so ``app.state.timeline_service`` is
    bound for the duration of the test.
    """
    from fastapi.testclient import TestClient

    from app.main import create_app
    with TestClient(create_app(str(tmp_path / 'timeline.db'))) as client:
        yield client


def _activate_fast_physics_seam():
    """Install the shared fake-physics seam (evaluator doubles + Guard A).

    Both ``fast_ablation`` (function-scoped) and ``fast_ablation_module``
    (module-scoped) call this single helper so their patch lists and the
    fail-fast real-ODE guard can never drift apart. The caller owns the
    returned ``MonkeyPatch`` and must call ``undo()`` in teardown.
    """
    from pytest import MonkeyPatch

    from tests.helpers.fake_physics import activate_fake_physics
    seam_patch = MonkeyPatch()
    activate_fake_physics(seam_patch)
    return seam_patch


@pytest.fixture
def fast_ablation():
    """Deterministic fake Layer 1/2 physics for ablation mechanism tests.

    Replaces the harness seams (``rooster_eval.ablation.runner`` /
    ``...arms``) with the ms-level doubles from ``tests/helpers/fake_physics``
    (real geometric ``duty_overlap`` gate semantics) and installs the
    fail-fast ODE solver guard (Guard A): any accidental call into the real
    Layer 1 ODE solver raises a ``RuntimeError`` immediately. See
    ``tests/test_fake_physics_parity.py`` and ``tests/test_ode_solver_guard.py``.

    Uses a fixture-owned ``MonkeyPatch`` (not the test's ``monkeypatch``) so
    a test calling ``monkeypatch.undo()`` mid-test -- e.g. to restore the
    real provider after a flaky-provider segment -- never tears down the
    physics seam underneath the runner.
    """
    seam_patch = _activate_fast_physics_seam()
    try:
        yield
    finally:
        seam_patch.undo()


@pytest.fixture(scope='module')
def fast_ablation_module():
    """Module-scoped variant of ``fast_ablation`` for shared heavy fixtures.

    Uses the same patch list / helper as ``fast_ablation`` and owns an
    explicit ``pytest.MonkeyPatch`` torn down at module scope. Any module
    fixture that computes ablation data (e.g. a scenario bundle or panel
    payload) must depend on this fixture so the seam is active BEFORE the
    module fixture runs -- a function-scoped ``usefixtures('fast_ablation')``
    or fixture dependency cannot protect module-scoped setup.
    """
    seam_patch = _activate_fast_physics_seam()
    try:
        yield
    finally:
        seam_patch.undo()


# ---------------------------------------------------------------------------
# Guard B: ordinary (unmarked) tests must stay inside the fast-test budget
# ---------------------------------------------------------------------------

_DEFAULT_FAST_TEST_BUDGET_S = 15.0
_BUDGET_EXEMPT_MARKERS = ('slow', 'e2e_full', 'scientific')
_SETUP_SECONDS_KEY = pytest.StashKey()


def _fast_test_budget_seconds() -> float:
    """Per-test ``setup + call`` wall-clock budget (``ROOSTER_FAST_TEST_BUDGET_S``)."""
    raw = os.environ.get('ROOSTER_FAST_TEST_BUDGET_S')
    if raw is None or not raw.strip():
        return _DEFAULT_FAST_TEST_BUDGET_S
    try:
        budget = float(raw)
    except ValueError:
        return _DEFAULT_FAST_TEST_BUDGET_S
    return budget if budget > 0 else _DEFAULT_FAST_TEST_BUDGET_S


def _budget_exempt(item) -> bool:
    """Markers that explicitly opt a test out of the fast-test budget."""
    return any(item.get_closest_marker(marker) is not None
               for marker in _BUDGET_EXEMPT_MARKERS)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Fail unmarked tests whose ``setup + call`` exceeds the fast budget."""
    outcome = yield
    report = outcome.get_result()
    if call.when == 'setup':
        item.stash[_SETUP_SECONDS_KEY] = float(report.duration or 0.0)
        return
    if call.when != 'call' or _budget_exempt(item):
        return
    budget = _fast_test_budget_seconds()
    setup_seconds = item.stash.get(_SETUP_SECONDS_KEY, 0.0)
    elapsed = setup_seconds + float(report.duration or 0.0)
    if elapsed <= budget:
        return
    message = (
        f'Guard B: unmarked test {item.nodeid} took {elapsed:.2f}s setup+call '
        f'(budget {budget:g}s, override ROOSTER_FAST_TEST_BUDGET_S). '
        'This likely bypassed the fake_physics seam (use fast_ablation / '
        'fast_ablation_module), or the test must be explicitly marked '
        '@pytest.mark.slow / @pytest.mark.e2e_full / @pytest.mark.scientific.'
    )
    report.sections.append(('fast-test-budget', message))
    if report.outcome != 'failed':
        report.outcome = 'failed'
        report.longrepr = message
