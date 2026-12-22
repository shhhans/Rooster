"""Self-test for the default-DB guard installed by ``tests/conftest.py``.

The guard must reject, BEFORE any SQLite connection or file is created:

- the repo default ``.timeline_kens/kernel.db`` layout (absolute, relative,
  ``<cwd>``-relative, case/separator variants, and ``file:`` URI forms);
- the frozen sandbox initial-state database ``evaluation-initial-2026-11.db``
  at any location;

and must keep isolated databases (pytest ``tmp_path``, ``:memory:``, empty
temporary databases) fully usable.
"""
import os
import sqlite3
from pathlib import Path

import pytest

from tests.conftest import (DefaultDBAccessError, _REAL_SQLITE3_CONNECT, _guarded_connect,
                            install_default_db_guard)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _attempt(database):
    """Call the guarded connect in a fresh connection object we close at once."""
    connection = sqlite3.connect(database)
    try:
        connection.execute('SELECT 1')
    finally:
        connection.close()


def test_guard_is_installed_by_conftest_import():
    """Importing the test conftest wraps sqlite3.connect process-wide."""
    install_default_db_guard()                      # idempotent
    assert sqlite3.connect is not _REAL_SQLITE3_CONNECT
    assert sqlite3.connect is _guarded_connect


def test_default_kernel_db_layout_is_rejected_before_creation(tmp_path, monkeypatch):
    """Connecting <cwd>/.timeline_kens/kernel.db (and the repo's own) fails pre-connect."""
    protected_repo_path = REPO_ROOT / '.timeline_kens' / 'kernel.db'
    existed_before = protected_repo_path.exists()

    # 1. the repo's own default location, absolute
    with pytest.raises(DefaultDBAccessError, match='default database location'):
        _attempt(str(protected_repo_path))
    # nothing was created or opened: the guard fires before sqlite does any IO
    assert protected_repo_path.exists() is existed_before

    # 2. a cwd-relative default layout (simulated in tmp, still rejected)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(DefaultDBAccessError, match='default database location'):
        _attempt(os.path.join('.timeline_kens', 'kernel.db'))
    with pytest.raises(DefaultDBAccessError, match='default database location'):
        _attempt(str(tmp_path / '.timeline_kens' / 'kernel.db'))
    # the simulated directory itself was never created
    assert not (tmp_path / '.timeline_kens').exists()

    # 3. case and separator variants (Windows path normalization contract)
    with pytest.raises(DefaultDBAccessError):
        _attempt(str(tmp_path / '.TIMELINE_KENS' / 'KERNEL.DB'))
    with pytest.raises(DefaultDBAccessError):
        _attempt(str(tmp_path / 'sub' / '..' / '.timeline_kens' / 'kernel.db'))

    # 4. file: URI form pointing at the default layout
    with pytest.raises(DefaultDBAccessError):
        _attempt('file:' + str(tmp_path / '.timeline_kens' / 'kernel.db'))


@pytest.mark.parametrize('location', [
    '2026-11/sandbox/evaluation-initial-2026-11.db',
    'evaluation-initial-2026-11.db',
])
def test_frozen_sandbox_initial_db_is_rejected(tmp_path, location):
    with pytest.raises(DefaultDBAccessError, match='frozen sandbox database'):
        _attempt(str(tmp_path / location))


def test_isolated_databases_still_connect(tmp_path):
    """tmp_path / memory / empty-string databases remain fully usable."""
    db_path = tmp_path / 'kernel.db'
    connection = sqlite3.connect(str(db_path))
    try:
        connection.execute('CREATE TABLE t (x INTEGER)')
        connection.execute('INSERT INTO t VALUES (1)')
        connection.commit()
    finally:
        connection.close()
    assert db_path.exists() and db_path.stat().st_size > 0
    connection = sqlite3.connect(':memory:')
    try:
        assert connection.execute('SELECT 1').fetchone()[0] == 1
    finally:
        connection.close()
    connection = sqlite3.connect('')
    try:
        assert connection.execute('SELECT 42').fetchone()[0] == 42
    finally:
        connection.close()


def test_guard_wraps_connect_without_altering_success_path(tmp_path):
    """The wrapper forwards arguments verbatim for isolated databases."""
    db_path = tmp_path / 'args.db'
    connection = sqlite3.connect(str(db_path), timeout=5.0, check_same_thread=False,
                                 isolation_level=None)
    try:
        connection.execute('CREATE TABLE t (x)')
    finally:
        connection.close()
    assert db_path.exists()


def test_event_store_service_defaults_are_caught_not_opened(monkeypatch, tmp_path):
    """A TimelineService without an explicit isolated path trips the guard."""
    from app.services.timeline_service import TimelineService
    monkeypatch.delenv('ROOSTER_TIMELINE_DB', raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(DefaultDBAccessError):
        TimelineService()
    # default_db_path() may create the (gitignored) layout directory before the
    # guarded connect runs, but no database file is ever created or opened.
    assert (tmp_path / '.timeline_kens').is_dir()
    assert not (tmp_path / '.timeline_kens' / 'kernel.db').exists()
    assert not (REPO_ROOT / '.timeline_kens' / 'kernel.db').exists()


def test_direct_guard_reference_function_forms():
    from tests.conftest import _guarded_database_reference as normalize
    assert normalize(':memory:') is None
    assert normalize('file::memory:') is None
    assert normalize('file::memory:?cache=shared') is None
    assert normalize('') is None
    assert normalize(12345) is None
    assert normalize(b'tmp.db') == os.path.normcase(os.path.abspath('tmp.db'))
