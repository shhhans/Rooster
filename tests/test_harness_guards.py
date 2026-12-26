"""Self-tests for the two ``tests/conftest.py`` mechanical hard guards.

- Guard A: while ``fast_ablation`` / ``fast_ablation_module`` is active, any
  accidental entry into the real Layer 1 ODE integration kernel raises a
  ``RuntimeError`` (``ODESolverGuardError``) immediately.
- Guard B: an unmarked ordinary test whose ``setup + call`` exceeds the fast
  budget fails with an actionable hint, while ``slow`` / ``e2e_full`` /
  ``scientific`` marked tests are exempt.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_fast_ablation_module_installs_runtime_error_ode_guard(fast_ablation_module):
    from app.sleep_model.circadian import integrate as real_circadian_integrate
    from app.sleep_model.contracts import configuration
    from tests.helpers.fake_physics import ODESolverGuardError

    assert issubclass(ODESolverGuardError, RuntimeError)
    with pytest.raises(RuntimeError, match='fake_physics/fast_ablation is active'):
        real_circadian_integrate((0.0, 0.0, 0.4), 0.1, 100.0, configuration())


def test_fast_test_budget_is_configurable(monkeypatch):
    from tests.conftest import _fast_test_budget_seconds
    monkeypatch.delenv('ROOSTER_FAST_TEST_BUDGET_S', raising=False)
    assert _fast_test_budget_seconds() == 15.0
    monkeypatch.setenv('ROOSTER_FAST_TEST_BUDGET_S', '2.5')
    assert _fast_test_budget_seconds() == 2.5
    monkeypatch.setenv('ROOSTER_FAST_TEST_BUDGET_S', 'not-a-number')
    assert _fast_test_budget_seconds() == 15.0


def test_guard_b_fails_unmarked_slow_test_and_exempts_marked(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    (tmp_path / 'test_unmarked_budget.py').write_text(
        'import time\n\n\ndef test_unmarked_slow():\n    time.sleep(0.05)\n',
        encoding='utf-8')
    (tmp_path / 'test_marked_budget.py').write_text(
        'import time\nimport pytest\n\n\n'
        '@pytest.mark.slow\ndef test_marked_slow():\n    time.sleep(0.05)\n\n\n'
        '@pytest.mark.e2e_full\ndef test_marked_e2e_full():\n    time.sleep(0.05)\n\n\n'
        '@pytest.mark.scientific\ndef test_marked_scientific():\n    time.sleep(0.05)\n',
        encoding='utf-8')
    env = dict(os.environ)
    env['ROOSTER_FAST_TEST_BUDGET_S'] = '0.01'
    env['ROOSTER_IMPORT_PATH'] = 'app.invocation'
    env['ROOSTER_RESET_FN'] = 'app.invocation.reset_isolated_db'
    env['PYTHONPATH'] = os.pathsep.join(
        filter(None, [str(repo_root), env.get('PYTHONPATH', '')]))
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', str(tmp_path), '-p', 'tests.conftest',
         '-p', 'no:cacheprovider', '-q', '--tb=short'],
        cwd=str(repo_root), env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 1, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert 'Guard B' in output
    assert 'test_unmarked_slow' in output
    assert '1 failed, 3 passed' in output
