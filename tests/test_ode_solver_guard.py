"""Self-test for the fail-fast ODE solver guard (``tests/helpers/fake_physics``).

While ``fast_ablation`` (fake physics) is active, ANY call into the real
Layer 1/2 ODE solver entries must raise immediately -- a mechanism test that
accidentally bypasses the deterministic doubles fails loudly at the call
site instead of silently running real physics.

Proven both directly (the real ``circadian.integrate`` entry) and through
the public facade (``app.evaluation.evaluate_sleep_plan``), plus the guard's
scope: without ``fast_ablation`` the real solver stays callable.
"""
import pytest

from app.sleep_model.circadian import integrate as real_circadian_integrate
from app.sleep_model.contracts import configuration

from tests.helpers.fake_physics import ODESolverGuardError

_SOLVER_CONFIG = configuration()


def test_real_solver_works_without_fast_ablation():
    """Scope check: the guard is bound to the fake-physics fixture, not global."""
    state, _ = real_circadian_integrate((0.0, 0.0, 0.4), 0.1, 100.0, _SOLVER_CONFIG)
    assert len(state) == 3                          # real scipy integration runs


def test_direct_solver_entry_raises_under_fast_ablation(fast_ablation):
    with pytest.raises(ODESolverGuardError, match='fake_physics/fast_ablation is active'):
        real_circadian_integrate((0.0, 0.0, 0.4), 0.1, 100.0, _SOLVER_CONFIG)


@pytest.mark.parametrize('module_name', [
    'app.sleep_model.circadian',
    'app.sleep_model.entrainment',
    'app.sleep_model.literature',
    'app.sleep_model.melatonin',
])
def test_every_layer1_solver_entry_is_guarded(module_name, fast_ablation):
    """Each ODE module's ``solve_ivp`` binding is the fail-fast guard under fake physics."""
    import importlib
    from tests.helpers.fake_physics import _raise_ode_guard
    module = importlib.import_module(module_name)
    assert module.solve_ivp is _raise_ode_guard


def test_real_evaluate_sleep_plan_bypass_raises_under_fast_ablation(fast_ablation):
    """End-to-end bypass proof: calling the REAL facade with fake physics active
    hits the guard at the first solver entry instead of running the ODE."""
    from app.evaluation import evaluate_sleep_plan as real_evaluate_sleep_plan

    from tests.helpers.scenario_fixtures import load_scenario_fixture, planner_view
    snapshot = planner_view(load_scenario_fixture('steady_day'))
    blocks = [{'id': 'b1', 'start_utc': '2026-06-01T09:00:00Z',
               'end_utc': '2026-06-01T12:00:00Z'}]
    with pytest.raises(ODESolverGuardError, match='fake_physics/fast_ablation is active'):
        real_evaluate_sleep_plan(snapshot, blocks, reference_time_utc=snapshot['now_utc'],
                                 horizon_hours=24.0)


def test_fake_seam_itself_never_touches_the_guard(fast_ablation):
    """The doubles run clean under their own guard (no false positives)."""
    from tests.helpers.fake_physics import (fake_evaluate_sleep_plan,
                                            fake_simulate_instinctive_schedule)
    from tests.helpers.scenario_fixtures import load_scenario_fixture, planner_view
    snapshot = planner_view(load_scenario_fixture('steady_day'))
    simulation = fake_simulate_instinctive_schedule(snapshot, reference_time_utc=snapshot['now_utc'],
                                                    horizon_hours=24.0)
    report = fake_evaluate_sleep_plan(snapshot, simulation.sleep_blocks,
                                      reference_time_utc=snapshot['now_utc'],
                                      horizon_hours=24.0)
    assert report.validity_gate.passed
