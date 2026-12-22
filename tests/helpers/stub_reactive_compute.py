"""Reactive-review compute stub: decouple month-long rule tests from ODE (#36 A3).

``stub_reactive_compute`` replaces ONLY the ``app.planning.reactive_review.compute``
entry point (the module-level Layer 1 physiological computation behind
``review()``) with a minimal, structurally complete model dict. Everything
else stays REAL:

- ``check_plan`` (hard rule engine, including the asserted ``hard_overlap``),
  ``check_sleep_feasibility`` / ``assess_soft_feasibility`` /
  ``hard_overlap`` pressure and soft-feasibility rules;
- ``check_sleep_deficit`` and the descriptive ``measure`` pipeline.

The stub mirrors the real ``app.sleep_model.api.compute`` return contract
with cheap deterministic constants: real ``configuration()``, constant
``initial_state.S`` inside ``[0, 1]``, snapshot-derived ``actual_sleep``,
and a constant minute-grid ``trace`` carrying every field downstream
consumers read (``S`` / ``C`` / ``inertia`` for burden, ``x`` / ``xc`` for
phase offsets, ``light_source`` for the metrics pipeline).
"""
from copy import deepcopy
from datetime import timedelta

from app.contracts.time import dt, stamp
from app.sleep_model.contracts import VERSION as MODEL_VERSION
from app.sleep_model.contracts import physiological_configuration

STUB_MODEL_VERSION = MODEL_VERSION

#: Constant oscillator/pressure stand-ins. ``S`` must stay inside [0, 1]
#: (validated by ``check_sleep_feasibility``); 0.5 is a neutral mid-range.
CONSTANT_S = 0.5
CONSTANT_C = 0.5
CONSTANT_INERTIA = 0.0
TRACE_STEP_MINUTES = 15


def stub_model(snapshot, sleep_blocks=None, *, start_utc=None, end_utc=None,
               melatonin_doses=None, **_kwargs):
    """Minimal ``api.compute``-shaped model dict (no ODE, deterministic)."""
    start = dt(start_utc) if start_utc else dt(snapshot['now_utc'])
    end = dt(end_utc) if end_utc else start + timedelta(days=30)
    config = physiological_configuration()
    events = list(snapshot.get('events') or [])
    actual_sleep = [event for event in events if event.get('kind') == 'sleep_actual']
    trace = []
    cursor = start
    while cursor <= end:
        trace.append({'time_utc': stamp(cursor), 'S': CONSTANT_S, 'C': CONSTANT_C,
                      'inertia': CONSTANT_INERTIA, 'asleep': False, 'x': 0.0, 'xc': 0.0,
                      'light_source': 'assumed'})
        cursor += timedelta(minutes=TRACE_STEP_MINUTES)
    return {
        'model_version': STUB_MODEL_VERSION, 'status': 'complete',
        'validity': {'status': 'complete', 'prior_converged': True, 'partial_reasons': []},
        'normalized': {'snapshot': deepcopy(snapshot),
                       'sleep_blocks': deepcopy(list(sleep_blocks or []))},
        'actual_sleep': deepcopy(actual_sleep),
        'effective_sleep': deepcopy(list(sleep_blocks or [])),
        'predicted_sleep': deepcopy(list(sleep_blocks or [])),
        'trace': trace, 'full_trace': trace,
        'initial_state': {'S': CONSTANT_S}, 'final_state': {'S': CONSTANT_S},
        'assumptions': ['reactive-review compute stubbed by tests/helpers/stub_reactive_compute '
                        '(#36): rule engines run real, physiological evaluation is constant'],
        'provenance': {'model_version': STUB_MODEL_VERSION, 'configuration': config,
                       'physiology_kernel': 'stub-constant-model (#36 mechanism tests)'},
    }


def activate_stub_reactive_compute(monkeypatch):
    """Point ``reactive_review.compute`` at the stub for one test.

    Only the compute entry is replaced; ``review()`` and ``check_plan()``
    keep their real implementations.
    """
    import app.planning.reactive_review as reactive_review_module
    monkeypatch.setattr(reactive_review_module, 'compute', stub_model)
