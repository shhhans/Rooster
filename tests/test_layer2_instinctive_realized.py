from datetime import timedelta
import json
import random

import pytest

from app.contracts.time import dt
from app.evaluation import (FailureKind, compare_sleep_plans, evaluate_sleep_plan,
                            simulate_instinctive_schedule)
from tests.test_layer2_evaluation import T0, habit_snapshot, iso, night_blocks


@pytest.mark.parametrize('threshold', [15.0, 30.0])
def test_instinctive_habitual_schedule_is_feasible(threshold):
    snapshot = habit_snapshot()
    result = simulate_instinctive_schedule(snapshot, reference_time_utc=iso(T0),
                                           horizon_hours=48, sol_trigger_minutes=threshold)
    report = evaluate_sleep_plan(snapshot, result.sleep_blocks, reference_time_utc=iso(T0), horizon_hours=48)
    assert result.is_feasible and not result.re_failed and report.validity_gate.passed
    assert 1 <= len(result.sleep_blocks) <= 3
    assert max(block.planned_hours for block in report.per_block_diagnostics) >= 6
    assert all(block.passed for block in report.per_block_diagnostics)


def test_instinctive_threshold_sensitivity_on_late_habit():
    t0 = T0 + timedelta(hours=5)
    snapshot = habit_snapshot(t0=t0)
    snapshot['profile'].update(habit_bed_local='04:00', habit_wake_local='12:00')
    early = simulate_instinctive_schedule(snapshot, reference_time_utc=iso(t0),
                                          horizon_hours=48, sol_trigger_minutes=30)
    later = simulate_instinctive_schedule(snapshot, reference_time_utc=iso(t0),
                                          horizon_hours=48, sol_trigger_minutes=15)
    assert early.is_feasible and later.is_feasible
    assert dt(early.sleep_blocks[0]['start_utc']) < dt(later.sleep_blocks[0]['start_utc'])
    first = evaluate_sleep_plan(snapshot, early.sleep_blocks, reference_time_utc=iso(t0), horizon_hours=48)
    assert 15 < first.per_block_diagnostics[0].sol_minutes <= 30


def test_instinctive_uses_the_shared_eq3_search_window(monkeypatch):
    # The generator must resolve Eq 3 through the same shared window helper
    # as the gate (Issue #18): at least the 18 h floor, extended to the free
    # window when the opportunity outlives it.
    import app.evaluation.instinctive as instinctive_module
    from app.sleep_model.literature import spontaneous_sleep_duration_hours

    captured = []

    def capture(state, **kwargs):
        captured.append(kwargs['max_hours'])
        return spontaneous_sleep_duration_hours(state, **kwargs)

    monkeypatch.setattr(instinctive_module, 'spontaneous_sleep_duration_hours', capture)
    result = simulate_instinctive_schedule(habit_snapshot(), reference_time_utc=iso(T0),
                                           horizon_hours=48)
    assert captured
    assert all(value >= 18.0 for value in captured)
    # The free window of the uncluttered fixture runs to the 48 h horizon,
    # so each admitted onset searched max(18 h, horizon - onset).
    for block in result.sleep_blocks:
        window = 48.0 - (dt(block['start_utc']) - T0).total_seconds() / 3600.0
        assert max(18.0, window) in captured


def test_realized_view_preserves_default_and_propagates_unachieved_sleep():
    snapshot = habit_snapshot()
    blocks = night_blocks(count=1, duration=12)
    default = evaluate_sleep_plan(snapshot, blocks, reference_time_utc=iso(T0), horizon_hours=48)
    report = evaluate_sleep_plan(snapshot, blocks, reference_time_utc=iso(T0), horizon_hours=48,
                                 realized_sensitivity=True)
    assert report.recovery_curve == default.recovery_curve
    assert compare_sleep_plans(default, report).delta_w_eff == 0
    view = report.realized_sensitivity
    block = view.per_block_diagnostics[0]
    assert block.realized_sleep_hours == pytest.approx(max(0, min(
        block.planned_hours - block.sol_minutes / 60, block.spontaneous_duration_hours)))
    assert block.unachieved_hours == pytest.approx(block.planned_hours - block.realized_sleep_hours)
    assert dt(block.realized_end_utc) <= dt(block.realized_start_utc) + timedelta(hours=block.spontaneous_duration_hours, microseconds=1)
    assert view.waking_quality.non_duty_awake_hours > default.waking_quality.non_duty_awake_hours
    assert view.recovery_curve.d_instant_end > default.recovery_curve.d_instant_end
    assert view.recovery_curve.d_bar_end > default.recovery_curve.d_bar_end
    cutoff = T0 + timedelta(hours=29)
    planned_rt = next(s.rt_ms for s in default.waking_quality.awake_rt_samples if dt(s.start_utc) >= cutoff)
    realized_rt = next(s.rt_ms for s in view.waking_quality.awake_rt_samples if dt(s.start_utc) >= cutoff)
    assert realized_rt > planned_rt


def test_instinctive_reproducible_respects_constraints_and_integrates():
    busy = {'id': 'duty', 'kind': 'duty', 'start_utc': iso(T0 + timedelta(hours=20)),
            'end_utc': iso(T0 + timedelta(hours=25)), 'timezone': 'UTC'}
    snapshot = habit_snapshot(extra_events=[busy])
    def generate(seed=None, threshold=30):
        return simulate_instinctive_schedule(snapshot, reference_time_utc=iso(T0),
                                              horizon_hours=48, seed=seed,
                                              sol_trigger_minutes=threshold)
    a = generate()
    assert a == generate()
    state = random.getstate()
    assert generate(7) == generate(7)
    assert random.getstate() == state
    assert generate(7).sleep_blocks != generate(8).sleep_blocks
    stricter = generate(threshold=15)
    for result in (a, generate(7), generate(8)):
        for block in result.sleep_blocks:
            assert dt(block['end_utc']) <= dt(busy['start_utc']) or dt(block['start_utc']) >= dt(busy['end_utc'])
        report = evaluate_sleep_plan(snapshot, result.sleep_blocks, reference_time_utc=iso(T0), horizon_hours=48)
        candidate = evaluate_sleep_plan(snapshot, night_blocks(count=1), reference_time_utc=iso(T0), horizon_hours=48)
        comparison = compare_sleep_plans(report, candidate)
        assert comparison.delta_w_eff == pytest.approx(candidate.waking_quality.w_eff - report.waking_quality.w_eff)


def test_instinctive_full_duty_reports_failure():
    busy = {'id': 'duty', 'kind': 'duty', 'start_utc': iso(T0),
            'end_utc': iso(T0 + timedelta(hours=48)), 'timezone': 'UTC'}
    result = simulate_instinctive_schedule(habit_snapshot(extra_events=[busy]),
                                           reference_time_utc=iso(T0), horizon_hours=48)
    assert result.re_failed and not result.is_feasible
    assert result.sleep_blocks == []
    # Issue #18 vocabulary: the placement failure is a *kind*, never a reason
    # code; with no eligible onset the reason list stays empty.
    assert result.failure_kind is FailureKind.NO_VALID_SLEEP_PLACEMENT
    assert result.failure_reasons == []


def test_failure_kind_vocabulary_is_a_str_enum():
    # Both members, plain-string equality and JSON/dict serialization: the
    # kind travels as its value so rooster_eval can aggregate it directly.
    assert {kind.value for kind in FailureKind} == {'gate_failure', 'no_valid_sleep_placement'}
    assert FailureKind.GATE_FAILURE == 'gate_failure'
    assert FailureKind.NO_VALID_SLEEP_PLACEMENT == 'no_valid_sleep_placement'
    assert json.dumps(FailureKind.GATE_FAILURE) == '"gate_failure"'
    assert FailureKind('gate_failure') is FailureKind.GATE_FAILURE


def test_feasible_run_reports_no_failure_kind():
    result = simulate_instinctive_schedule(habit_snapshot(), reference_time_utc=iso(T0),
                                           horizon_hours=48)
    assert result.is_feasible and not result.re_failed
    assert result.failure_kind is None
    assert result.failure_reasons == []


@pytest.mark.parametrize('home,spans', [
    ('Asia/Hong_Kong', [(0, 9, 'duty'), (14, 19, 'commitment'), (22, 30, 'duty')]),
    ('Europe/London', [(8, 18, 'duty'), (19, 26, 'duty'), (28, 35, 'commitment')]),
    ('UTC', [(0, 7, 'commitment'), (8, 17, 'duty'), (18, 28, 'commitment'), (29, 40, 'duty')]),
])
def test_instinctive_constraint_boundaries(home, spans):
    events = [{'id': f'busy-{i}', 'kind': kind, 'locked': True, 'timezone': home,
               'start_utc': iso(T0 + timedelta(hours=start)),
               'end_utc': iso(T0 + timedelta(hours=end))}
              for i, (start, end, kind) in enumerate(spans)]
    snapshot = habit_snapshot(home=home, extra_events=events)
    if home == 'Asia/Hong_Kong':
        environment = next(event for event in snapshot['events'] if event['id'] == 'env-home')
        environment['end_utc'] = iso(T0 + timedelta(hours=20))
        snapshot['events'].append({'id': 'env-london', 'kind': 'environment', 'location': 'away',
                                   'timezone': 'Europe/London', 'availability': 'available',
                                   'confirmed': True, 'start_utc': iso(T0 + timedelta(hours=20)),
                                   'end_utc': iso(T0 + timedelta(hours=120))})
    result = simulate_instinctive_schedule(snapshot, reference_time_utc=iso(T0), horizon_hours=48)
    for block in result.sleep_blocks:
        start, end = dt(block['start_utc']), dt(block['end_utc'])
        assert T0 <= start < end <= T0 + timedelta(hours=48)
        assert all(end <= dt(event['start_utc']) or start >= dt(event['end_utc']) for event in events)
    report = evaluate_sleep_plan(snapshot, result.sleep_blocks, reference_time_utc=iso(T0), horizon_hours=48)
    assert report.validity_gate.criteria['hard_constraints']
    assert result.is_feasible == (bool(result.sleep_blocks) and report.validity_gate.passed)


def test_realized_no_sleep_and_subsequent_state():
    blocks = [
        {'id': 'too-early', 'start_utc': iso(T0 + timedelta(hours=1)),
         'end_utc': iso(T0 + timedelta(hours=1, minutes=1))},
        {'id': 'later', 'start_utc': iso(T0 + timedelta(hours=16)),
         'end_utc': iso(T0 + timedelta(hours=24))},
    ]
    report = evaluate_sleep_plan(habit_snapshot(), blocks, reference_time_utc=iso(T0),
                                 horizon_hours=48, realized_sensitivity=True)
    first, second = report.realized_sensitivity.per_block_diagnostics
    assert first.realized_sleep_hours == 0
    assert first.realized_start_utc is None
    assert second.realized_sleep_hours == pytest.approx(max(0, min(
        second.planned_hours - second.sol_minutes / 60, second.spontaneous_duration_hours)))
    assert report.realized_sensitivity.waking_quality.non_duty_awake_hours > report.waking_quality.non_duty_awake_hours


def test_realized_normal_night_deducts_sol_once():
    report = evaluate_sleep_plan(habit_snapshot(), night_blocks(count=1), reference_time_utc=iso(T0),
                                 horizon_hours=48, realized_sensitivity=True)
    block = report.realized_sensitivity.per_block_diagnostics[0]
    assert block.sol_minutes < 15
    assert block.realized_sleep_hours == pytest.approx(8 - block.sol_minutes / 60)
    assert block.unachieved_hours == pytest.approx(block.sol_minutes / 60)
