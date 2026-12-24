"""Layer 2 core evaluator: behavioral contract tests (Issue #10, Route 2 1A).

Everything is tested strictly through the public facade
(``evaluate_sleep_plan`` / ``compare_sleep_plans``) -- never private helpers.
The fixtures replay documented Layer 1 conventions: observed nights are
reported as ``sleep_actual`` episodes, and the Layer 2 replay anchors the
UMP kernel (``MODE_BPRIME``) on the profile's habit-cycle fixed point.

The calibrated 16w/8s habitual schedule passes the validity gate.
"""
from datetime import datetime, timedelta, timezone
import math

import pytest

from app.contracts.time import dt
from app.evaluation import (D0, D_4H, EQ17_ROUNDING_TOLERANCE_HOURS, PVT_IMPAIRMENT_RT_MS, RT_RESTED_MS,
                            compare_sleep_plans, evaluate_sleep_plan)
from app.sleep_model.literature import (D_SLEEP_ASYMPTOTE_BPRIME, D_MEAN_HABITUAL_BPRIME,
                                        HABITUAL_SLEEP_HOURS, HABITUAL_WAKE_HOURS,
                                        HARMONIC_AMPLITUDES, MODE_BPRIME,
                                        UMP_PARAMETERS, advance_ump, initial_ump_state)

UTC = timezone.utc


def iso(value):
    return value.isoformat().replace('+00:00', 'Z')


T0 = datetime(2027, 4, 6, 7, 0, tzinfo=UTC)
HORIZON = 120.0


def habit_snapshot(*, t0=T0, horizon=HORIZON, nights=5, revision=1, extra_events=(),
                   home='UTC'):
    """Habitual 23:00-07:00 sleeper whose observed nights reach t0 exactly."""
    events = [{'id': f'sleep-{i}', 'kind': 'sleep_actual',
               'source': 'synthetic_observation',
               'start_utc': iso(t0 - timedelta(hours=8 + 24 * i)),
               'end_utc': iso(t0 - timedelta(hours=24 * i)), 'timezone': home}
              for i in range(nights)]
    events.append({'id': 'env-home', 'kind': 'environment', 'location': 'home',
                   'timezone': home, 'availability': 'available', 'confirmed': True,
                   'start_utc': iso(t0 - timedelta(days=6)),
                   'end_utc': iso(t0 + timedelta(hours=horizon))})
    events.extend(extra_events)
    return {'snapshot_id': 'layer2-fixture', 'revision': revision,
            'now_utc': iso(t0), 'horizon_end_utc': iso(t0 + timedelta(hours=horizon)),
            'profile': {'home_timezone': home, 'habit_bed_local': '23:00',
                        'habit_wake_local': '07:00', 'sleep_need_hours': 8},
            'initial_state': {}, 'events': events}


def night_blocks(t0=T0, count=5, start_hour=16.0, duration=8.0):
    """Candidate habitual nights 23:00-07:00 home-local (t0 + 16 h onward)."""
    return [{'id': f'night-{i}', 'start_utc': iso(t0 + timedelta(hours=start_hour + 24 * i)),
             'end_utc': iso(t0 + timedelta(hours=start_hour + duration + 24 * i)),
             'role': 'main', 'timezone': 'UTC'} for i in range(count)]


def failure_codes(report):
    return sorted({reason.code for reason in report.validity_gate.failure_reasons})


def converged_cycle_state(wake_hours=HABITUAL_WAKE_HOURS, sleep_hours=HABITUAL_SLEEP_HOURS,
                          cycles=600):
    state = initial_ump_state()
    for _ in range(cycles):
        state = advance_ump(state, wake_hours, asleep=False, mode=MODE_BPRIME)
        state = advance_ump(state, sleep_hours, asleep=True, mode=MODE_BPRIME)
    return state


def exact_cycle_mean(state, wake_hours=HABITUAL_WAKE_HOURS, sleep_hours=HABITUAL_SLEEP_HOURS):
    """Closed-form 24 h mean of d over one cycle from ``state`` (Eq S5 integrals)."""
    tau = UMP_PARAMETERS['tau_la']
    d_wake_start = state[1]
    d_bed = advance_ump(state, wake_hours, asleep=False, mode=MODE_BPRIME)[1]
    wake_integral = wake_hours - (1.0 - d_wake_start) * tau * (1.0 - math.exp(-wake_hours / tau))
    sleep_integral = (sleep_hours * D_SLEEP_ASYMPTOTE_BPRIME
                      + (d_bed - D_SLEEP_ASYMPTOTE_BPRIME) * tau * (1.0 - math.exp(-sleep_hours / tau)))
    return (wake_integral + sleep_integral) / 24.0


# ---------------------------------------------------------------------------
# 1. Perfect Habitual Schedule invariance
# ---------------------------------------------------------------------------

def test_habitual_schedule_invariance():
    report = evaluate_sleep_plan(habit_snapshot(), night_blocks(),
                                 reference_time_utc=iso(T0), horizon_hours=HORIZON)
    curve = report.recovery_curve
    # The exact 16w/8s plan-B' cycle averages to its calibrated mean on every causal 24 h
    # window: D_bar is zero to float precision, hence ReserveScore == 100.
    assert max(abs(value) for value in curve.d_bar) < 1e-12
    assert curve.d_bar_end == pytest.approx(0.0, abs=1e-12)
    for score in curve.reserve_score:
        assert score == 100.0
    # Waking quality: a well-rested habitual day never crosses 340 ms.
    quality = report.waking_quality
    assert quality.supra_exceedance_hours == 0.0
    assert quality.supra_auc_ms_hours == 0.0
    assert quality.pvt_max_rt_ms < PVT_IMPAIRMENT_RT_MS
    assert quality.pvt_mean_rt_ms == pytest.approx(RT_RESTED_MS, abs=5.0)
    assert quality.local_daytime_coverage_fraction == pytest.approx(1.0)
    assert quality.habit_deviation_hours == pytest.approx(0.0)
    assert quality.non_duty_awake_hours == pytest.approx(5 * 16.0)
    # Internal-phase alignment: no travel, no shift, CPD ~ 0.
    assert report.circadian_alignment.max_cpd_hours < 1e-3
    assert report.validity_gate.passed is True
    assert report.validity_gate.criteria['hard_constraints'] is True
    block = report.per_block_diagnostics[0]
    assert block.sol_minutes < 15.0 and block.sol_optimal is True
    assert block.inertia_buffer_ok is True
    assert block.cliff_margin_hours > 0
    assert block.sleep_efficiency >= 0.85


def test_monophasic_eight_hour_night_passes_eq17():
    report = evaluate_sleep_plan(habit_snapshot(), night_blocks(),
                                 reference_time_utc=iso(T0), horizon_hours=HORIZON)
    assert report.validity_gate.passed is True
    block = report.per_block_diagnostics[0]
    assert block.spontaneous_duration_hours == pytest.approx(7.990, abs=0.005)
    # SOL is deducted at most once: realized == min(planned - SOL, natural).
    realized = max(0.0, min(block.planned_hours - block.sol_minutes / 60.0,
                            block.spontaneous_duration_hours))
    assert block.realized_sleep_hours == pytest.approx(realized, abs=1e-9)


# ---------------------------------------------------------------------------
# 2. Strict causality and the zero-jump junction at t0
# ---------------------------------------------------------------------------

def test_causal_junction_and_future_isolation():
    habit = evaluate_sleep_plan(habit_snapshot(), night_blocks(),
                                reference_time_utc=iso(T0), horizon_hours=HORIZON)
    deferred_blocks = [dict(night_blocks()[0], id='night-0-deferred',
                            start_utc=iso(T0 + timedelta(hours=19)),
                            end_utc=iso(T0 + timedelta(hours=27)))] + night_blocks()[1:]
    deferred = evaluate_sleep_plan(habit_snapshot(), deferred_blocks,
                                   reference_time_utc=iso(T0), horizon_hours=HORIZON)
    empty = evaluate_sleep_plan(habit_snapshot(), [],
                                reference_time_utc=iso(T0), horizon_hours=HORIZON)

    habit_curve = habit.recovery_curve
    deferred_curve = deferred.recovery_curve
    empty_curve = empty.recovery_curve
    t0_index = habit_curve.times_utc.index(iso(T0))
    first_difference = next(index for index, (a, b)
                            in enumerate(zip(habit_curve.d_bar, deferred_curve.d_bar))
                            if a != b)

    # The junction at t0 carries zero jump across forks, and every grid
    # point at or before the first differing input is bit-identical.
    assert habit_curve.d_bar[t0_index] == deferred_curve.d_bar[t0_index]
    assert abs(habit_curve.d_bar[t0_index]) < 1e-12
    assert habit_curve.d_bar[:first_difference] == deferred_curve.d_bar[:first_difference]
    # The first differing grid point is the first lattice instant whose
    # causal window contains the deferred block's onset (t0 + 16 h).
    assert dt(habit_curve.times_utc[first_difference]) == T0 + timedelta(hours=16.25)
    # Modifying the whole future plan never touches any t <= t0.
    assert habit_curve.d_bar[:t0_index + 1] == empty_curve.d_bar[:t0_index + 1]
    assert habit_curve.times_utc[:t0_index + 1] == empty_curve.times_utc[:t0_index + 1]
    # Forward of the fork the curves genuinely diverge.
    assert habit_curve.d_bar[first_difference] != deferred_curve.d_bar[first_difference]
    assert max(abs(a - b) for a, b in zip(habit_curve.d_bar[t0_index + 1:],
                                          deferred_curve.d_bar[t0_index + 1:])) > 1e-6


# ---------------------------------------------------------------------------
# 3. Timezone invariance: HKG -> LHR (-8 h)
# ---------------------------------------------------------------------------

def test_transmeridian_hkg_lhr_smoothness():
    t0 = datetime(2027, 1, 14, 12, 0, tzinfo=UTC)   # 20:00 HKG
    horizon = 120.0
    departure = datetime(2027, 1, 14, 15, 55, tzinfo=UTC)  # 23:55 HKG
    arrival = datetime(2027, 1, 15, 6, 10, tzinfo=UTC)     # 06:10 LHR (winter, -8 h)
    events = [{'id': f'sleep-{i}', 'kind': 'sleep_actual', 'source': 'synthetic_observation',
               'start_utc': iso(t0 - timedelta(hours=24 * i - 16)),
               'end_utc': iso(t0 - timedelta(hours=24 * i - 24)),
               'timezone': 'Asia/Hong_Kong'} for i in range(5, 0, -1)]
    events += [
        {'id': 'env-hkg', 'kind': 'environment', 'location': 'home',
         'timezone': 'Asia/Hong_Kong', 'availability': 'available', 'confirmed': True,
         'start_utc': iso(datetime(2027, 1, 8, tzinfo=UTC)), 'end_utc': iso(departure)},
        {'id': 'flight-1', 'kind': 'flight', 'start_utc': iso(departure),
         'end_utc': iso(arrival), 'timezone': 'Asia/Hong_Kong',
         'origin_tz': 'Asia/Hong_Kong', 'destination_tz': 'Europe/London'},
        {'id': 'env-lhr', 'kind': 'environment', 'location': 'hotel',
         'timezone': 'Europe/London', 'availability': 'available', 'confirmed': True,
         'start_utc': iso(arrival), 'end_utc': iso(t0 + timedelta(hours=horizon))},
    ]
    snapshot = {'snapshot_id': 'transmeridian', 'revision': 1, 'now_utc': iso(t0),
                'horizon_end_utc': iso(t0 + timedelta(hours=horizon)),
                'profile': {'home_timezone': 'Asia/Hong_Kong', 'habit_bed_local': '23:00',
                            'habit_wake_local': '07:00', 'sleep_need_hours': 8},
                'initial_state': {}, 'events': events}
    blocks = [{'id': f'lhr-night-{i}',
               'start_utc': iso(datetime(2027, 1, 15 + i, 22, 0, tzinfo=UTC)),
               'end_utc': iso(datetime(2027, 1, 16 + i, 6, 0, tzinfo=UTC)),
               'role': 'main', 'timezone': 'Europe/London'} for i in range(4)]
    report = evaluate_sleep_plan(snapshot, blocks, reference_time_utc=iso(t0),
                                 horizon_hours=horizon)
    curve = report.recovery_curve
    # Smooth recovery curve: no wall-clock discontinuity across the -8 h
    # timezone switch (d evolves through the sleep mask only).
    jumps = [abs(curve.d_bar[i + 1] - curve.d_bar[i]) for i in range(len(curve.d_bar) - 1)]
    assert max(jumps) < 0.02
    assert all(math.isfinite(value) for value in curve.d_bar)
    # Internal-phase CPD: finite, no small-denominator blowup, and it
    # captures both the displacement from the entrained reference and the
    # day-to-day re-entrainment jumps.
    alignment = report.circadian_alignment
    assert len(alignment.days) == 5
    assert all(math.isfinite(day.cpd_hours) for day in alignment.days)
    assert all(math.isfinite(day.x_hours) and math.isfinite(day.y_hours)
               for day in alignment.days)
    assert alignment.max_cpd_hours > 0.5
    displacements = [day.x_hours for day in alignment.days]
    assert max(abs(value) for value in displacements) > 1.0
    # Waking RT stays finite everywhere in M.
    assert all(math.isfinite(sample.rt_ms) for sample in
               report.waking_quality.awake_rt_samples)
    assert report.waking_quality.supra_exceedance_hours > 0.0


# ---------------------------------------------------------------------------
# 4. Anti-gaming properties
# ---------------------------------------------------------------------------

def test_staying_awake_past_340ms_contributes_zero_to_w_eff():
    """Extending the horizon through hours whose RT is above the 340 ms
    (0.06% BAC) threshold must add exactly zero to W_eff: the clip floors
    the contribution, so severe fatigue cannot be traded for hours."""
    awake120 = evaluate_sleep_plan(habit_snapshot(), [], reference_time_utc=iso(T0),
                                   horizon_hours=120.0)
    awake72 = evaluate_sleep_plan(habit_snapshot(), [], reference_time_utc=iso(T0),
                                  horizon_hours=72.0)
    assert awake120.waking_quality.supra_exceedance_hours > 24.0
    assert awake72.waking_quality.supra_exceedance_hours > 0.0
    assert awake120.waking_quality.w_eff == pytest.approx(
        awake72.waking_quality.w_eff, abs=1e-9)
    # The added window is entirely supra-threshold: exceedance grows by the
    # full 48 h and the supra-threshold AUC grows too, but the display
    # wrapper is floored -- severe fatigue cannot be traded for hours.
    assert awake120.waking_quality.supra_exceedance_hours \
        - awake72.waking_quality.supra_exceedance_hours == pytest.approx(48.0, abs=0.25)
    assert awake120.waking_quality.supra_auc_ms_hours > awake72.waking_quality.supra_auc_ms_hours


def test_excessive_daytime_sleeping_reduces_w_eff_and_fails_gate():
    habit = evaluate_sleep_plan(habit_snapshot(), night_blocks(),
                                reference_time_utc=iso(T0), horizon_hours=HORIZON)
    day_sleep = [{'id': f'day-{i}', 'start_utc': iso(T0 + timedelta(hours=3 + 24 * i)),
                  'end_utc': iso(T0 + timedelta(hours=7 + 24 * i)), 'role': 'main',
                  'timezone': 'UTC'} for i in range(5)]
    report = evaluate_sleep_plan(habit_snapshot(), day_sleep,
                                 reference_time_utc=iso(T0), horizon_hours=HORIZON)
    # Sleeping away the local daytime window cuts the weighted waking
    # quality even though raw awake hours may be comparable.
    assert report.waking_quality.w_eff < habit.waking_quality.w_eff
    assert report.waking_quality.local_daytime_coverage_fraction \
        < habit.waking_quality.local_daytime_coverage_fraction
    # Eq 17 still rejects the plan, while sleep efficiency is a pure
    # diagnostic (single-track gate no longer hard-rejects on SE >= 85%).
    assert report.validity_gate.passed is False
    assert 'eq17_planned_exceeds_spontaneous' in failure_codes(report)
    assert 'sleep_efficiency_below_85' not in failure_codes(report)
    assert report.validity_gate.criteria['main_sleep_sleep_efficiency'] is True
    # The first afternoon block (least accumulated wake) cannot be filled by
    # natural sleep; later blocks accumulate debt and may fill themselves.
    assert report.per_block_diagnostics[0].unfilled_plan_hours > 0.0


# ---------------------------------------------------------------------------
# 5. Validity Gate boundaries
# ---------------------------------------------------------------------------

def test_hard_overlap_with_duty_fails():
    duty = {'id': 'duty-1', 'kind': 'duty', 'start_utc': iso(T0 + timedelta(hours=16)),
            'end_utc': iso(T0 + timedelta(hours=24)), 'timezone': 'UTC'}
    report = evaluate_sleep_plan(habit_snapshot(extra_events=[duty]), night_blocks(count=1),
                                 reference_time_utc=iso(T0), horizon_hours=48.0)
    assert report.validity_gate.criteria['hard_constraints'] is False
    assert report.validity_gate.passed is False
    assert 'duty_overlap' in failure_codes(report)


def test_hard_overlap_with_fixed_commitment_fails():
    fixed = {'id': 'c1', 'kind': 'commitment', 'locked': True,
             'start_utc': iso(T0 + timedelta(hours=16)),
             'end_utc': iso(T0 + timedelta(hours=24)), 'timezone': 'UTC'}
    report = evaluate_sleep_plan(habit_snapshot(extra_events=[fixed]), night_blocks(count=1),
                                 reference_time_utc=iso(T0), horizon_hours=48.0)
    assert report.validity_gate.criteria['hard_constraints'] is False
    assert 'fixed_commitment_overlap' in failure_codes(report)


def test_hard_overlap_with_commute_fails_and_commute_excluded_from_M():
    commute = {'id': 'commute-1', 'kind': 'commute',
               'start_utc': iso(T0 + timedelta(hours=16)),
               'end_utc': iso(T0 + timedelta(hours=24)), 'timezone': 'UTC'}
    overlap_report = evaluate_sleep_plan(
        habit_snapshot(extra_events=[commute]), night_blocks(count=1),
        reference_time_utc=iso(T0), horizon_hours=48.0)
    assert overlap_report.validity_gate.criteria['hard_constraints'] is False
    assert 'duty_overlap' in failure_codes(overlap_report)

    day_commute = {'id': 'commute-day', 'kind': 'commute',
                   'start_utc': iso(T0 + timedelta(hours=1)),
                   'end_utc': iso(T0 + timedelta(hours=3)),
                   'timezone': 'UTC'}
    without = evaluate_sleep_plan(habit_snapshot(), [], reference_time_utc=iso(T0),
                                  horizon_hours=48.0)
    with_commute = evaluate_sleep_plan(habit_snapshot(extra_events=[day_commute]), [],
                                       reference_time_utc=iso(T0), horizon_hours=48.0)
    assert (without.waking_quality.non_duty_awake_hours
            - with_commute.waking_quality.non_duty_awake_hours) == pytest.approx(2.0)
    assert with_commute.waking_quality.w_eff < without.waking_quality.w_eff
    for sample in with_commute.waking_quality.awake_rt_samples:
        start, end = dt(sample.start_utc), dt(sample.end_utc)
        assert not (start < T0 + timedelta(hours=3) and end > T0 + timedelta(hours=1))


def test_flexible_commitment_never_fails_hard_constraints():
    flexible = {'id': 'c2', 'kind': 'commitment', 'locked': False,
                'start_utc': iso(T0 + timedelta(hours=18)),
                'end_utc': iso(T0 + timedelta(hours=22)), 'timezone': 'UTC'}
    report = evaluate_sleep_plan(habit_snapshot(extra_events=[flexible]), night_blocks(count=1),
                                 reference_time_utc=iso(T0), horizon_hours=48.0)
    assert report.validity_gate.criteria['hard_constraints'] is True
    assert report.waking_quality.flexible_commitment_overlap_hours == pytest.approx(4.0)


def test_sol_above_hard_gate_fails():
    """A long preceding sleep can put a nap above the SOL hard gate."""
    t0 = T0.replace(hour=15)
    recovery = [{'id': 'rec-sleep', 'kind': 'sleep_actual', 'source': 'synthetic_observation',
                 'start_utc': iso(t0 - timedelta(hours=16)), 'end_utc': iso(t0),
                 'timezone': 'UTC'}]
    report = evaluate_sleep_plan(habit_snapshot(t0=t0, extra_events=recovery),
                                 [{'id': 'nap', 'start_utc': iso(t0),
                                   'end_utc': iso(t0 + timedelta(hours=0.5))}],
                                 reference_time_utc=iso(t0), horizon_hours=48.0)
    block = report.per_block_diagnostics[0]
    assert block.track == 'strategic_nap'
    assert block.sol_minutes > 30.0
    assert 'sol_above_hard_gate' in failure_codes(report)


def test_eq18_requires_one_hour_plan_when_sol_is_resisted():
    """A short nap with SOL between 15 and 30 minutes fails Eq 18."""
    recovery = [{'id': 'rec-sleep', 'kind': 'sleep_actual', 'source': 'synthetic_observation',
                 'start_utc': iso(T0 - timedelta(hours=12)), 'end_utc': iso(T0),
                 'timezone': 'UTC'}]
    report = evaluate_sleep_plan(habit_snapshot(extra_events=recovery),
                                 [{'id': 'nap', 'start_utc': iso(T0 + timedelta(hours=6)),
                                   'end_utc': iso(T0 + timedelta(hours=6.5))}],
                                 reference_time_utc=iso(T0), horizon_hours=48.0)
    block = report.per_block_diagnostics[0]
    assert block.track == 'strategic_nap'
    assert 15.0 <= block.sol_minutes <= 30.0
    # Eq 18 fires for the sub-hour high-latency onset; the single-track Eq 17
    # also applies to every block (natural spontaneous duration < 0.5 h here).
    assert 'sol_eq18_min_duration' in failure_codes(report)
    assert set(failure_codes(report)) <= {'sol_eq18_min_duration',
                                          'eq17_planned_exceeds_spontaneous'}


def test_valid_strategic_nap_passes_without_false_rejection():
    """A 40 min nap at 21:30 (predicted SOL ~12 min, below Eq 18's 15 min
    trigger) passes fully: the nap track never applies the main-sleep Eq 17 /
    SE duration rules nor the short-nap cliff side."""
    report = evaluate_sleep_plan(habit_snapshot(),
                                 [{'id': 'nap', 'start_utc': iso(T0 + timedelta(hours=14.5)),
                                   'end_utc': iso(T0 + timedelta(hours=15.166666666666667))}],
                                 reference_time_utc=iso(T0), horizon_hours=48.0)
    block = report.per_block_diagnostics[0]
    assert block.track == 'strategic_nap'
    assert block.sol_minutes < 15.0
    assert block.passed is True
    assert report.validity_gate.passed is True
    assert block.cliff_margin_hours is None


def test_pre_dawn_strategic_nap_with_duty_passes():
    """The NASA scenario: a crew member awake since 07:00 the previous day
    takes a 40 min nap before a 07:00 duty. Predicted SOL ~1.4 min, the
    inertia buffer clears, and the whole plan passes the gate."""
    t0 = datetime(2027, 4, 6, 0, 0, tzinfo=UTC)
    events = [{'id': f'sleep-{i}', 'kind': 'sleep_actual', 'source': 'synthetic_observation',
               'start_utc': iso(datetime(2027, 4, 4 - i, 23, 0, tzinfo=UTC)),
               'end_utc': iso(datetime(2027, 4, 5 - i, 7, 0, tzinfo=UTC)),
               'timezone': 'UTC'} for i in range(4)]
    events += [{'id': 'w1', 'kind': 'wake_actual', 'source': 'synthetic_observation',
                'start_utc': iso(datetime(2027, 4, 5, 7, 0, tzinfo=UTC)),
                'end_utc': iso(t0), 'timezone': 'UTC'},
               {'id': 'duty-1', 'kind': 'duty', 'start_utc': iso(t0 + timedelta(hours=7)),
                'end_utc': iso(t0 + timedelta(hours=12)), 'timezone': 'UTC'}]
    snapshot = habit_snapshot(t0=t0, nights=0, extra_events=events)
    report = evaluate_sleep_plan(snapshot,
                                 [{'id': 'nap', 'start_utc': iso(t0 + timedelta(hours=5)),
                                   'end_utc': iso(t0 + timedelta(hours=5.666666666666667))}],
                                 reference_time_utc=iso(t0), horizon_hours=HORIZON)
    block = report.per_block_diagnostics[0]
    assert block.track == 'strategic_nap'
    assert block.sol_minutes < 15.0
    assert block.cliff_margin_hours is None
    assert block.inertia_buffer_ok is True
    assert report.validity_gate.passed is True


def test_nap_ending_just_before_duty_passes_with_zero_hard_buffer():
    """Single-track gate enforces 0 min sleep hard buffer: a 40 min nap ending
    10 min before duty passes, while the legacy buffer diagnostic reports False."""
    t0 = datetime(2027, 4, 6, 0, 0, tzinfo=UTC)
    events = [{'id': f'sleep-{i}', 'kind': 'sleep_actual', 'source': 'synthetic_observation',
               'start_utc': iso(datetime(2027, 4, 4 - i, 23, 0, tzinfo=UTC)),
               'end_utc': iso(datetime(2027, 4, 5 - i, 7, 0, tzinfo=UTC)),
               'timezone': 'UTC'} for i in range(4)]
    events += [{'id': 'w1', 'kind': 'wake_actual', 'source': 'synthetic_observation',
                'start_utc': iso(datetime(2027, 4, 5, 7, 0, tzinfo=UTC)),
                'end_utc': iso(t0), 'timezone': 'UTC'},
               {'id': 'duty-1', 'kind': 'duty', 'start_utc': iso(t0 + timedelta(hours=7)),
                'end_utc': iso(t0 + timedelta(hours=12)), 'timezone': 'UTC'}]
    snapshot = habit_snapshot(t0=t0, nights=0, extra_events=events)
    report = evaluate_sleep_plan(snapshot,
                                 [{'id': 'nap', 'start_utc': iso(t0 + timedelta(hours=6.166666666666667)),
                                   'end_utc': iso(t0 + timedelta(hours=6.833333333333333))}],
                                 reference_time_utc=iso(t0), horizon_hours=HORIZON)
    block = report.per_block_diagnostics[0]
    assert block.track == 'strategic_nap'
    assert block.inertia_buffer_ok is False
    assert block.passed is True
    assert failure_codes(report) == []
    assert report.validity_gate.passed is True
    assert report.validity_gate.criteria['nap_inertia_buffer'] is True


def test_short_main_sleep_fragment_passes_with_zero_hard_buffer():
    """A 1.4 h main-sleep fragment ending 10 min before duty passes the
    single-track gate: no 15 min post-wake hard buffer and no SE rejection."""
    t0 = T0
    duty = {'id': 'duty-after-fragment', 'kind': 'duty',
            'start_utc': iso(t0 + timedelta(hours=13, minutes=30)),
            'end_utc': iso(t0 + timedelta(hours=17)), 'timezone': 'UTC'}
    block = {'id': 'fragment', 'start_utc': iso(t0 + timedelta(hours=12)),
             'end_utc': iso(t0 + timedelta(hours=13.4))}
    report = evaluate_sleep_plan(habit_snapshot(extra_events=[duty]), [block],
                                 reference_time_utc=iso(t0), horizon_hours=48.0)
    diag = report.per_block_diagnostics[0]
    assert diag.track == 'main_sleep'
    assert diag.inertia_buffer_ok is False
    assert report.validity_gate.passed is True
    assert failure_codes(report) == []


def test_short_main_sleep_fragment_eq17_fails_on_all_blocks():
    """Eq 17 applies to every block on the single-track gate, even <= 40 min."""
    recovery = [{'id': 'rec-sleep', 'kind': 'sleep_actual', 'source': 'synthetic_observation',
                 'start_utc': iso(T0 - timedelta(hours=12)), 'end_utc': iso(T0),
                 'timezone': 'UTC'}]
    block = {'id': 'too-long-nap', 'start_utc': iso(T0 + timedelta(hours=6)),
             'end_utc': iso(T0 + timedelta(hours=6.65))}
    report = evaluate_sleep_plan(habit_snapshot(extra_events=recovery), [block],
                                 reference_time_utc=iso(T0), horizon_hours=48.0)
    diag = report.per_block_diagnostics[0]
    assert diag.track == 'strategic_nap'
    assert diag.planned_hours > diag.spontaneous_duration_hours
    assert 'eq17_planned_exceeds_spontaneous' in failure_codes(report)


def test_eq17_planned_exceeding_spontaneous_fails_main_sleep():
    report = evaluate_sleep_plan(habit_snapshot(),
                                 [{'id': 'long', 'start_utc': iso(T0 + timedelta(hours=16)),
                                   'end_utc': iso(T0 + timedelta(hours=26))}],
                                 reference_time_utc=iso(T0), horizon_hours=48.0)
    block = report.per_block_diagnostics[0]
    assert block.track == 'main_sleep'
    assert block.planned_hours > block.spontaneous_duration_hours
    assert 'eq17_planned_exceeds_spontaneous' in failure_codes(report)


def test_eq17_rounding_tolerance_boundary():
    block = night_blocks(count=1)[0]
    initial = evaluate_sleep_plan(habit_snapshot(), [block], reference_time_utc=iso(T0),
                                  horizon_hours=48.0)
    natural = initial.per_block_diagnostics[0].spontaneous_duration_hours
    onset = dt(block['start_utc'])
    # Datetimes resolve to microseconds: use the closest representable
    # durations immediately below and above the exact model boundary.
    limit_us = (natural + EQ17_ROUNDING_TOLERANCE_HOURS) * 3600 * 1_000_000
    below_us = math.floor(limit_us)
    for duration_us, expected in ((below_us, True), (below_us + 1, False)):
        candidate = dict(block, end_utc=iso(onset + timedelta(microseconds=duration_us)))
        report = evaluate_sleep_plan(habit_snapshot(), [candidate], reference_time_utc=iso(T0),
                                     horizon_hours=48.0)
        assert report.validity_gate.criteria['main_sleep_eq17_spontaneous'] is expected


def test_sleep_efficiency_diagnostic_deducts_sol_exactly_once():
    """A 1.4 h main sleep at 19:00 passes the single-track gate even though
    the pure sleep-efficiency diagnostic is below 85%, with SOL deducted once."""
    report = evaluate_sleep_plan(habit_snapshot(),
                                 [{'id': 'main', 'start_utc': iso(T0 + timedelta(hours=12)),
                                   'end_utc': iso(T0 + timedelta(hours=13.4))}],
                                 reference_time_utc=iso(T0), horizon_hours=48.0)
    block = report.per_block_diagnostics[0]
    assert block.track == 'main_sleep'
    assert block.sol_minutes < 30.0
    assert block.spontaneous_duration_hours > block.planned_hours  # Eq 17 holds
    realized = max(0.0, min(block.planned_hours - block.sol_minutes / 60.0,
                            block.spontaneous_duration_hours))
    assert block.realized_sleep_hours == pytest.approx(realized, abs=1e-9)
    assert block.sleep_efficiency == pytest.approx(realized / block.planned_hours, abs=1e-9)
    assert block.sleep_efficiency < 0.85
    assert report.validity_gate.passed is True
    assert failure_codes(report) == []
    assert report.validity_gate.criteria['main_sleep_sleep_efficiency'] is True


def test_input_validation_rejects_invalid_candidates():
    for invalid_id in (None, '', '   ', 123):
        with pytest.raises(ValueError, match='id'):
            evaluate_sleep_plan(habit_snapshot(), [dict(night_blocks(count=1)[0], id=invalid_id)],
                                reference_time_utc=iso(T0), horizon_hours=48.0)
    with pytest.raises(ValueError, match='precedes the snapshot knowledge cutoff'):
        evaluate_sleep_plan(habit_snapshot(), night_blocks(),
                            reference_time_utc=iso(T0 - timedelta(hours=1)))
    with pytest.raises(ValueError, match='outside the evaluation horizon'):
        evaluate_sleep_plan(habit_snapshot(), night_blocks(count=6),
                            reference_time_utc=iso(T0), horizon_hours=HORIZON)
    overlapping = [{'id': 'a', 'start_utc': iso(T0 + timedelta(hours=16)),
                    'end_utc': iso(T0 + timedelta(hours=20))},
                   {'id': 'b', 'start_utc': iso(T0 + timedelta(hours=18)),
                    'end_utc': iso(T0 + timedelta(hours=22))}]
    with pytest.raises(ValueError):
        evaluate_sleep_plan(habit_snapshot(), overlapping,
                            reference_time_utc=iso(T0), horizon_hours=48.0)
    with pytest.raises(ValueError, match='insufficient pre-reference history'):
        evaluate_sleep_plan(habit_snapshot(nights=0), [],
                            reference_time_utc=iso(T0), horizon_hours=48.0)
    with pytest.raises(ValueError, match='positive'):
        evaluate_sleep_plan(habit_snapshot(), [], reference_time_utc=iso(T0),
                            horizon_hours=0.0)


def test_cliff_margin_changes_continuously_across_midnight():
    margins = []
    for hours in (13.0, 15.0, 16.0, 18.0):
        block = night_blocks(count=1, start_hour=hours, duration=2.0)
        report = evaluate_sleep_plan(habit_snapshot(), block, reference_time_utc=iso(T0),
                                     horizon_hours=48.0)
        margins.append(report.per_block_diagnostics[0].cliff_margin_hours)
    assert margins[0] < 0 < margins[-1]
    assert all(b - a == pytest.approx(expected, abs=0.2)
               for a, b, expected in zip(margins, margins[1:], (2.0, 1.0, 2.0)))


def test_cliff_margin_tracks_physical_hours_across_dst_via_public_facade():
    """Issue #16: DST semantics verified through ``evaluate_sleep_plan`` alone.

    The gate projects ``wake_start`` into the planned onset's fixed UTC
    offset, so a cliff margin is the physical hour difference between the
    planned and the critical onset -- never a wall-clock difference. Across
    a Europe/London spring-forward the onsets step over the skipped wall
    hour one physical hour at a time; across the fall-back repeat two
    onsets share the same wall clock while lying one physical hour apart.
    The small residual around the exact 1.0 h step comes from ``delta_phi``
    varying along the day."""

    def margins_at(wake, elapses):
        margins = []
        for elapsed in elapses:
            onset = wake + timedelta(hours=elapsed)
            block = [{'id': 'main', 'start_utc': iso(onset),
                      'end_utc': iso(onset + timedelta(hours=2))}]
            report = evaluate_sleep_plan(habit_snapshot(t0=wake, home='Europe/London'), block,
                                         reference_time_utc=iso(wake), horizon_hours=48.0)
            margins.append(report.per_block_diagnostics[0].cliff_margin_hours)
        return margins

    # Spring forward 2027-03-28 01:00 UTC: onsets 13/14/15 h after the wake
    # are 01:00/02:00/03:00 UTC = 02:00/03:00/04:00 local (BST) -- wall steps
    # of 2 h/1 h, physical steps of 1 h each.
    spring = margins_at(datetime(2027, 3, 27, 12, tzinfo=UTC), (13.0, 14.0, 15.0))
    assert all(margin is not None for margin in spring)
    assert all(b - a == pytest.approx(1.0, abs=0.1) for a, b in zip(spring, spring[1:]))
    # The same wake state one physical day later: the margin grows by that
    # physical day (the onset projection legitimately exceeds 24 clock
    # hours); delta_phi drifts ~0.2 h between the two days, hence the
    # tolerance -- a wall-clock wrap would miss by a full hour instead.
    later = margins_at(datetime(2027, 3, 27, 12, tzinfo=UTC), (37.0, 38.0, 39.0))
    assert all(l - s == pytest.approx(24.0, abs=0.25) for s, l in zip(spring, later))
    # Fall back 2027-10-31 01:00 UTC: onsets 12.5/13.5 h after the wake are
    # 00:30 UTC (01:30 BST) and 01:30 UTC (01:30 GMT) -- the same wall clock,
    # one physical hour apart.
    fall = margins_at(datetime(2027, 10, 30, 12, tzinfo=UTC), (12.5, 13.5))
    assert all(margin is not None for margin in fall)
    assert fall[1] - fall[0] == pytest.approx(1.0, abs=0.1)


def test_natural_search_hours_aligns_generator_and_gate():
    from app.evaluation.constants import NATURAL_SEARCH_MIN_HOURS, natural_search_hours

    assert NATURAL_SEARCH_MIN_HOURS == 18.0
    # The gate passes no explicit window and lands on the shared floor.
    assert natural_search_hours() == NATURAL_SEARCH_MIN_HOURS
    # A shorter free window still searches the floor; a longer one extends.
    assert natural_search_hours(12.0) == NATURAL_SEARCH_MIN_HOURS
    assert natural_search_hours(30.0) == 30.0


def test_gate_uses_the_shared_eq3_search_window(monkeypatch):
    # No public-facade input can reach a spontaneous duration beyond the
    # 18 h floor today, so the window alignment (Issue #18) is pinned at the
    # call contract: the gate must resolve Eq 3 with the shared helper.
    import app.evaluation.gate as gate_module
    from app.evaluation.constants import natural_search_hours
    from app.sleep_model.literature import spontaneous_sleep_duration_hours

    captured = []

    def capture(state, **kwargs):
        captured.append(kwargs['max_hours'])
        return spontaneous_sleep_duration_hours(state, **kwargs)

    monkeypatch.setattr(gate_module, 'spontaneous_sleep_duration_hours', capture)
    evaluate_sleep_plan(habit_snapshot(), night_blocks(count=1),
                        reference_time_utc=iso(T0), horizon_hours=48.0)
    assert captured == [natural_search_hours()]


def test_flexible_commitment_counts_sleep_conflict_only():
    flexible = {'id': 'flex', 'kind': 'commitment', 'locked': False,
                'start_utc': iso(T0 + timedelta(hours=14)),
                'end_utc': iso(T0 + timedelta(hours=18)), 'timezone': 'UTC'}
    report = evaluate_sleep_plan(habit_snapshot(extra_events=[flexible]), night_blocks(count=1),
                                 reference_time_utc=iso(T0), horizon_hours=48.0)
    assert report.validity_gate.passed is True
    assert report.waking_quality.flexible_commitment_overlap_hours == pytest.approx(2.0)


def test_daytime_weighting_matches_coverage_across_boundary():
    t0 = T0 + timedelta(hours=15, minutes=53)
    report = evaluate_sleep_plan(habit_snapshot(t0=t0), [], reference_time_utc=iso(t0),
                                 horizon_hours=0.25, grid_step_hours=0.25)
    quality = report.waking_quality
    sample = quality.awake_rt_samples[0]
    weight = min(1.0, max(0.0, (340.0 - sample.rt_ms) / (340.0 - RT_RESTED_MS)))
    assert quality.local_daytime_coverage_hours == pytest.approx(7.0 / 60.0)
    assert quality.w_eff == pytest.approx(quality.local_daytime_coverage_hours * weight)


# ---------------------------------------------------------------------------
# 6. Pairwise comparison
# ---------------------------------------------------------------------------

def test_compare_sleep_plans_reports_all_deltas():
    baseline = evaluate_sleep_plan(habit_snapshot(), night_blocks(),
                                   reference_time_utc=iso(T0), horizon_hours=HORIZON)
    deferred_blocks = [dict(night_blocks()[0], id='night-0-deferred',
                            start_utc=iso(T0 + timedelta(hours=19)),
                            end_utc=iso(T0 + timedelta(hours=27)))] + night_blocks()[1:]
    candidate = evaluate_sleep_plan(habit_snapshot(), deferred_blocks,
                                    reference_time_utc=iso(T0), horizon_hours=HORIZON)
    comparison = compare_sleep_plans(baseline, candidate)
    # Deferring tonight's sleep lowers the weighted waking quality and
    # leaves the slow-debt endpoints consistent with the curve data.
    assert comparison.delta_w_eff < 0.0
    assert comparison.delta_d_bar_end == pytest.approx(
        candidate.recovery_curve.d_bar_end - baseline.recovery_curve.d_bar_end, abs=1e-15)
    assert comparison.delta_d_instant_end == pytest.approx(
        candidate.recovery_curve.d_instant_end - baseline.recovery_curve.d_instant_end,
        abs=1e-15)
    raw_fields = ('non_duty_awake_hours', 'supra_exceedance_hours', 'supra_auc_ms_hours',
                  'pvt_mean_rt_ms', 'pvt_p95_rt_ms', 'pvt_max_rt_ms',
                  'mean_reciprocal_rt_per_s', 'flexible_commitment_overlap_hours',
                  'habit_deviation_hours', 'local_daytime_coverage_hours',
                  'local_daytime_coverage_fraction')
    assert set(comparison.waking_quality_deltas) == set(raw_fields)
    for name, delta in comparison.waking_quality_deltas.items():
        expected = getattr(candidate.waking_quality, name) - getattr(baseline.waking_quality, name)
        assert delta == pytest.approx(expected, abs=1e-12)
    # Deferred sleep shifts RT downward on the shared awake hours (the
    # deferred sleeper is fresher through the shared afternoon because its
    # sleep ended later) while the plan's W_eff still drops -- the common-
    # awake diagnostic is directional information, not a quality verdict.
    assert comparison.common_awake_delta_rt_ms is not None
    assert comparison.common_awake_delta_rt_ms < 0.0


def test_compare_validates_matching_context():
    baseline = evaluate_sleep_plan(habit_snapshot(), night_blocks(),
                                   reference_time_utc=iso(T0), horizon_hours=HORIZON)
    shifted = evaluate_sleep_plan(habit_snapshot(), night_blocks(),
                                  reference_time_utc=iso(T0 + timedelta(hours=1)),
                                  horizon_hours=HORIZON)
    shorter = evaluate_sleep_plan(habit_snapshot(), night_blocks(count=3),
                                  reference_time_utc=iso(T0), horizon_hours=72.0)
    other_timeline = evaluate_sleep_plan(habit_snapshot(revision=2), night_blocks(),
                                         reference_time_utc=iso(T0), horizon_hours=HORIZON)
    with pytest.raises(ValueError, match='reference_time_utc'):
        compare_sleep_plans(baseline, shifted)
    with pytest.raises(ValueError, match='horizon_hours'):
        compare_sleep_plans(baseline, shorter)
    with pytest.raises(ValueError, match='Timeline'):
        compare_sleep_plans(baseline, other_timeline)


def test_compare_returns_none_when_awake_sets_disjoint():
    baseline = evaluate_sleep_plan(habit_snapshot(), night_blocks(),
                                   reference_time_utc=iso(T0), horizon_hours=HORIZON)
    # A reversed sleeper rests 07:00-23:00 and is awake only at night: the
    # two non-duty awake sets never intersect.
    reversed_blocks = [{'id': f'day-{i}', 'start_utc': iso(T0 + timedelta(hours=24 * i)),
                        'end_utc': iso(T0 + timedelta(hours=16 + 24 * i)),
                        'role': 'main', 'timezone': 'UTC'} for i in range(5)]
    candidate = evaluate_sleep_plan(habit_snapshot(), reversed_blocks,
                                    reference_time_utc=iso(T0), horizon_hours=HORIZON)
    comparison = compare_sleep_plans(baseline, candidate)
    assert comparison.common_awake_delta_rt_ms is None
    # The primary deltas are still reported.
    assert isinstance(comparison.delta_w_eff, float)


# ---------------------------------------------------------------------------
# 7. Primary-source anchors derived from the locked kernel
# ---------------------------------------------------------------------------

def test_rt_rested_anchor_matches_kernel_derivation():
    """RT_rested is the well-rested Habitual Schedule waking mean under
    MODE_BPRIME: the exact analytic mean of P = S + kappa*C over the 16 h
    wake span of the calibrated 16w/8s plan-B' cycle fixed point."""
    state = converged_cycle_state()
    mean_S = UMP_PARAMETERS['U'] - (UMP_PARAMETERS['U'] - state[0]) \
        * (UMP_PARAMETERS['tau_w'] / 16.0) * (1.0 - math.exp(-16.0 / UMP_PARAMETERS['tau_w']))
    mean_C = sum(amplitude * (24.0 / (2.0 * math.pi * harmonic * 16.0))
                 * (math.cos(harmonic * 2.0 * math.pi * 4.5 / 24.0)
                    - math.cos(harmonic * 2.0 * math.pi * 20.5 / 24.0))
                 for harmonic, amplitude in enumerate(HARMONIC_AMPLITUDES, 1))
    derived = mean_S + UMP_PARAMETERS['kappa'] * mean_C
    assert abs(derived - RT_RESTED_MS) <= 2.0


def test_d_4h_matches_analytic_four_hour_steady_state():
    """D_4h is the cycle-mean deviation from the 16w/8s habitual mean."""
    state = converged_cycle_state(wake_hours=20.0, sleep_hours=4.0)
    deviation = exact_cycle_mean(state, wake_hours=20.0, sleep_hours=4.0) - D_MEAN_HABITUAL_BPRIME
    assert deviation == pytest.approx(D_4H, abs=1e-12)
    assert D_4H == pytest.approx(0.342712, abs=1e-5)


# ---------------------------------------------------------------------------
# 8. Report structure
# ---------------------------------------------------------------------------

def test_report_structure_and_serialization():
    report = evaluate_sleep_plan(habit_snapshot(), night_blocks(),
                                 reference_time_utc=iso(T0), horizon_hours=HORIZON)
    assert report.physiology_kernel == 'ump_vl2021'
    assert report.reference_time_utc == iso(T0)
    assert report.horizon_hours == HORIZON
    serialized = report.to_dict()
    for section in ('validity_gate', 'per_block_diagnostics', 'recovery_curve',
                    'circadian_alignment', 'waking_quality'):
        assert section in serialized
    curve = serialized['recovery_curve']
    assert len(curve['times_utc']) == len(curve['d_bar']) == len(curve['reserve_score'])
    assert curve['grid_start_utc'] == iso(T0 - timedelta(hours=48))
    assert curve['grid_end_utc'] == iso(T0 + timedelta(hours=HORIZON))
    required_block_fields = {'block_id', 'start_utc', 'end_utc', 'track', 'planned_hours',
                             'sol_minutes', 'sol_optimal', 'spontaneous_duration_hours',
                             'realized_sleep_hours', 'sleep_efficiency', 'unfilled_plan_hours',
                             'truncation_deficit_hours', 'cliff_margin_hours',
                             'inertia_buffer_ok', 'passed', 'failure_reasons'}
    assert required_block_fields <= set(serialized['per_block_diagnostics'][0])
    assert len(serialized['per_block_diagnostics']) == 5
    quality = serialized['waking_quality']
    for field in ('non_duty_awake_hours', 'supra_exceedance_hours', 'supra_auc_ms_hours',
                  'pvt_mean_rt_ms', 'pvt_p95_rt_ms', 'pvt_max_rt_ms',
                  'mean_reciprocal_rt_per_s', 'flexible_commitment_overlap_hours',
                  'habit_deviation_hours', 'local_daytime_coverage_hours',
                  'local_daytime_coverage_fraction', 'w_eff'):
        assert field in quality
    assert quality['pvt_mean_rt_ms'] <= quality['pvt_p95_rt_ms'] <= quality['pvt_max_rt_ms']


# ---------------------------------------------------------------------------
# 9. Layer 2 sleep-inertia overlay wiring (Issue #66)
# ---------------------------------------------------------------------------

def _fragmented_sleep_blocks(t0=T0, count=3):
    """Short fragmented sleep blocks spread across the horizon."""
    return [{'id': f'frag-{i}',
             'start_utc': iso(t0 + timedelta(hours=3 + 24 * i)),
             'end_utc': iso(t0 + timedelta(hours=5 + 24 * i)),
             'role': 'main', 'timezone': 'UTC'} for i in range(count)]


def test_sleep_inertia_default_on_and_explicit_off_switch():
    blocks = _fragmented_sleep_blocks()
    args = (habit_snapshot(), blocks)
    kwargs = {'reference_time_utc': iso(T0), 'horizon_hours': 72.0}
    default = evaluate_sleep_plan(*args, **kwargs)
    explicit_on = evaluate_sleep_plan(*args, enable_sleep_inertia=True, **kwargs)
    configured_on = evaluate_sleep_plan(
        *args, physiology_config={'enable_sleep_inertia': True}, **kwargs)
    explicit_off = evaluate_sleep_plan(*args, enable_sleep_inertia=False, **kwargs)
    configured_off = evaluate_sleep_plan(
        *args, physiology_config={'enable_sleep_inertia': False}, **kwargs)
    assert default == explicit_on == configured_on
    assert explicit_off == configured_off
    assert explicit_off != default
    with pytest.raises(ValueError, match='enable_sleep_inertia must be boolean'):
        evaluate_sleep_plan(*args, enable_sleep_inertia='yes', **kwargs)
    with pytest.raises(ValueError, match='enable_sleep_inertia must be boolean'):
        evaluate_sleep_plan(*args, physiology_config={'enable_sleep_inertia': 'yes'}, **kwargs)


def test_sleep_inertia_overlay_penalizes_fragmented_waking_quality():
    blocks = _fragmented_sleep_blocks()
    args = (habit_snapshot(), blocks)
    kwargs = {'reference_time_utc': iso(T0), 'horizon_hours': 72.0}
    baseline = evaluate_sleep_plan(*args, enable_sleep_inertia=False, **kwargs)
    enabled = evaluate_sleep_plan(*args, **kwargs)
    configured = evaluate_sleep_plan(
        *args, physiology_config={'enable_sleep_inertia': True}, **kwargs)
    assert configured == enabled
    base_quality = baseline.waking_quality
    enabled_quality = enabled.waking_quality
    # RT_eff = P + xi_h * h >= P at every awake sample, strictly after waking.
    assert all(enabled_sample.rt_ms >= base_sample.rt_ms
               for base_sample, enabled_sample in
               zip(base_quality.awake_rt_samples, enabled_quality.awake_rt_samples))
    assert any(enabled_sample.rt_ms > base_sample.rt_ms
               for base_sample, enabled_sample in
               zip(base_quality.awake_rt_samples, enabled_quality.awake_rt_samples))
    assert enabled_quality.pvt_mean_rt_ms > base_quality.pvt_mean_rt_ms
    assert enabled_quality.w_eff < base_quality.w_eff
    assert enabled_quality.supra_exceedance_hours > base_quality.supra_exceedance_hours
    assert enabled_quality.supra_auc_ms_hours > base_quality.supra_auc_ms_hours
    # Inertia touches waking quality only: the gate and circadian track are
    # the same plan evaluation.
    assert enabled.validity_gate == baseline.validity_gate
    assert enabled.per_block_diagnostics == baseline.per_block_diagnostics
    assert enabled.circadian_alignment == baseline.circadian_alignment


def test_rested_habitual_schedule_has_no_ghost_inertia_exceedance():
    blocks = night_blocks()
    args = (habit_snapshot(), blocks)
    kwargs = {'reference_time_utc': iso(T0), 'horizon_hours': HORIZON}
    baseline = evaluate_sleep_plan(*args, enable_sleep_inertia=False, **kwargs)
    enabled = evaluate_sleep_plan(*args, **kwargs)
    base_quality = baseline.waking_quality
    enabled_quality = enabled.waking_quality
    # Eq (7)+(9) with p_f calibrated to the rested-cycle minimum leaves no
    # phantom >340 ms excursion on a fully rested 23:00-07:00 habit schedule.
    assert base_quality.supra_exceedance_hours == 0.0
    assert enabled_quality.supra_exceedance_hours == 0.0
    assert enabled_quality.supra_auc_ms_hours == 0.0
    assert enabled_quality.pvt_max_rt_ms < PVT_IMPAIRMENT_RT_MS
    # The overlay is still active: mild inertia raises mean RT modestly.
    assert enabled_quality.pvt_mean_rt_ms > base_quality.pvt_mean_rt_ms
    assert enabled_quality.w_eff < base_quality.w_eff
    assert enabled.validity_gate == baseline.validity_gate
    assert enabled.recovery_curve == baseline.recovery_curve


def test_reserve_score_is_strictly_independent_of_sleep_inertia():
    blocks = _fragmented_sleep_blocks()
    args = (habit_snapshot(), blocks)
    kwargs = {'reference_time_utc': iso(T0), 'horizon_hours': 72.0}
    baseline = evaluate_sleep_plan(*args, enable_sleep_inertia=False, **kwargs)
    enabled = evaluate_sleep_plan(*args, **kwargs)
    assert enabled.recovery_curve == baseline.recovery_curve
    assert enabled.recovery_curve.reserve_score == baseline.recovery_curve.reserve_score
    assert enabled.recovery_curve.d_bar_end == baseline.recovery_curve.d_bar_end
