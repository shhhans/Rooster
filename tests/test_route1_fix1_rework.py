"""Regression checks for entrainment, travel phase and Layer 1 kernels."""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from app.contracts.time import dt
from app.sleep_model.api import UNITS, compute, resolve_layer1_kernel, sleep_expectation
from app.sleep_model.contracts import physiological_configuration
from app.sleep_model.entrainment import entrained_baseline, entrained_cbtmin_local_hour
from app.sleep_model.initialization import prior
from app.sleep_model.literature import (DEFAULT_LAYER1_KERNEL, LAYER1_KERNELS, MODE_BPRIME,
                                        MODE_PAPER, advance_ump, circadian_phase_offset_hours,
                                        kernel_label, sleep_latency_minutes,
                                        spontaneous_sleep_duration_hours,
                                        state_from_sleep_history)
from app.sleep_model.literature import sample_row_phase_offset
from app.sleep_model.ump import NOMINAL_CBTMIN_LOCAL_HOUR

UTC = timezone.utc
EPOCH = datetime(2000, 1, 1, tzinfo=UTC)
NOW = datetime(2027, 1, 5, 12, 0, tzinfo=UTC)


def iso(value):
    return value.astimezone(UTC).isoformat().replace('+00:00', 'Z')


def habit_snapshot(*, home_timezone='UTC', bed='23:00', wake='07:00', duty=False,
                   nights=3, extra_events=(), now=None):
    """Synthetic home snapshot whose observed nights sit on the habit hours."""
    now = now or NOW
    zone = ZoneInfo(home_timezone)
    zone_sleep_hours = 8.0  # 23:00-07:00 habit nights
    events = []
    for days_ago in range(0, nights):
        # Habit wake at 07:00 home-local; day 0 is the morning before ``now``
        # (07:00 local < the usual midday anchors), so the most recent night
        # is an observed sleep, not an inferred-wake span.
        wake_date = (now.astimezone(zone) - timedelta(days=days_ago)).date()
        wake_utc = datetime(wake_date.year, wake_date.month, wake_date.day, 7, 0,
                            tzinfo=zone).astimezone(UTC)
        if wake_utc >= now:
            continue
        events.append({'id': f'sleep-{days_ago}', 'kind': 'sleep_actual',
                       'start_utc': iso(wake_utc - timedelta(hours=zone_sleep_hours)),
                       'end_utc': iso(wake_utc), 'source': 'synthetic_observation',
                       'episode_id': f'episode-{days_ago}'})
    events.append({'id': 'home', 'kind': 'environment', 'location': 'home',
                   'availability': 'available', 'confirmed': True,
                   'timezone': home_timezone,
                   'start_utc': iso(now - timedelta(days=5)),
                   'end_utc': iso(now + timedelta(days=2))})
    if duty:
        events.append({'id': 'duty-1', 'kind': 'duty', 'start_utc': iso(now + timedelta(hours=2)),
                       'end_utc': iso(now + timedelta(hours=6)), 'timezone': home_timezone})
    events.extend(extra_events)
    return {'snapshot_id': 'fix1-regression', 'revision': 1,
            'now_utc': iso(now), 'horizon_end_utc': iso(now + timedelta(days=2)),
            'profile': {'home_timezone': home_timezone, 'habit_bed_local': bed,
                        'habit_wake_local': wake, 'sleep_need_hours': 8},
            'initial_state': {}, 'events': events}


def opportunity(start, end, *, role='main', identifier='sleep-next', zone='UTC'):
    return {'id': identifier, 'start_utc': iso(start), 'end_utc': iso(end),
            'timezone': zone, 'environment_id': 'home', 'role': role}


# ---------------------------------------------------------------------------
# Blocker 2 -- entrained baseline: delta_phi identically 0 on the habitual
# steady state for every schedule, computed from the same Forger99 prior the
# pipeline initialization uses.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('bed,wake', [('22:00', '06:00'), ('23:00', '07:00'), ('01:00', '09:00')])
def test_entrained_baseline_orbit_reports_zero_delta_phi_for_habit_schedules(bed, wake):
    profile = {'home_timezone': 'UTC', 'habit_bed_local': bed, 'habit_wake_local': wake}
    baseline = entrained_baseline(profile, physiological_configuration())
    # The baseline is the schedule's own equilibrium, not the paper's 03:30.
    assert baseline.cbtmin_local_hour != pytest.approx(NOMINAL_CBTMIN_LOCAL_HOUR, abs=1e-3)
    for hour, x, xc in baseline.orbit:
        instant = EPOCH + timedelta(hours=float(hour))
        offset = circadian_phase_offset_hours(x, xc, instant, home_timezone='UTC',
                                              baseline=baseline)
        assert abs(offset) < 1e-6, (bed, hour, offset)


def test_entrained_baseline_orbit_is_read_only_and_shared():
    """The cached baseline orbit is frozen: a caller cannot silently mutate
    the shared NumPy array and corrupt every future computation for the
    profiles sharing the same cache key."""
    profile = {'home_timezone': 'UTC', 'habit_bed_local': '23:00', 'habit_wake_local': '07:00'}
    config = physiological_configuration()
    baseline = entrained_baseline(profile, config)
    assert baseline.orbit.flags.writeable is False
    with pytest.raises(ValueError):
        baseline.orbit[0, 0] = 999.0
    # The cache hands every caller the same frozen object.
    again = entrained_baseline(profile, config)
    assert again.orbit is baseline.orbit
    with pytest.raises(ValueError):
        again.orbit[1, 2] = -999.0


def test_entrained_baseline_depends_on_the_habit_schedule():
    config = physiological_configuration()
    hours = {bed: entrained_cbtmin_local_hour({'habit_bed_local': bed, 'habit_wake_local': wake},
                                              config)
             for bed, wake in (('22:00', '06:00'), ('23:00', '07:00'), ('01:00', '09:00'))}
    # A later habit sleeps later: the equilibrium CBTmin tracks the schedule.
    assert hours['22:00'] < hours['23:00'] < hours['01:00']
    assert abs(hours['23:00'] - hours['01:00']) > 0.5


def test_entrained_baseline_is_the_pipeline_initialization_prior():
    profile = {'home_timezone': 'UTC', 'habit_bed_local': '23:00', 'habit_wake_local': '07:00'}
    config = physiological_configuration()
    baseline = entrained_baseline(profile, config)
    trace, _converged, _days = prior(23.0, 7.0, config['light_factor'], config['max_step_minutes'],
                                     config['rtol'], config['atol'], config['tau_w'],
                                     config['tau_s'], config['inertia_hours'])
    # Every orbit sample reads back to its own hour: the baseline IS the prior
    # cycle the initialization reconstructs its states from.
    for row in trace[::97]:
        hour = (dt(row['time_utc']) - EPOCH).total_seconds() / 3600.0 % 24.0
        instant = EPOCH + timedelta(hours=hour)
        assert circadian_phase_offset_hours(row['x'], row['xc'], instant,
                                            baseline=baseline) == pytest.approx(0.0, abs=1e-6)


def test_retrospective_habit_window_stays_on_the_baseline_orbit():
    snapshot = habit_snapshot()
    start = NOW - timedelta(days=1)
    model = compute(snapshot, [], start_utc=iso(start), end_utc=iso(NOW), mode='retrospective')
    offsets = [abs(row['ump_phase_offset_hours']) for row in model['trace']
               if row['ump_phase_offset_hours'] is not None]
    assert offsets
    # Assumed history follows the habit prior: the product trajectory rides the
    # baseline orbit to integrator precision (well below any jet-lag scale).
    assert max(offsets) < 1e-4


# ---------------------------------------------------------------------------
# Blocker 2 -- cross-timezone travel: the classic jet-lag sign and the
# delta_phi-driven shift of SOL and spontaneous duration, end to end with a
# non-UTC home timezone (Asia/Shanghai).
# ---------------------------------------------------------------------------

TRAVEL_CASES = [
    pytest.param('Australia/Brisbane', 10, -2, id='eastward-shanghai-to-brisbane'),
    pytest.param('Asia/Dubai', 4, 4, id='westward-shanghai-to-dubai'),
]


def travel_snapshot(destination_zone, *, now):
    """Shanghai home entrainment, a flight, and destination lodging."""
    departure = now - timedelta(hours=2)
    arrival = departure + timedelta(hours=9)
    events = []
    for days_ago in range(1, 5):
        # Habit nights in Shanghai local time (23:00-07:00 = 15:00-23:00 UTC).
        end_utc = (now - timedelta(days=days_ago)).replace(hour=23, minute=0, second=0,
                                                           microsecond=0)
        events.append({'id': f'sleep-{days_ago}', 'kind': 'sleep_actual',
                       'start_utc': iso(end_utc - timedelta(hours=8)),
                       'end_utc': iso(end_utc), 'source': 'synthetic_observation',
                       'episode_id': f'episode-{days_ago}'})
    events.append({'id': 'home', 'kind': 'environment', 'location': 'home',
                   'availability': 'available', 'confirmed': True,
                   'timezone': 'Asia/Shanghai',
                   'start_utc': iso(now - timedelta(days=6)), 'end_utc': iso(departure)})
    events.append({'id': 'flight-out', 'kind': 'flight',
                   'start_utc': iso(departure), 'end_utc': iso(arrival),
                   'origin_tz': 'Asia/Shanghai', 'destination_tz': destination_zone})
    events.append({'id': 'hotel', 'kind': 'environment', 'location': 'hotel',
                   'availability': 'available', 'confirmed': True,
                   'timezone': destination_zone, 'start_utc': iso(arrival),
                   'end_utc': iso(now + timedelta(days=3))})
    return {'snapshot_id': 'fix1-travel', 'revision': 1,
            'now_utc': iso(now), 'horizon_end_utc': iso(now + timedelta(days=3)),
            'profile': {'home_timezone': 'Asia/Shanghai', 'habit_bed_local': '23:00',
                        'habit_wake_local': '07:00', 'sleep_need_hours': 8},
            'initial_state': {}, 'events': events}


@pytest.mark.parametrize('destination_zone,dest_utc_offset,expected_sign', TRAVEL_CASES)
def test_cross_timezone_travel_shifts_phase_with_the_classic_sign(destination_zone, dest_utc_offset,
                                                                  expected_sign):
    now = datetime(2027, 1, 10, 6, 0, tzinfo=UTC)  # mid-flight, Shanghai afternoon
    # First destination night: local 23:00-07:00 (23:00 destination local =
    # 23 - dest_utc_offset UTC).
    onset = now.replace(hour=(23 - dest_utc_offset) % 24, minute=0, second=0, microsecond=0)
    snapshot = travel_snapshot(destination_zone, now=now)
    block = opportunity(onset, onset + timedelta(hours=8), zone=destination_zone,
                        identifier='dest-night')
    result = compute(snapshot, [block], start_utc=iso(now), end_utc=iso(now + timedelta(days=2)))
    baseline = entrained_baseline(snapshot['profile'], result['provenance']['configuration'])
    point = min(result['full_trace'], key=lambda p: abs((dt(p['time_utc']) - onset).total_seconds()))
    offset = sample_row_phase_offset(point, dt(point['time_utc']), home_timezone=destination_zone, baseline=baseline, default=0.0)
    row = {'phase_offset_hours': offset, 'onset_clock_hours': onset.astimezone(ZoneInfo(destination_zone)).hour,
           'start_utc': iso(onset)}
    # Eastward: the body clock lags destination local time -> delta_phi < 0.
    # Westward: it runs ahead -> delta_phi > 0. Magnitude tracks the tz shift
    # (destination offset minus the Shanghai home offset of UTC+8).
    assert row['phase_offset_hours'] * expected_sign > 0.5
    assert abs(abs(row['phase_offset_hours']) - abs(dest_utc_offset - 8)) < 1.0
    # The row's onset clock is the destination local hour (23:00 here).
    assert row['onset_clock_hours'] == pytest.approx(23.0, abs=1e-6)

    # SOL and spontaneous duration travel with the real delta_phi: evaluating
    # the same replayed state at local hour t with delta_phi equals evaluating
    # it at local hour t + delta_phi with no shift (pure circadian translation).
    state = state_from_sleep_history(
        [(dt(e['start_utc']), min(dt(e['end_utc']), dt(snapshot['now_utc'])))
         for e in snapshot['events'] if e['kind'] == 'sleep_actual'],
        anchor_utc=dt(snapshot['now_utc']))
    state = advance_ump(state, (dt(row['start_utc']) - dt(snapshot['now_utc'])).total_seconds()
                        / 3600.0, asleep=False)
    shifted_sol = sleep_latency_minutes(state, clock_hours=row['onset_clock_hours'],
                                        phase_offset_hours=row['phase_offset_hours'])
    equivalent_sol = sleep_latency_minutes(state, clock_hours=row['onset_clock_hours']
                                           + row['phase_offset_hours'], phase_offset_hours=0.0)
    assert shifted_sol == pytest.approx(equivalent_sol, abs=1e-9)
    shifted_duration = spontaneous_sleep_duration_hours(
        state, onset_clock_hours=row['onset_clock_hours'],
        phase_offset_hours=row['phase_offset_hours'])
    equivalent_duration = spontaneous_sleep_duration_hours(
        state, onset_clock_hours=row['onset_clock_hours'] + row['phase_offset_hours'],
        phase_offset_hours=0.0)
    assert (shifted_duration is None) == (equivalent_duration is None)
    if shifted_duration is not None:
        assert shifted_duration == pytest.approx(equivalent_duration, abs=1e-6)


def test_no_travel_home_block_reports_zero_phase_offset_non_utc_home():
    # The same Asia/Shanghai home entrainment without any travel: the first
    # night's proposal reads delta_phi = 0 in the home frame.
    now = datetime(2027, 1, 10, 6, 0, tzinfo=UTC)
    snapshot = habit_snapshot(home_timezone='Asia/Shanghai', now=now)
    onset = now.replace(hour=15, minute=0, second=0, microsecond=0)  # Shanghai 23:00
    block = opportunity(onset, onset + timedelta(hours=8), zone='Asia/Shanghai')
    result = compute(snapshot, [block], start_utc=iso(now), end_utc=iso(now + timedelta(days=1)))
    baseline = entrained_baseline(snapshot['profile'], result['provenance']['configuration'])
    for instant in (now, onset):
        point = min(result['full_trace'], key=lambda p: abs((dt(p['time_utc']) - instant).total_seconds()))
        offset = sample_row_phase_offset(point, dt(point['time_utc']), home_timezone='Asia/Shanghai', baseline=baseline, default=0.0)
        assert offset == pytest.approx(0.0, abs=1e-4)


# ---------------------------------------------------------------------------
# Layer 1 kernel selection and emitted values.
# ---------------------------------------------------------------------------


def test_compute_default_kernel_emits_ump_trace_fields_and_markers():
    snapshot = habit_snapshot()
    blocks = [opportunity(NOW + timedelta(hours=3), NOW + timedelta(hours=11))]
    model = compute(snapshot, blocks, start_utc=iso(NOW), end_utc=iso(NOW + timedelta(days=1)))
    assert model['physiology_kernel'] == 'ump_vl2021'
    assert model['provenance']['physiology_kernel'] == 'ump_vl2021'
    assert set(model['provenance']['legacy_compat_fields']) == {
        'S', 'x', 'xc', 'n', 'C', 'inertia', 'phase_rad', 'amplitude', 'asleep',
        'sleep_source', 'light_lux', 'light_source'}
    for row in model['trace'][::60]:
        for key in ('ump_S_ms', 'ump_debt', 'ump_alertness_ms', 'ump_sol_min',
                    'ump_phase_offset_hours'):
            assert key in row, key
        # Legacy compat fields keep their semantics on the same rows.
        for key in ('S', 'C', 'inertia', 'phase_rad', 'asleep'):
            assert key in row
    assert 0 < model['trace'][60]['ump_sol_min'] < 60
    assert model['trace'][60]['ump_debt'] > 0
    # full_trace spans the knowledge cutoff even when the window starts later.
    late = compute(snapshot, blocks, start_utc=iso(NOW + timedelta(hours=12)),
                   end_utc=iso(NOW + timedelta(days=2)))
    assert dt(late['full_trace'][0]['time_utc']) == NOW
    assert dt(late['trace'][0]['time_utc']) == NOW + timedelta(hours=12)
    assert late['full_trace'][0]['time_utc'] != late['trace'][0]['time_utc']


def test_kernel_selection_switches_documented_comparison_fields():
    snapshot = habit_snapshot()
    blocks = [opportunity(NOW + timedelta(hours=3), NOW + timedelta(hours=11))]
    end = iso(NOW + timedelta(hours=18))
    assert resolve_layer1_kernel() == DEFAULT_LAYER1_KERNEL == 'ump_vl2021'
    assert set(LAYER1_KERNELS) == {'ump_vl2021', 'dbb84', 'ba99', 'pr07'}
    with pytest.raises(ValueError):
        resolve_layer1_kernel('unknown')
    legacy = compute(snapshot, blocks, start_utc=iso(NOW), end_utc=end, kernel='dbb84')
    assert legacy['physiology_kernel'] == 'dbb84'
    row = legacy['trace'][60]
    for key in ('onset_feasible', 'onset_margin', 'maintenance_margin',
                'upper_threshold', 'lower_threshold'):
        assert key in row, key
    assert all(key not in row for key in ('ump_S_ms', 'ump_debt'))
    revised = compute(snapshot, blocks, start_utc=iso(NOW), end_utc=end, kernel='ba99')
    assert revised['physiology_kernel'] == 'ba99'
    threshold_gaps = [abs(a['upper_threshold'] - b['upper_threshold'])
                      for a, b in zip(revised['trace'][::30], legacy['trace'][::30])]
    assert max(threshold_gaps) > 1e-9  # the revised waveform really differs
    pr07 = compute(snapshot, blocks, start_utc=iso(NOW), end_utc=end, kernel='pr07')
    assert pr07['physiology_kernel'] == 'pr07'
    pr_row = pr07['trace'][60]
    for key in ('V_v_mV', 'V_m_mV', 'H_nM', 'onset_feasible', 'sleep_branch_exists',
                'onset_margin_mV'):
        assert key in pr_row, key


def test_units_registry_covers_emitted_numerics():
    snapshot = habit_snapshot()
    blocks = [opportunity(NOW + timedelta(hours=3), NOW + timedelta(hours=11))]
    model = compute(snapshot, blocks, start_utc=iso(NOW), end_utc=iso(NOW + timedelta(days=1)))
    non_numeric = {'asleep', 'sleep_source', 'light_source', 'time_utc'}
    emitted = set()
    for row in model['trace'][::30]:
        emitted |= {key for key in row if key not in non_numeric}
    unregistered = sorted(emitted - set(UNITS))
    assert not unregistered, unregistered
    # The R1 gap: registry entries that no surface emitted are now real outputs.
    for key in ('ump_S_ms', 'ump_debt', 'ump_alertness_ms'):
        assert key in emitted, key
    soft_keys = {'sleep_latency_minutes', 'latency_band', 'soft_score', 'alertness_ms',
                 'spontaneous_sleep_duration_hours', 'planned_hours', 'unfilled_plan_hours',
                 'truncation_deficit_hours', 'critical_onset_clock_hours',
                 'cliff_margin_hours', 'cliff_side', 'onset_clock_hours',
                 'phase_offset_hours'}
    assert (soft_keys - {'latency_band', 'cliff_side'}) <= set(UNITS)


def test_soft_surfaces_share_one_row_builder_and_the_mode_constant():
    block_start = datetime(2027, 1, 5, 23, 0, tzinfo=UTC)
    state = state_from_sleep_history([], anchor_utc=block_start, lookback_days=0.0)
    direct = sleep_expectation(block_start, block_start + timedelta(hours=8), state=state)
    assert direct['kernel'] == kernel_label(MODE_BPRIME) == 'ump-vl2021-bprime'
    assert sleep_expectation(block_start, block_start + timedelta(hours=8),
                             state=state, mode=MODE_PAPER)['kernel'] == 'ump-vl2021-paper'
    with pytest.raises(ValueError):
        kernel_label('unknown-mode')
