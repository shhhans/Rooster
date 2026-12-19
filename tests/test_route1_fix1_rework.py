"""Fix 1 rework regressions (R1 review of PR #6, blockers 1-3).

Blocker 1 (Standards #1): the review's delta_phi must pair every oscillator
state with the clock instant of the same trajectory row -- never a
window-start row read against the anchor clock.

Blocker 2 (Spec B1): delta_phi is measured against the profile's entrained
baseline (the Forger99 equilibrium of the habitual light-dark cycle), so any
habitual schedule without travel or phase shift yields delta_phi identically 0
and the product path degenerates to the verbatim Vital-Lopez (2021) model,
while real cross-timezone travel produces the classic jet-lag sign.

Blocker 3 (Spec B2): the default Layer 1 kernel (UMP + Vital-Lopez 2021)
really runs in the pipeline (per-row UMP fields, kernel markers, comparison
switches), and the soft-feasibility metrics produce structured advisories that
the reactive review result really carries, guarded independently of the legacy
hard report.
"""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from app.contracts.time import dt
from app.planning import reactive_review
from app.planning.sleep_feasibility import (SOFT_CLIFF_MARGIN_HOURS, SOFT_TRUNCATION_HOURS,
                                            assess_soft_feasibility)
from app.sleep_model.api import UNITS, compute, resolve_layer1_kernel, sleep_expectation
from app.sleep_model.contracts import physiological_configuration
from app.sleep_model.entrainment import entrained_baseline, entrained_cbtmin_local_hour
from app.sleep_model.initialization import prior
from app.sleep_model.literature import (DEFAULT_LAYER1_KERNEL, LAYER1_KERNELS, MODE_BPRIME,
                                        MODE_PAPER, advance_ump, circadian_phase_offset_hours,
                                        initial_ump_state, kernel_label, sleep_latency_minutes,
                                        spontaneous_sleep_duration_hours,
                                        state_from_sleep_history)
from app.sleep_model.ump import NOMINAL_CBTMIN_LOCAL_HOUR
from tests.test_ump_vl2021_kernel import converged_cycle_state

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
    result = reactive_review.review(snapshot, [block], (iso(now), iso(now + timedelta(days=2))))
    assert 'soft_feasibility' in result
    row = result['soft_feasibility']['proposals'][0]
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
    result = reactive_review.review(snapshot, [block], (iso(now), iso(now + timedelta(days=1))))
    row = result['soft_feasibility']['proposals'][0]
    assert row['phase_offset_hours'] == pytest.approx(0.0, abs=1e-4)
    assert result['soft_feasibility']['phase_offset_hours'] == pytest.approx(0.0, abs=1e-4)


# ---------------------------------------------------------------------------
# Blocker 1 -- delta_phi time alignment in the reactive review.
# ---------------------------------------------------------------------------

def test_review_phase_offset_matches_the_anchor_instant_with_shifted_window():
    snapshot = habit_snapshot()
    blocks = [opportunity(NOW + timedelta(hours=3), NOW + timedelta(hours=11))]
    reported = {}
    for window_start in (NOW, NOW + timedelta(hours=12)):
        result = reactive_review.review(snapshot, blocks,
                                        (iso(window_start), iso(window_start + timedelta(days=1))))
        soft = result['soft_feasibility']
        reported[window_start] = (soft['phase_offset_hours'],
                                  soft['proposals'][0]['phase_offset_hours'])
    # The R1 defect: a window starting 12 h after the anchor read the window
    # start's oscillator state against the anchor clock (~12 h jump). Both
    # windows now report the same anchor-level offset.
    assert reported[NOW][0] == pytest.approx(reported[NOW + timedelta(hours=12)][0], abs=1e-9)
    assert reported[NOW][1] == pytest.approx(reported[NOW + timedelta(hours=12)][1], abs=1e-9)

    # And the reported anchor offset is the true same-instant offset of the
    # model's own oscillator state at the anchor.
    model = compute(snapshot, blocks, start_utc=iso(NOW + timedelta(hours=12)),
                    end_utc=iso(NOW + timedelta(days=2)))
    baseline = entrained_baseline(snapshot['profile'], model['provenance']['configuration'])
    true_offset = circadian_phase_offset_hours(model['initial_state']['x'],
                                               model['initial_state']['xc'], NOW,
                                               home_timezone='UTC', baseline=baseline)
    assert reported[NOW + timedelta(hours=12)][0] == pytest.approx(true_offset, abs=1e-9)
    assert abs(true_offset) < 1e-4  # home entrainment: no jet-lag-scale offset


def test_review_proposal_offsets_pair_each_state_with_its_own_row_instant():
    snapshot = habit_snapshot()
    blocks = [opportunity(NOW + timedelta(hours=3), NOW + timedelta(hours=11)),
              opportunity(NOW + timedelta(hours=15), NOW + timedelta(hours=23),
                          identifier='sleep-late')]
    window_start = NOW + timedelta(hours=12)
    result = reactive_review.review(snapshot, blocks,
                                    (iso(window_start), iso(window_start + timedelta(days=1))))
    soft = result['soft_feasibility']
    model = compute(snapshot, blocks, start_utc=iso(window_start),
                    end_utc=iso(window_start + timedelta(days=1)))
    baseline = entrained_baseline(snapshot['profile'], model['provenance']['configuration'])
    for row in soft['proposals']:
        onset = dt(row['start_utc'])
        nearest = min(model['full_trace'],
                      key=lambda r: abs((dt(r['time_utc']) - onset).total_seconds()))
        expected = circadian_phase_offset_hours(nearest['x'], nearest['xc'],
                                                dt(nearest['time_utc']), baseline=baseline)
        assert row['phase_offset_hours'] == pytest.approx(expected, abs=1e-12)
    # Each proposal carries its own offset: the free-running drift between the
    # two onsets is not collapsed onto one stale anchor value.
    first, second = soft['proposals']
    assert first['phase_offset_hours'] != pytest.approx(second['phase_offset_hours'], abs=1e-9)


# ---------------------------------------------------------------------------
# Blocker 3 -- default Layer 1 kernel wiring and soft-feasibility consumption.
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
    report = assess_soft_feasibility(
        [dict(blocks[0], start_utc=iso(NOW + timedelta(hours=3)))],
        anchor_utc=NOW, observed_sleep=model['actual_sleep'])
    soft_keys = {'sleep_latency_minutes', 'latency_band', 'soft_score', 'alertness_ms',
                 'spontaneous_sleep_duration_hours', 'planned_hours', 'unfilled_plan_hours',
                 'truncation_deficit_hours', 'critical_onset_clock_hours',
                 'cliff_margin_hours', 'cliff_side', 'onset_clock_hours',
                 'phase_offset_hours'}
    assert soft_keys <= set(report['proposals'][0])
    assert (soft_keys - {'latency_band', 'cliff_side'}) <= set(UNITS)


def test_soft_surfaces_share_one_row_builder_and_the_mode_constant():
    block_start = datetime(2027, 1, 5, 23, 0, tzinfo=UTC)
    state = state_from_sleep_history([], anchor_utc=block_start, lookback_days=0.0)
    direct = sleep_expectation(block_start, block_start + timedelta(hours=8), state=state)
    via_assessment = assess_soft_feasibility(
        [{'id': 'main', 'start_utc': iso(block_start),
          'end_utc': iso(block_start + timedelta(hours=8))}],
        anchor_utc=block_start, observed_sleep=(), initial_state=state, lookback_days=0.0)
    row = via_assessment['proposals'][0]
    for key in ('sleep_latency_minutes', 'soft_score', 'spontaneous_sleep_duration_hours',
                'planned_hours', 'unfilled_plan_hours', 'truncation_deficit_hours',
                'cliff_margin_hours', 'onset_clock_hours', 'kernel'):
        assert direct[key] == row[key], key
    assert direct['kernel'] == kernel_label(MODE_BPRIME) == 'ump-vl2021-bprime'
    assert sleep_expectation(block_start, block_start + timedelta(hours=8),
                             state=state, mode=MODE_PAPER)['kernel'] == 'ump-vl2021-paper'
    with pytest.raises(ValueError):
        kernel_label('unknown-mode')


def _assess_at(onset, state, hours, identifier='main'):
    # lookback_days=0 keeps the supplied state pinned at the onset instant.
    return assess_soft_feasibility(
        [{'id': identifier, 'start_utc': iso(onset), 'end_utc': iso(onset + timedelta(hours=hours))}],
        anchor_utc=onset, observed_sleep=(), initial_state=state, home_timezone='UTC',
        lookback_days=0.0)


def test_assess_soft_feasibility_generates_structured_soft_advisories():
    # Calibration persona (17 h wake / 7 h sleep plan-B' fixed point, awake
    # since 06:00 local): the documented Vital-Lopez anchors apply.
    wake_state = converged_cycle_state(wake_hours=17.0, sleep_hours=7.0)

    # Resisted-band onset latency: a well-rested evening onset in the
    # wake-maintenance zone.
    wmz_onset = datetime(2027, 1, 5, 19, 0, tzinfo=UTC)
    report = _assess_at(wmz_onset, initial_ump_state(), 2.0, identifier='wmz')
    row = report['proposals'][0]
    assert row['sleep_latency_minutes'] > 15.0
    issue = next(i for i in report['soft_issues'] if i['type'] == 'soft_onset_latency')
    assert issue['proposal_id'] == 'wmz'
    assert issue['metric'] == 'sleep_latency_minutes'
    assert issue['value'] == row['sleep_latency_minutes']
    assert issue['value'] > issue['threshold']  # the issue fired because the band is resisted
    assert report['soft_status'] == 'risk'

    # Bifurcation cliff proximity: an onset just before the calibrated
    # critical boundary (~18:25 local for this state under the Issue #13
    # clock calibration).
    onset = datetime(2027, 1, 5, 17, 30, tzinfo=UTC)
    state = advance_ump(wake_state, 17.0 + 30.0 / 60.0 - 6.0, asleep=False)
    report = _assess_at(onset, state, 2.0, identifier='cliff')
    row = report['proposals'][0]
    assert row['critical_onset_clock_hours'] is not None
    assert abs(row['cliff_margin_hours']) <= SOFT_CLIFF_MARGIN_HOURS
    assert 'soft_cliff_margin' in {issue['type'] for issue in report['soft_issues']}
    assert report['soft_status'] == 'risk'

    # Truncation deficit: a 6 h duty window truncates the ~8.5 h natural sleep.
    night = datetime(2027, 1, 5, 23, 0, tzinfo=UTC)
    state = advance_ump(wake_state, 17.0, asleep=False)
    report = _assess_at(night, state, 6.0, identifier='short')
    row = report['proposals'][0]
    assert row['truncation_deficit_hours'] > SOFT_TRUNCATION_HOURS
    assert row['unfilled_plan_hours'] == pytest.approx(0.0, abs=1e-9)
    assert 'soft_truncation_deficit' in {issue['type'] for issue in report['soft_issues']}
    assert report['soft_status'] == 'risk'


def test_assess_soft_feasibility_clear_report_has_no_advisories():
    # The paper-baseline 8 h/night persona (16w/8s plan-B' fixed point): the
    # 23:00 night onset is neutral-band (SOL ~ 11.7 min), the natural sleep
    # (~7.99 h) fits the 8.5 h window without truncation, and the onset is
    # far from the calibrated bifurcation boundary -- no advisories.
    wake_state = converged_cycle_state()
    night = datetime(2027, 1, 5, 23, 0, tzinfo=UTC)
    state = advance_ump(wake_state, 16.0, asleep=False)
    report = _assess_at(night, state, 8.5)
    assert report['soft_status'] == 'ok'
    assert report['soft_issues'] == []


def test_assess_soft_feasibility_validates_per_proposal_offsets():
    block = {'id': 'main', 'start_utc': iso(NOW + timedelta(hours=2)),
             'end_utc': iso(NOW + timedelta(hours=10))}
    with pytest.raises(ValueError):
        assess_soft_feasibility([block], anchor_utc=NOW, proposal_phase_offsets={})
    with pytest.raises(ValueError):
        assess_soft_feasibility([block], anchor_utc=NOW,
                                proposal_phase_offsets={'other': 0.5})
    with pytest.raises(ValueError):
        assess_soft_feasibility([block], anchor_utc=NOW, proposal_phase_offsets=[0.1, 0.2])
    report = assess_soft_feasibility([block], anchor_utc=NOW,
                                     proposal_phase_offsets={'main': 3.0})
    assert report['proposals'][0]['phase_offset_hours'] == pytest.approx(3.0)
    assert report['phase_offset_hours'] == pytest.approx(0.0)
    sequence = assess_soft_feasibility([block], anchor_utc=NOW, proposal_phase_offsets=[-2.0])
    assert sequence['proposals'][0]['phase_offset_hours'] == pytest.approx(-2.0)
    plain = assess_soft_feasibility([block], anchor_utc=NOW)['proposals'][0]
    shifted = assess_soft_feasibility([block], anchor_utc=NOW,
                                      phase_offset_hours=6.0)['proposals'][0]
    assert shifted['sleep_latency_minutes'] != plain['sleep_latency_minutes']


def test_review_carries_soft_advisories_and_isolates_soft_failures(monkeypatch):
    snapshot = habit_snapshot()
    blocks = [opportunity(NOW + timedelta(hours=3), NOW + timedelta(hours=11))]
    result = reactive_review.review(snapshot, blocks, (iso(NOW), iso(NOW + timedelta(days=1))))
    assert result['soft_advisories'] == result['soft_feasibility']['soft_issues']
    assert result['soft_feasibility']['soft_status'] in ('ok', 'risk')
    legacy_keys = ('issues', 'feasible', 'sleep_pressure', 'physiological_loss',
                   'task_burden', 'assumptions')
    assert all(key in result for key in legacy_keys)

    def explode(*args, **kwargs):
        raise ValueError('soft layer exploded')

    monkeypatch.setattr(reactive_review, 'assess_soft_feasibility', explode)
    isolated = reactive_review.review(snapshot, blocks, (iso(NOW), iso(NOW + timedelta(days=1))))
    # A soft-layer ValueError must not truncate the legacy report.
    assert isolated['soft_feasibility_unavailable'] == 'soft layer exploded'
    assert 'soft_feasibility' not in isolated and 'soft_advisories' not in isolated
    assert all(key in isolated for key in legacy_keys)
    assert isolated['issues'] == result['issues']
    assert isolated['feasible'] == result['feasible']
    assert isolated['physiological_loss'] == result['physiological_loss']


def test_review_soft_block_absent_when_the_model_itself_is_unavailable():
    snapshot = habit_snapshot()
    overlapping = [opportunity(NOW, NOW + timedelta(hours=4), identifier='one'),
                   opportunity(NOW + timedelta(hours=2), NOW + timedelta(hours=6), identifier='two')]
    result = reactive_review.review(snapshot, overlapping, (iso(NOW), iso(NOW + timedelta(days=1))))
    assert result.get('model_unavailable') == 'overlapping sleep opportunities'
    assert 'soft_feasibility' not in result
    assert 'soft_advisories' not in result
