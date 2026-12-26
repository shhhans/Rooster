"""Published-equation checks; no exogenous melatonin or direct soporific effect."""
import math
from datetime import timedelta

import numpy as np
import pytest

from benchmarks.physiology_comparison import run as run_scenarios
from app.contracts.time import dt
from app.sleep_model import circadian
from app.sleep_model.contracts import physiological_configuration
from app.sleep_model.light import light_at
from app.sleep_model.literature import (PR07_VARIANTS, dbb84_advance, dbb84_feasibility,
                                        pr07_rhs, pr07_feasibility, simulate_pr07,
                                        simulate_dbb84, compare_models, threshold_waveform)

pytestmark = pytest.mark.scientific


def test_literature_waveform_variants_have_distinct_extrema():
    grid = [math.pi + 2 * math.pi * i / 2400 for i in range(2400)]
    original = [threshold_waveform(p, variant='dbb84_original') for p in grid]
    revised = [threshold_waveform(p, variant='ba99_revised') for p in grid]
    assert original.index(max(original)) / 100 == pytest.approx(7.98, abs=.03)
    assert revised.index(max(revised)) / 100 == pytest.approx(16.02, abs=.03)


def test_pr_variants_enforce_documented_ranges():
    with pytest.raises(ValueError):
        pr07_rhs((0, 0, 12), 2)
    assert all(math.isfinite(v) for v in pr07_rhs((0, 0, 12), 2, variant='pr07_biomd917_0_2'))


#: (variant, valid boundary drive, first rejected drive) per named variant.
VARIANT_DRIVE_BOUNDS = [(variant, float(scale), float(scale) + 0.01)
                        for variant, scale in PR07_VARIANTS.items()]


@pytest.mark.parametrize('variant,valid_drive,rejected_drive', VARIANT_DRIVE_BOUNDS)
def test_pr07_variant_drive_bounds_are_variant_specific(variant, valid_drive, rejected_drive):
    """The drive range is [0, scale] per variant; below 0, above scale,
    non-finite drives and unknown variant names are rejected by every
    PR07 entry point."""
    # rhs accepts the inclusive upper bound and rejects one step beyond
    assert all(math.isfinite(v) for v in pr07_rhs((0, 0, 12), valid_drive, variant=variant))
    with pytest.raises(ValueError):
        pr07_rhs((0, 0, 12), rejected_drive, variant=variant)
    with pytest.raises(ValueError):
        pr07_rhs((0, 0, 12), -0.01, variant=variant)
    with pytest.raises(ValueError):
        pr07_rhs((0, 0, 12), float('nan'), variant=variant)
    # feasibility shares the same bounds and also rejects bad homeostat
    assert isinstance(pr07_feasibility(12.0, valid_drive, variant=variant), dict)
    with pytest.raises(ValueError):
        pr07_feasibility(12.0, rejected_drive, variant=variant)
    with pytest.raises(ValueError):
        pr07_feasibility(12.0, valid_drive, variant='unknown_variant')
    with pytest.raises(ValueError):
        pr07_feasibility(-1e-9, valid_drive, variant=variant)
    with pytest.raises(ValueError):
        pr07_feasibility(float('inf'), valid_drive, variant=variant)
    # simulation shares the same bounds and grid validation
    states = simulate_pr07([0.0, 1.0], [valid_drive, valid_drive], (-8.0, 1.0, 12.0),
                           variant=variant)
    assert all(math.isfinite(x) for row in states for x in row)
    with pytest.raises(ValueError):
        simulate_pr07([0.0, 1.0], [rejected_drive, rejected_drive], (-8.0, 1.0, 12.0),
                      variant=variant)
    with pytest.raises(ValueError):
        simulate_pr07([0.0, 1.0], [valid_drive, valid_drive], (-8.0, 1.0, 12.0),
                      variant='unknown_variant')


@pytest.mark.parametrize('bad_grid', [
    [0.0],                                # fewer than two points
    [0.0, 0.0],                           # not strictly increasing
    [1.0, 0.0],                           # decreasing
    [0.0, float('nan')],                  # non-finite grid
])
def test_simulate_pr07_rejects_invalid_grids(bad_grid):
    drive = [0.5] * len(bad_grid)
    with pytest.raises(ValueError):
        simulate_pr07(bad_grid, drive, (-8.0, 1.0, 12.0))


def test_simulate_pr07_rejects_shape_and_value_mismatches():
    with pytest.raises(ValueError):
        simulate_pr07([0.0, 1.0], [0.5], (-8.0, 1.0, 12.0))          # drive grid mismatch
    with pytest.raises(ValueError):
        simulate_pr07([0.0, 1.0], [0.5, 0.5], (-8.0, 1.0))           # state shape
    with pytest.raises(ValueError):
        simulate_pr07([0.0, 1.0], [0.5, float('inf')], (-8.0, 1.0, 12.0))
    with pytest.raises(ValueError):
        simulate_pr07([0.0, 1.0], [0.5, 0.5], (float('nan'), 1.0, 12.0))


def test_compare_models_rejects_unknown_pr07_variant_and_scales_the_drive():
    trace = [
        {'time_utc': '2027-01-01T00:00:00Z', 'C': 0.2, 'S': 0.4, 'asleep': False},
        {'time_utc': '2027-01-01T01:00:00Z', 'C': 0.3, 'S': 0.4, 'asleep': True},
    ]
    with pytest.raises(ValueError):
        compare_models(trace, pr_initial=(-8, 1, 12), pr_variant='unknown_variant')
    paper = compare_models(trace, pr_initial=(-8, 1, 12), pr_variant='pr07_paper_0_1')
    biomd = compare_models(trace, pr_initial=(-8, 1, 12), pr_variant='pr07_biomd917_0_2')
    # The BIOMD sensitivity variant doubles the circadian drive amplitude, so
    # for the same sleep-phase projection the wake-promoting drive is lower
    # (more sleep-like) away from CBTmin and the onset margin is strictly
    # smaller at every grid point.
    for paper_row, biomd_row in zip(paper['pr07'], biomd['pr07']):
        assert biomd_row['onset_margin_mV'] < paper_row['onset_margin_mV']


def test_pr07_variant_registry_is_the_single_shared_mapping():
    """The registry is the one public mapping; entry points and the benchmark
    must agree on the named variants and their drive scales."""
    assert PR07_VARIANTS == {'pr07_paper_0_1': 1, 'pr07_biomd917_0_2': 2}


def test_dbb84_process_s_published_exponential_recovery():
    # Daan, Beersma and Borbely (1984), normalized S; tau_w=18.2 h, tau_s=4.2 h.
    assert dbb84_advance(0.5, 4.2, asleep=True) == pytest.approx(0.5 / math.e)
    assert dbb84_advance(0.5, 18.2, asleep=False) == pytest.approx(1 - 0.5 / math.e)


def test_dbb84_thresholds_gate_evening_and_biological_night():
    # Formula-level check of the scalar phase projection (phase_rad=None):
    # the synthetic endpoints 0.05/1.0 isolate the 0.12 modulation swing.
    # Real model-derived phases are contrasted in the WMZ tests below.
    evening = dbb84_feasibility(0.70, 0.05)
    night = dbb84_feasibility(0.70, 1.0)
    assert not evening['onset_feasible']
    assert night['onset_feasible']
    assert night['onset_margin'] > evening['onset_margin']


# ---------------------------------------------------------------------------
# Model-derived evening-WMZ vs biological-night phases (no hand-picked C).
# The frozen fixture trace confirms the aligned curve: home timezone UTC,
# C minimum (deepest WMZ) ~14:00-15:00 local, C maximum (CBTmin) ~03:00
# local, C ~0.36-0.47 through the 19:00-21:00 local evening window.
# ---------------------------------------------------------------------------

EVENING_WMZ_LOCAL_HOUR = 20  # local evening WMZ window 19:00-21:00


def _sample_entrained_circadian_phases():
    """Sample the Layer 1 circadian evaluator aligned to baseline habits.

    Forger99 (``app.sleep_model.circadian``) is integrated hour-by-hour over
    30 entrainment days plus a final day at 15-minute resolution, driven by
    the model's own declared photopic scenario (``light_at``): the habitual
    23:00-07:00 sleep is dark (``assumed_dark``), home-indoor daytime is
    250 lux until 19:00 local and 50 lux through the night. The home timezone
    is UTC, so the local clock equals the UTC clock — "local 20:00" is
    sampled at 20:00Z. The returned phase is the C_sleep projection
    ``(1 - x/hypot(x, xc))/2``, which equals 1 at the modeled CBT minimum.
    """
    start = dt('2027-02-20T00:00:00Z')
    end = dt('2027-04-05T00:00:00Z')
    events = [{'id': 'env-home', 'kind': 'environment', 'location': 'home',
               'timezone': 'UTC', 'start_utc': '2027-02-20T00:00:00Z',
               'end_utc': '2027-04-05T00:00:00Z'}]
    profile = {'home_timezone': 'UTC'}
    config = physiological_configuration()
    oscillator = np.array([.5, .5, .5])
    states = {}
    cursor = start
    while cursor < end:
        step = (timedelta(minutes=15) if cursor >= end - timedelta(days=1)
                else timedelta(hours=1))
        midpoint = cursor + step / 2
        asleep = midpoint.hour >= 23 or midpoint.hour < 7
        lux, _ = light_at(midpoint, asleep, events, profile)
        oscillator, _ = circadian.integrate(oscillator, step.total_seconds() / 3600.0,
                                            lux, config)
        states[cursor + step] = oscillator.copy()
        cursor += step
    day_start = end - timedelta(days=1)
    phase = {t: (1 - s[0] / np.hypot(s[0], s[1])) / 2 for t, s in states.items()
             if t >= day_start}
    cbtmin_time = max(phase, key=phase.get)
    evening_time = day_start + timedelta(hours=EVENING_WMZ_LOCAL_HOUR)
    return {
        'cbtmin_local_hour': cbtmin_time.hour + cbtmin_time.minute / 60.0,
        'c_biological_night': phase[cbtmin_time],
        'evening_local_hour': EVENING_WMZ_LOCAL_HOUR,
        'c_evening_wmz': phase[evening_time],
    }


@pytest.fixture(scope='module')
def entrained_phases():
    """Model-derived phase pair, computed once for the module."""
    return _sample_entrained_circadian_phases()


def test_evening_wmz_and_biological_night_phases_are_model_derived(entrained_phases):
    """The contrast phases come from the model's own circadian curve aligned
    to the baseline habit schedule (bed 23:00, wake 07:00, home timezone
    UTC): the biological-night sample sits at the modeled CBT minimum in the
    local night, and the evening sample is the local 20:00 WMZ window whose
    phase is still far below the CBTmin level."""
    phases = entrained_phases
    assert 2 <= phases['cbtmin_local_hour'] < 6
    assert phases['c_biological_night'] >= 0.9  # C = 1 exactly at CBTmin
    assert phases['evening_local_hour'] == 20   # local 19:00-21:00 WMZ window
    assert 0.0 < phases['c_evening_wmz'] < phases['c_biological_night']


def test_same_pressure_evening_wmz_versus_biological_night(entrained_phases):
    """Identical physiologically meaningful steady-state pressure: the same
    S blocks sleep onset in the evening WMZ and admits it in the biological
    night — a purely circadian contrast with no hand-picked phase values."""
    phases = entrained_phases
    # pressure after a habitual 8 h sleep (recovering from the fully built-up
    # 1.0 level) followed by a 16 h waking day: the end-of-day steady state a
    # real user carries into the evening
    S = dbb84_advance(dbb84_advance(1.0, 8, asleep=True), 16, asleep=False)
    evening = dbb84_feasibility(S, phases['c_evening_wmz'])
    night = dbb84_feasibility(S, phases['c_biological_night'])
    assert evening['upper_threshold'] > night['upper_threshold']
    assert evening['onset_margin'] < 0 < night['onset_margin']
    assert not evening['onset_feasible']
    assert night['onset_feasible']


@pytest.mark.parametrize('pressure', [0.3, 0.60, 0.8])
def test_evening_wmz_versus_biological_night_across_pressures(pressure, entrained_phases):
    """The phase-only contrast is not an artifact of one pressure value;
    between the two thresholds the onset margin flips sign."""
    phases = entrained_phases
    evening = dbb84_feasibility(pressure, phases['c_evening_wmz'])
    night = dbb84_feasibility(pressure, phases['c_biological_night'])
    assert evening['upper_threshold'] > night['upper_threshold']
    assert evening['onset_margin'] < night['onset_margin']
    if night['upper_threshold'] < pressure < evening['upper_threshold']:
        assert evening['onset_margin'] < 0 < night['onset_margin']


@pytest.mark.parametrize('homeostat_nM', [12.0, 20.0])
def test_pr07_evening_wmz_versus_biological_night(homeostat_nM, entrained_phases):
    """PR07 receives the wake-promoting drive ``scale * (1 - C_sleep)`` per
    named variant (paper scale 1, BIOMD sensitivity scale 2 — the shared
    ``PR07_VARIANTS`` registry), never the sleep-phase C itself. At the same
    somnogen level H, the real evening WMZ phase keeps the wake branch (no
    spontaneous onset) while the real biological-night CBTmin phase admits
    spontaneous sleep onset."""
    phases = entrained_phases
    for variant, scale in PR07_VARIANTS.items():
        evening_drive = scale * (1 - phases['c_evening_wmz'])
        night_drive = scale * (1 - phases['c_biological_night'])
        assert evening_drive > night_drive >= 0.0
        evening = pr07_feasibility(homeostat_nM, evening_drive, variant=variant)
        night = pr07_feasibility(homeostat_nM, night_drive, variant=variant)
        assert not evening['onset_feasible']
        assert evening['wake_branch_exists'] and not evening['sleep_branch_exists']
        assert night['onset_feasible']
        assert night['sleep_rate_hz'] is not None


def test_pr07_population_rhs_matches_paper_nominal_parameters():
    # At V_v=V_m=10 mV, both firing rates are 50 spikes/s.
    # Table 2 and equations 1-5 in Phillips and Robinson (2007).
    dv, dm, dh = pr07_rhs((10.0, 10.0, 12.0), circadian=0.5)
    assert dv == pytest.approx(360 * (-10 - 1.9 * 50 - 6.3 * 0.5 + 0.19 * 12))
    assert dm == pytest.approx(360 * (-10 + 1 - 1.9 * 50))
    assert dh == pytest.approx((0.001 * 3600 * 50 - 12) / 10.8)


def test_pr07_bistable_fixed_points_produce_distinct_sleep_and_wake_branches():
    result = pr07_feasibility(homeostat=22.0, circadian=0.5)
    assert result['wake_branch_exists']
    assert result['sleep_branch_exists']
    assert result['wake_rate_hz'] > result['sleep_rate_hz']


def test_pr07_constant_drive_converges_without_numerical_failure():
    trajectory = simulate_pr07([0.0, 1.0], [0.5, 0.5], (-8.0, 1.0, 12.0))
    assert len(trajectory) == 2
    assert all(math.isfinite(x) for row in trajectory for x in row)
    assert trajectory[-1][2] > 0


def test_dbb84_sleep_deprivation_and_recovery_follow_supplied_events():
    result = simulate_dbb84([0, 16, 32, 36, 40], [0.5] * 5,
                            [False, False, True, True], initial_pressure=0.2)
    pressure = [row['pressure'] for row in result]
    assert pressure[2] > pressure[1]
    assert pressure[2] > pressure[3] > pressure[4]


def test_comparison_uses_same_circadian_grid_and_reports_forcing_semantics():
    trace = [
        {'time_utc': '2027-01-01T00:00:00Z', 'C': 0.2, 'S': 0.4, 'asleep': False},
        {'time_utc': '2027-01-01T01:00:00Z', 'C': 0.3, 'S': 0.4, 'asleep': True},
        {'time_utc': '2027-01-01T02:00:00Z', 'C': 0.4, 'S': 0.4, 'asleep': True},
    ]
    result = compare_models(trace, pr_initial=(-8, 1, 12))
    assert result['time_utc'] == [point['time_utc'] for point in trace]
    assert len(result['dbb84']) == len(result['pr07']) == 3
    assert result['dbb84'][-1]['pressure'] < result['dbb84'][1]['pressure']
    assert result['pr07_forcing'] == 'autonomous'
    for i, state in enumerate(result['pr07']):
        branch = pr07_feasibility(state['H_nM'], 1 - result['circadian'][i])
        assert state['onset_feasible'] == branch['onset_feasible']
        assert state['sleep_branch_exists'] == branch['sleep_branch_exists']


def test_comparison_can_use_endogenous_oscillator_on_the_same_grid():
    trace = [
        {'time_utc': '2027-01-01T00:00:00Z', 'C': 0.2, 'S': 0.4, 'asleep': False},
        {'time_utc': '2027-01-01T01:00:00Z', 'C': 0.3, 'S': 0.4, 'asleep': False},
    ]
    endogenous = [{'time_utc': row['time_utc'], 'x': -1.0, 'xc': 0.0} for row in trace]
    result = compare_models(trace, pr_initial=(-8, 1, 12), melatonin_trace=endogenous)
    assert result['oscillator'] == 'Breslow13 endogenous'
    assert result['circadian'] == [1, 1]
    assert result['dbb84'][0]['upper_threshold'] == pytest.approx(.55, abs=.001)
    assert 'onset_feasible' in result['pr07'][0]


@pytest.fixture(scope='module')
def scenarios():
    return run_scenarios()


def test_ld_entrainment_and_proxy_phase(scenarios):
    # The Forger phase projection is C=(1-x/sqrt(x^2+xc^2))/2, aligned to
    # modeled x minimum, and DLMO is a seven-hour proxy, not a measurement.
    assert scenarios['forger']['baseline_period_hours'] == 24
    assert scenarios['breslow']['baseline_period_hours'] == 24
    assert 3 <= scenarios['forger']['baseline_cbtmin_hour_utc'] <= 7
    assert scenarios['forger']['dlmo_proxy_hour_utc'] == 22
    assert all(model['autonomous_sleep_period_hours'] == 24 for model in scenarios['models'].values())
    for model in scenarios['models'].values():
        for name in ('pr07_paper_0_1', 'pr07_biomd917_0_2'):
            run = model['pr_variants'][name]
            assert run['finite'] and run['onset_hours_utc']
            assert 0 < run['sleep_hours'] < 24
            assert 0 < run['homeostat_range_nM'][0] < run['homeostat_range_nM'][1]


def test_deprivation_recovery_and_autonomous_pr07(scenarios):
    for model in scenarios['models'].values():
        deprivation = model['deprivation']
        assert deprivation['dbb_after_24h_additional_wake'] > deprivation['dbb_baseline_pressure'] + .2
        assert deprivation['dbb_deprived_onset_margin'] > deprivation['dbb_baseline_onset_margin'] + .2
        assert deprivation['dbb_after_8h_recovery'] < deprivation['dbb_baseline_pressure']
        assert deprivation['pr07'] == 'forced deprivation not supported'


def test_wake_maintenance_zone_and_night(scenarios):
    # Night DBB is a hypothetical extended-wake history; PR is autonomous.
    for model in scenarios['models'].values():
        assert model['revised_thresholds']['21'] > model['revised_thresholds']['12']
        assert model['revised_thresholds']['21'] > model['revised_thresholds']['5'] + .15
        assert model['revised_thresholds']['21'] > .75
        assert not model['waveforms_at_21']['ba99_revised']['onset_feasible']
        assert model['waveforms_at_21']['dbb84_original']['upper_threshold'] < model['revised_thresholds']['21']
        assert not model['wmz']['dbb']['onset_feasible']
        assert model['night']['dbb_after_extended_wake']['onset_feasible']
        assert not model['wmz']['pr07']['onset_feasible']
        assert model['night']['pr07_autonomous']['sleep_branch_exists']


def test_eastward_shift_and_numerical_stability(scenarios):
    for oscillator in ('forger', 'breslow'):
        assert scenarios[oscillator]['final_shift_hours'] == -6
        sequence = scenarios[oscillator]['cbtmin_proxy_sequence_after_east6']
        assert len(sequence) >= 8 and len(set(sequence[-3:])) == 1
        stability = scenarios['models'][oscillator]['stability']
        assert stability['pr07_all_finite']
        assert stability['pr07_constant_drive_240h_finite']
        assert stability['pr07_24h_tolerance_max_abs'] < 1e-4
        assert .999 < stability['dbb_extreme_240h_wake'] <= 1
