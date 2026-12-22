"""Exogenous-melatonin (Breslow13 oral ``H3``) channel: contract tests.

Covers the approved Layer 1 capping spec for the oral dose channel, reworked
per the "plan A" decision (experimental delta-M swap-out coupling + habitual
steady-state warm-up alignment):

1. Pharmacokinetics: the pinned bolus conversion (``eps=0.10``, ``V=5.0 L``,
   ``Mw=232.278 g/mol`` -> ~86103.72 pM per mg), the analytic plasma ``H2``
   peak time ``t_peak = ln(betaCP/betaAP)/(betaCP - betaAP) ~ 1.17 h`` (paper
   narrative ~1.2 h / 100 min gelatin capsule), bolus linearity, and the
   two-compartment closed form under the ``a=0`` analytic-clearance channel.
2. PRC direction and dose response under the Burgess 2008/2010-style ultra-
   short protocol (experimental delta-M swap-out coupling): evening /
   pre-DLMO dose batches advance the modeled clock, biological-night batches
   delay it, and 3x3.0 mg shifts more than 3x0.5 mg (Breslow et al. 2013
   Figures 4-5; the coupling itself is an empirical transcription with no
   author-code certification -- see ``DEVIATIONS``).
3. Zero-dose compatibility: ``dose_events=None``/``[]`` reproduce the
   endogenous-only implementation bit-for-bit (``H3 == 0``), including
   checkpoint hashes (golden values captured against the pre-dose build), and
   every trace row before the first effective dose is bit-identical to the
   zero-dose baseline.
4. Habitual steady-state warm-up alignment: the aligned Breslow13 clock
   reproduces the population anchors (CBTmin ~ 03:46, DLMO ~ 20:46 for
   23:00-07:00 habits), the same dose from different prediction starts reads
   the same next-night phase shift, and the real-clock direction matches the
   published PRC (evening advance, night/morning delay).
5. End-to-end wiring: ``pipeline``/``api.compute``/``sleep_forecast``/
   ``reactive_review`` pass ``melatonin_doses`` through; the melatonin-induced
   ``delta_phi`` shifts the UMP SOL, spontaneous duration and cliff outputs,
   and the exogenous provenance (experimental coupling status, gains, population
   defaults, dose summary, the no-acute-hypnotic boundary) is surfaced.
6. Input validation: per-dose structure/value/time errors, deterministic
   same-instant merging and out-of-window filtering recorded in provenance.
"""
from copy import deepcopy
from datetime import datetime, timedelta, timezone

import math
import pytest

from app.sleep_model import api
from app.sleep_model import melatonin as melatonin_module
from app.sleep_model.contracts import digest
from app.sleep_model.entrainment import (MELATONIN_ALIGNMENT_LABEL, melatonin_aligned_clock_hours,
                                         melatonin_aligned_initial_state, melatonin_phase_offsets)
from app.sleep_model.melatonin import (BLOOD_VOLUME_LITERS, EXOGENOUS_COUPLING_STATUS,
                                       EXOGENOUS_GAIN_XC_PER_HOUR, EXOGENOUS_GAIN_X_PER_HOUR,
                                       MELATONIN_MOLAR_MASS_G_PER_MOL, ORAL_BIOAVAILABILITY,
                                       ORAL_DOSE_MAX_MG, PICO_MOLAR_PER_MG,
                                       melatonin_configuration)
from app.sleep_model.normalize import dt, stamp
from app.sleep_model.sleep_forecast import sleep_expectation
from app.planning import reactive_review
from tests.test_route1_fix1_rework import habit_snapshot, opportunity

UTC = timezone.utc
START = datetime(2027, 1, 5, 0, tzinfo=UTC)
END = datetime(2027, 1, 5, 6, tzinfo=UTC)

# Golden values captured against the pre-dose endogenous-only build. The
# zero-dose path reuses that build's exact code, so these must hold bit-for-bit.
GOLDEN_DARK_LAST_ROW = {
    'x': '-1.0257135882835902', 'xc': '0.14559464357044827',
    'n': '0.04175853590300739', 'H1': '1.3262032357773512',
    'H2': '2.6281275750925306', 'phase_rad': '-1.429793545792904',
    'A': '3.75192', 'B': '0.0', 'M': '6.832830965680337e-10',
}
GOLDEN_DARK_FINAL_HASH = '614242c96e4bd6d1c40ff31b4c3a3f1818791f645cf25c3858106ab7fb8af53a'
GOLDEN_DARK_INITIAL_HASH = 'b4a8f1b76339ea8f30d34a96b663af7d44993da17669268c2628143fc34732c3'
GOLDEN_LIGHT_LAST_ROW = {
    'x': '-1.0679367625901153', 'xc': '-0.04972669625014957',
    'n': '0.14995042178082235', 'H1': '1.2943328867931054',
    'H2': '2.005235759962358', 'phase_rad': '-1.617326052576458',
}
GOLDEN_LIGHT_FINAL_HASH = '50791adbe35d45ac4bda7cb016016408cee5e60dd013edef3a73b427c2d1b7f6'
GOLDEN_INTEGRATED_LAST_ROW = {
    'x': '-1.006638065310604', 'xc': '0.14241653098583965',
    'n': '0.15382344012612606', 'H1': '0.3883956400093406',
    'H2': '1.3036296508519807',
}
GOLDEN_INTEGRATED_FINAL_HASH = 'b96e796e121873a811004c6074f859dcb7252d0dbe73fb6d9be254f99e9d92aa'


def iso(value):
    return value.astimezone(UTC).isoformat().replace('+00:00', 'Z')


def hourly_grid(start, end, step_hours=1.0):
    marks = []
    cursor = start
    while cursor < end:
        marks.append(cursor)
        cursor += timedelta(hours=step_hours)
    marks.append(end)
    return marks


def grid_run(start, end, step_hours=1.0, lux=0.0, doses=None, config=None, initial=None,
             minute=False, label='assumed_dark'):
    """Constant-light public run on an even grid with optional oral doses."""
    if minute:
        marks = []
        cursor = start
        while cursor < end:
            marks.append(cursor)
            cursor += timedelta(minutes=1)
        marks.append(end)
    else:
        marks = hourly_grid(start, end, step_hours)
    resolved = config if config is not None else melatonin_configuration()
    return api.compute_melatonin(start_utc=iso(start), end_utc=iso(end),
                                 grid_utc=[iso(mark) for mark in marks],
                                 light_lux=[lux] * (len(marks) - 1),
                                 light_provenance=[label] * (len(marks) - 1),
                                 initial_state=initial, config=resolved,
                                 dose_events=doses)


def dose(at, mg):
    return {'time_utc': iso(at), 'dose_mg': mg}


def analytic_clearance_config():
    """The declared experiment channel's a=0 configuration (no synthesis)."""
    return melatonin_module._declared_experiment_configuration(
        melatonin_configuration({'a': 0.0}))


def melatonin_phase_shift_hours(dosed, baseline, tauc):
    """Test-side transcription of the phase-shift measure: the unwrapped
    ``atan2(x, xc)`` difference between the dosed and the zero-dose run,
    converted to hours at the pinned intrinsic period, wrapped to (-12, 12]."""
    raw = [d['phase_rad'] - b['phase_rad'] for d, b in zip(dosed['trace'], baseline['trace'])]
    unwrapped = []
    offset = 0.0
    previous = None
    for value in raw:
        if previous is not None:
            if value - previous > math.pi:
                offset -= 2.0 * math.pi
            elif value - previous < -math.pi:
                offset += 2.0 * math.pi
        unwrapped.append(value + offset)
        previous = value
    hours = [value / (2.0 * math.pi) * tauc for value in unwrapped]
    return [((value + 12.0) % 24.0) - 12.0 for value in hours]


def synthesis_onsets(result):
    """Modeled synthesis-window entry instants (the model's DLMO marker)."""
    return [record['at_utc'] for record in result.get('crossings', []) if record['kind'] == 'SynOn']


# ---------------------------------------------------------------------------
# 1. Pharmacokinetics.
# ---------------------------------------------------------------------------

def test_published_bolus_conversion_is_pinned():
    assert ORAL_BIOAVAILABILITY == 0.10
    assert BLOOD_VOLUME_LITERS == 5.0
    assert MELATONIN_MOLAR_MASS_G_PER_MOL == 232.278
    assert ORAL_DOSE_MAX_MG == 10.0
    # eps * 1e9 / (Mw * V) ~ 86103.72 pM per mg.
    expected = 0.10 * 1e9 / (232.278 * 5.0)
    assert PICO_MOLAR_PER_MG == pytest.approx(expected, rel=1e-15)
    assert PICO_MOLAR_PER_MG == pytest.approx(86103.72, rel=1e-6)


def test_bolus_amplitude_and_linearity():
    one = grid_run(START, START + timedelta(hours=2), doses=[dose(START, 1.0)])
    two = grid_run(START, START + timedelta(hours=2), doses=[dose(START, 2.0)])
    assert one['trace'][0]['H3'] == pytest.approx(PICO_MOLAR_PER_MG, rel=1e-12)
    assert two['trace'][0]['H3'] == pytest.approx(2.0 * PICO_MOLAR_PER_MG, rel=1e-12)
    for left, right in zip(one['trace'], two['trace']):
        assert right['H3'] == pytest.approx(2.0 * left['H3'], rel=1e-9)
        assert right['H2'] == pytest.approx(2.0 * left['H2'], rel=1e-6)


def test_plasma_peak_time_matches_analytic_value():
    """Single oral dose plasma-peak time: the analytic biphasic value
    ln(betaCP/betaAP)/(betaCP - betaAP) ~ 1.17 h (paper narrative ~1.2 h)."""
    config = analytic_clearance_config()
    rates = melatonin_configuration()
    analytic = math.log(rates['betaCP'] / rates['betaAP']) / (rates['betaCP'] - rates['betaAP'])
    assert analytic == pytest.approx(1.17, abs=0.01)
    result = grid_run(START, START + timedelta(hours=6), lux=0.0, config=config,
                      initial={'x': -0.219, 'xc': -1.22, 'n': 0.519, 'H1': 0.0, 'H2': 0.0},
                      doses=[dose(START, 1.0)], minute=True)
    peak_index = max(range(len(result['trace'])), key=lambda i: result['trace'][i]['H2'])
    peak_minutes = result['trace'][peak_index]['elapsed_hours'] * 60.0
    assert peak_minutes == pytest.approx(analytic * 60.0, abs=1.0)
    assert 60.0 < peak_minutes < 90.0


def test_oral_compartment_matches_two_compartment_closed_form():
    """a=0 analytic-clearance channel, dark: H3 and the oral H2 contribution
    follow the two-compartment closed forms exactly (linear system)."""
    config = analytic_clearance_config()
    rates = melatonin_configuration()
    k1, k2 = rates['betaAP'], rates['betaCP']
    initial = {'x': -0.219, 'xc': -1.22, 'n': 0.519, 'H1': 0.0, 'H2': 0.0}
    for mg in (0.5, 3.0):
        result = grid_run(START, START + timedelta(hours=6), lux=0.0, config=config,
                          initial=initial, doses=[dose(START, mg)], minute=True)
        bolus = PICO_MOLAR_PER_MG * mg
        for point in result['trace']:
            t = point['elapsed_hours']
            expected_H3 = bolus * math.exp(-k1 * t)
            expected_H2 = (bolus * k1 * (math.exp(-k1 * t) - math.exp(-k2 * t)) / (k2 - k1))
            assert point['H3'] == pytest.approx(expected_H3, rel=1e-6, abs=1e-9)
            assert point['H2'] == pytest.approx(expected_H2, rel=1e-6, abs=1e-9)


def test_saturation_duration_ordering_matches_paper_narrative():
    """The paper reports plasma above Hsat for ~6 h (0.5 mg) vs ~11 h (3 mg);
    the instant-bolus transcription reproduces the ordering and magnitude."""
    config = analytic_clearance_config()
    initial = {'x': -0.219, 'xc': -1.22, 'n': 0.519, 'H1': 0.0, 'H2': 0.0}
    durations = {}
    for mg in (0.5, 3.0):
        result = grid_run(START, START + timedelta(hours=16), lux=0.0, config=config,
                          initial=initial, doses=[dose(START, mg)], minute=True)
        above = [point for point in result['trace'] if point['H2'] > 861.0]
        durations[mg] = above[-1]['elapsed_hours'] - above[0]['elapsed_hours']
    assert 5.5 < durations[0.5] < 7.5
    assert 8.5 < durations[3.0] < 11.5
    assert durations[3.0] > durations[0.5]


# ---------------------------------------------------------------------------
# 2. PRC direction and dose response (Breslow 2013 Figures 4-5), and the
#    experimental delta-M swap-out coupling form.
# ---------------------------------------------------------------------------

def _free_run_plateau_shift(dose_instant, mg):
    """Signed phase-shift plateau (hours) of a single dark dose against the
    zero-dose run: the mean shift over 2-14 h after the dose (the plasma
    saturation plateau, before the pulse's own phase sweep cancels the
    persistent component in the free run).

    The window starts at the pinned numerical initial state; the model's own
    synthesis onset (DLMO marker) sits ~28.2 h into the free run, so the dose
    instants below are anchored relative to that marker: 24.0 h ~ DLMO-4 h
    (evening), 32.5 h ~ DLMO+4 h (biological night / morning side)."""
    start = datetime(2027, 2, 1, 0, tzinfo=UTC)
    end = start + timedelta(hours=56)
    doses = [dose(start + timedelta(hours=dose_instant), mg)] if mg else None
    dosed = grid_run(start, end, step_hours=0.25, lux=0.0, doses=doses)
    baseline = grid_run(start, end, step_hours=0.25, lux=0.0)
    shifts = melatonin_phase_shift_hours(dosed, baseline, melatonin_configuration()['tauc'])
    rows = dosed['trace']
    plateau = [value for value, row in zip(shifts, rows)
               if dose_instant + 2.0 <= row['elapsed_hours'] <= dose_instant + 14.0]
    return sum(plateau) / len(plateau)


def test_evening_dose_advances_and_night_dose_delays():
    # Positive = phase advance (internal clock ahead), the UMP delta_phi sign.
    assert _free_run_plateau_shift(24.0, 3.0) > 0.02
    assert _free_run_plateau_shift(32.5, 3.0) < -0.05
    # The direction holds at the lower dose too (magnitude dose response is
    # asserted under the Burgess protocol below, where the batch protocol
    # separates the doses cleanly).
    assert _free_run_plateau_shift(24.0, 0.5) > 0.0
    assert _free_run_plateau_shift(32.5, 0.5) < 0.0


def test_oral_rhs_delta_coupling_is_the_documented_swap_out_form():
    """The experimental coupling: the pinned endogenous terms keep the printed
    minus signs and act on the synchronized no-dose baseline drive ``m0``;
    the dose effect enters only through ``Delta_M = M(H2) - m0`` outside the
    kappa division with the swapped empirical per-hour gains (g_x = 0.54 on
    dx/dt, g_xc = 0.04 on dxc/dt). With ``Delta_M == 0`` the RHS reduces to
    the pinned five-state rhs with ``M -> m0``."""
    config = melatonin_configuration()
    baseline_plasma = 2.6
    m0 = melatonin_module.melatonin_drive(baseline_plasma, config)
    state = (-0.219, -1.22, 0.519, 1.3, baseline_plasma, 0.0)
    base = melatonin_module.rhs(0.0, state[:5], 0.0, config)
    coupled = melatonin_module.rhs_oral_delta(0.0, state, 0.0, config, m0)
    # Delta_M == 0 (dosed plasma equals the baseline plasma): exact reduction.
    for index in range(5):
        assert coupled[index] == pytest.approx(base[index], abs=1e-12)
    assert coupled[5] == pytest.approx(0.0, abs=1e-12)  # H3 derivative, no bolus yet
    # Saturated dose plasma on top of an endogenous-scale baseline: the only
    # difference is the pinned receptor terms acting on m0 instead of the dosed
    # plasma plus the external gains acting on Delta_M.
    state = (-0.219, -1.22, 0.519, 1.3, 60000.0, 0.0)
    base = melatonin_module.rhs(0.0, state[:5], 0.0, config)
    coupled = melatonin_module.rhs_oral_delta(0.0, state, 0.0, config, m0)
    delta_M = melatonin_module.melatonin_drive(60000.0, config) - m0
    assert coupled[0] - base[0] == pytest.approx(
        delta_M * (config['eta'] / config['kappa'] - EXOGENOUS_GAIN_X_PER_HOUR), rel=1e-9)
    assert coupled[1] - base[1] == pytest.approx(
        delta_M * (config['xi'] / config['kappa'] - EXOGENOUS_GAIN_XC_PER_HOUR), rel=1e-9)
    assert EXOGENOUS_COUPLING_STATUS == 'experimental'
    assert any('coupling' in deviation and 'experimental' in deviation
               for deviation in melatonin_module.DEVIATIONS)
    assert any('CYP1A2' in deviation for deviation in melatonin_module.DEVIATIONS)


def test_exogenous_provenance_records_experimental_coupling_and_defaults():
    result = grid_run(START, END, doses=[dose(START + timedelta(hours=1), 3.0)])
    coupling = result['provenance']['exogenous']['coupling']
    assert coupling['status'] == 'experimental'
    assert coupling['gain_x_per_hour'] == 0.54
    assert coupling['gain_xc_per_hour'] == 0.04
    assert coupling['mmax_dimensionless'] == pytest.approx(0.019513)
    assert 'Delta_M' in coupling['definition'] and '0.54/h' in coupling['definition']
    assert result['provenance']['exogenous']['population_defaults'] == {
        'oral_bioavailability': 0.10, 'blood_volume_liters': 5.0,
        'molar_mass_g_per_mol': 232.278}
    assert any('experimental' in deviation for deviation in result['provenance']['deviations'])


def test_entrained_helper_reports_contract_and_alignment():
    profile = {'home_timezone': 'UTC', '_bed': 23.0, '_wake': 7.0}
    start = datetime(2027, 2, 1, 0, tzinfo=UTC)
    end = start + timedelta(hours=56)
    marks = []
    cursor = start
    while cursor < end:
        marks.append(cursor)
        cursor += timedelta(hours=0.25)
    marks.append(end)
    grid = [iso(mark) for mark in marks]
    lux = [0.0] * (len(grid) - 1)
    # The aligned clock places the modeled DLMO at its own local hour; dose at
    # DLMO - 4 h into the run (the run starts at local midnight) -> advance.
    dlmo = melatonin_aligned_clock_hours(profile)['dlmo_local_hour']
    doses = [dose(start + timedelta(hours=dlmo - 4.0), 3.0)]
    shifts, meta = melatonin_phase_offsets(doses, grid_utc=grid, light_lux=lux,
                                           light_provenance=['assumed'] * len(lux),
                                           profile=profile)
    assert len(shifts) == len(grid)
    assert all(-12.0 <= value <= 12.0 for value in shifts)
    rows = meta['dosed_result']['trace']
    plateau = [value for value, row in zip(shifts, rows)
               if dlmo - 2.0 <= row['elapsed_hours'] % 24.0 + 24.0 <= dlmo + 10.0]
    assert plateau and max(plateau, key=abs) > 0.02
    summary = meta['summary']
    assert summary['melatonin_model_version'] == melatonin_module.MELATONIN_MODEL_VERSION
    assert 'phase' in summary['phase_shift_definition']
    assert summary['initialization'] == MELATONIN_ALIGNMENT_LABEL
    assert summary['coupling']['status'] == 'experimental'
    assert 'no acute hypnotic' in summary['boundary']
    assert summary['exogenous']['population_defaults'] == {
        'oral_bioavailability': 0.10, 'blood_volume_liters': 5.0,
        'molar_mass_g_per_mol': 232.278}
    assert summary['exogenous']['doses']['applied_count'] == 1
    # An explicit initial_state keeps its override capability (and is labeled
    # as caller-supplied, not aligned).
    shifts, meta = melatonin_phase_offsets(doses, grid_utc=grid, light_lux=lux,
                                           light_provenance=['assumed'] * len(lux),
                                           initial_state=[-0.219, -1.22, 0.519, 0.0, 0.0])
    assert meta['summary']['initialization'] == 'caller supplied initial state'
    with pytest.raises(ValueError, match='dose'):
        melatonin_phase_offsets([], grid_utc=grid, light_lux=lux)


# ---------------------------------------------------------------------------
# 2b. Habitual steady-state warm-up alignment: the aligned Breslow13 clock,
#     cross-prediction-start stability, real-clock PRC direction, the Burgess
#     protocol regression and the strict pre-first-dose zero error.
# ---------------------------------------------------------------------------

ALIGNMENT_DAY = datetime(2027, 1, 10, 0, tzinfo=UTC)
ALIGNMENT_PROFILE = {'home_timezone': 'UTC', '_bed': 23.0, '_wake': 7.0}


def test_aligned_clock_reproduces_the_habit_population_anchors():
    clock = melatonin_aligned_clock_hours(ALIGNMENT_PROFILE)
    # 23:00-07:00 habits: CBTmin ~ 03:40-04:00, DLMO = CBTmin - 7 h ~ 20:40-21:00
    assert 3.6 <= clock['cbtmin_local_hour'] <= 4.0
    assert clock['dlmo_local_hour'] == pytest.approx((clock['cbtmin_local_hour'] - 7.0) % 24.0)
    # Later habitual sleep shifts the whole aligned clock later.
    late = melatonin_aligned_clock_hours({'home_timezone': 'UTC', '_bed': 1.0, '_wake': 9.0})
    assert late['cbtmin_local_hour'] > clock['cbtmin_local_hour']


def test_aligned_initial_state_is_cached_local_clock_aware_and_overridable():
    noon = datetime(2027, 3, 1, 12, 0, tzinfo=UTC)
    first = melatonin_aligned_initial_state(ALIGNMENT_PROFILE, noon)
    second = melatonin_aligned_initial_state(ALIGNMENT_PROFILE, noon)
    assert first == second
    evening = melatonin_aligned_initial_state(ALIGNMENT_PROFILE, noon + timedelta(hours=6))
    assert evening != first
    # The same local clock hour in another timezone reads the same orbit point
    # (12:00 Shanghai local = 04:00 UTC).
    shanghai = melatonin_aligned_initial_state({'home_timezone': 'Asia/Shanghai',
                                               '_bed': 23.0, '_wake': 7.0},
                                              datetime(2027, 3, 1, 4, 0, tzinfo=UTC))
    assert shanghai == first
    # The alignment honors the physiological light factor through the cache key.
    from app.sleep_model.contracts import physiological_configuration
    dim = melatonin_aligned_initial_state(ALIGNMENT_PROFILE, noon,
                                          config=physiological_configuration({'light_factor': 0.5}))
    assert dim != first


def _cross_start_run(start_hour, doses):
    """Habit-user forecast with the habit-night sleep blocks (23:00-07:00)."""
    now = ALIGNMENT_DAY + timedelta(hours=start_hour)
    snapshot = habit_snapshot(now=now)
    blocks = [opportunity(ALIGNMENT_DAY + timedelta(hours=23), ALIGNMENT_DAY + timedelta(hours=31),
                          identifier='n1'),
              opportunity(ALIGNMENT_DAY + timedelta(hours=47), ALIGNMENT_DAY + timedelta(hours=55),
                          identifier='n2')]
    return api.compute(snapshot, blocks, end_utc=iso(ALIGNMENT_DAY + timedelta(days=2)),
                       melatonin_doses=doses)


def _row_at(result, target):
    return min(result['trace'], key=lambda row: abs((dt(row['time_utc']) - target).total_seconds()))


def test_cross_prediction_start_stability_next_night_offset():
    """Same 3.0 mg dose at 18:00, forecast started at 08:00/12:00/16:00: the
    next-night 23:00 offset must be positive (advance) and stable across the
    prediction starts (the fixed-initial-state drift bug is gone)."""
    dose = {'time_utc': iso(ALIGNMENT_DAY + timedelta(hours=18)), 'dose_mg': 3.0}
    target = ALIGNMENT_DAY + timedelta(days=1, hours=23)
    offsets = []
    for start_hour in (8, 12, 16):
        row = _row_at(_cross_start_run(start_hour, [dose]), target)
        assert row['ump_phase_offset_hours'] > 0.0
        assert row['melatonin_phase_shift_hours'] > 0.0
        offsets.append(row['ump_phase_offset_hours'])
    assert max(offsets) - min(offsets) < 0.01


def test_real_clock_direction_evening_advance_night_and_morning_delay():
    """On the warm-up aligned 23:00-07:00 real clock (DLMO ~ 20:46): an 18:00
    dose (DLMO - 2.8 h) advances the next-night offset, while 23:30 (DLMO +
    2.9 h) and 05:00 (DLMO + 8.3 h) doses delay it."""
    target = ALIGNMENT_DAY + timedelta(days=1, hours=23)
    for label, dose_at, sign in (('18:00', ALIGNMENT_DAY + timedelta(hours=18), 1.0),
                                 ('23:30', ALIGNMENT_DAY + timedelta(hours=23.5), -1.0),
                                 ('05:00', ALIGNMENT_DAY + timedelta(days=1, hours=5), -1.0)):
        row = _row_at(_cross_start_run(12, [{'time_utc': iso(dose_at), 'dose_mg': 3.0}]), target)
        assert sign * row['ump_phase_offset_hours'] > 0.05, (label, row['ump_phase_offset_hours'])


def _burgess_protocol_shift(u, mg, dlmo):
    """Tail shift (hours) of the Burgess-style ultra-short protocol batch.

    The run starts from the aligned habit-orbit state so the first dose (1.5 h
    into the run) lands at DLMO + ``u``; the light is the published 4 h
    ultradian cycle (1.5 h dark, 2.5 h at 200 lux) for 5.5 days, one dose per
    day at the same circadian phase (t = 1.5/25.5/49.5 h), and the shift is
    the mean wrapped phase difference over t = 100-116 h (long after the last
    dose, the published protocol's day-5 measurement window).
    """
    start_hour = (dlmo + u - 1.5) % 24.0
    start = datetime(2000, 1, 1, tzinfo=UTC) + timedelta(hours=start_hour)
    end = start + timedelta(hours=116)
    marks = []
    cursor = start
    while cursor < end:
        marks.append(cursor)
        cursor += timedelta(hours=0.5)
    marks.append(end)
    lux = []
    for mark in marks[:-1]:
        cycle = (mark - start).total_seconds() / 3600.0 % 4.0
        lux.append(0.0 if cycle < 1.5 else 200.0)
    doses = [dose(start + timedelta(hours=1.5 + k * 24), mg) for k in range(3)]
    shifts, meta = melatonin_phase_offsets(
        doses, grid_utc=[iso(mark) for mark in marks], light_lux=lux,
        light_provenance=['protocol'] * len(lux),
        initial_state=melatonin_aligned_initial_state(ALIGNMENT_PROFILE, start))
    rows = meta['dosed_result']['trace']
    tail = [value for value, row in zip(shifts, rows) if 100.0 <= row['elapsed_hours'] <= 116.0]
    return sum(tail) / len(tail)


_BURGESS_SCAN = {}


def _burgess_scan():
    if 'scan' not in _BURGESS_SCAN:
        dlmo = melatonin_aligned_clock_hours(ALIGNMENT_PROFILE)['dlmo_local_hour']
        u_grid = list(range(-8, 11))
        _BURGESS_SCAN['scan'] = (u_grid,
                                 [_burgess_protocol_shift(u, 3.0, dlmo) for u in u_grid],
                                 [_burgess_protocol_shift(u, 0.5, dlmo) for u in u_grid])
    return _BURGESS_SCAN['scan']


@pytest.mark.slow
def test_burgess_protocol_prc_regression_three_vs_half_mg():
    """Burgess 2008/2010-style PRC regression (DLMO = CBTmin - 7 h axis): the
    3x3.0 mg advance and delay magnitudes land in the ~0.7-1.1 h published
    range, the advance-to-delay zero crossing sits within DLMO + 0.0..2.0 h,
    and the 3x3.0 mg evening advance significantly exceeds 3x0.5 mg."""
    u_grid, by3, by05 = _burgess_scan()
    advance_peak = max(by3)
    delay_peak = min(by3)
    assert 0.7 <= advance_peak <= 1.1, advance_peak
    assert -1.1 <= delay_peak <= -0.7, delay_peak
    crossings = []
    for left, right, y_left, y_right in zip(u_grid, u_grid[1:], by3, by3[1:]):
        if (y_left > 0 >= y_right) or (y_left < 0 <= y_right):
            crossings.append(left + (right - left) * y_left / (y_left - y_right))
    advance_to_delay = [value for value in crossings if value > 0]
    assert advance_to_delay and 0.0 <= advance_to_delay[0] <= 2.0, crossings
    assert advance_peak > max(by05) + 0.1, (advance_peak, max(by05))


def test_rows_before_first_dose_match_the_zero_dose_baseline_exactly():
    """Strict pre-dose zero error: every trace row before the first effective
    dose is bit-identical to the zero-dose baseline (shift exactly 0.0, the
    combined UMP offset and SOL exactly the baseline values) -- and the run
    stays on the coupled path after the dose even once H3 has decayed."""
    dose_at = ALIGNMENT_DAY + timedelta(hours=18)
    dosed = _cross_start_run(12, [{'time_utc': iso(dose_at), 'dose_mg': 3.0}])
    base = _cross_start_run(12, None)
    pre_dose = 0
    for base_row, dose_row in zip(base['trace'], dosed['trace']):
        if dt(base_row['time_utc']) >= dose_at:
            break
        assert dose_row['melatonin_phase_shift_hours'] == 0.0
        assert dose_row['ump_phase_offset_hours'] == base_row['ump_phase_offset_hours']
        assert dose_row['ump_sol_min'] == base_row['ump_sol_min']
        assert dose_row['ump_alertness_ms'] == base_row['ump_alertness_ms']
        pre_dose += 1
    assert pre_dose > 0
    post = [row for row in dosed['trace'] if dt(row['time_utc']) > dose_at]
    assert any(row['melatonin_phase_shift_hours'] != 0.0 for row in post)


# ---------------------------------------------------------------------------
# 3. Zero-dose compatibility (bit-for-bit against the pre-dose build).
# ---------------------------------------------------------------------------

@pytest.mark.provenance_platform_bound
def test_zero_dose_trace_matches_pre_dose_build():
    result = grid_run(START, END)
    last = result['trace'][-1]
    for key, expected in GOLDEN_DARK_LAST_ROW.items():
        assert repr(last[key]) == expected
    assert all(point['H3'] == 0.0 for point in result['trace'])
    assert result['final_checkpoint']['checkpoint_hash'] == GOLDEN_DARK_FINAL_HASH
    assert result['initial_checkpoint']['checkpoint_hash'] == GOLDEN_DARK_INITIAL_HASH
    lit = api.compute_melatonin(start_utc=iso(START), end_utc=iso(END),
                                grid_utc=[iso(mark) for mark in hourly_grid(START, END)],
                                light_lux=[1000.0, 1000.0, 0.0, 0.0, 0.0, 0.0],
                                light_provenance=['observed'] * 6)
    last = lit['trace'][-1]
    for key, expected in GOLDEN_LIGHT_LAST_ROW.items():
        assert repr(last[key]) == expected
    assert lit['final_checkpoint']['checkpoint_hash'] == GOLDEN_LIGHT_FINAL_HASH


def test_none_and_empty_doses_are_equivalent():
    none_run = grid_run(START, END)
    empty_run = grid_run(START, END, doses=[])
    assert none_run['trace'] == empty_run['trace']
    assert none_run['initial_checkpoint'] == empty_run['initial_checkpoint']
    assert none_run['final_checkpoint'] == empty_run['final_checkpoint']
    assert none_run['provenance']['exogenous']['doses'] == {
        'applied_count': 0, 'applied_total_mg': 0.0, 'merged_same_instant_count': 0,
        'ignored_outside_window': {'count': 0, 'total_dose_mg': 0.0}}
    assert 'no acute hypnotic' in none_run['provenance']['exogenous']['boundary']
    assert any('identically zero' in item for item in none_run['assumptions'])


@pytest.mark.provenance_platform_bound
def test_integrated_component_path_zero_dose_golden():
    snap = {
        'now_utc': '2027-01-05T00:00:00Z', 'horizon_end_utc': '2027-01-05T06:00:00Z',
        'profile': {'home_timezone': 'UTC', 'habit_bed_local': 23.0, 'habit_wake_local': 7.0},
        'events': [
            {'id': 'env', 'kind': 'environment', 'location': 'home', 'timezone': 'UTC',
             'start_utc': '2027-01-04T00:00:00Z', 'end_utc': '2027-01-06T00:00:00Z',
             'light_lux': 0.0},
            {'id': 's1', 'kind': 'sleep_actual', 'start_utc': '2027-01-04T22:30:00Z',
             'end_utc': '2027-01-05T00:00:00Z', 'source': 'synthetic_observation'},
        ],
    }
    blocks = [{'id': 'blk', 'start_utc': '2027-01-05T01:00:00Z',
               'end_utc': '2027-01-05T05:00:00Z', 'role': 'main'}]
    result = api.compute(snap, blocks, end_utc='2027-01-05T06:00:00Z', components=['melatonin'])
    block = result['melatonin']
    for key, expected in GOLDEN_INTEGRATED_LAST_ROW.items():
        assert repr(block['trace'][-1][key]) == expected
    assert block['final_checkpoint']['checkpoint_hash'] == GOLDEN_INTEGRATED_FINAL_HASH
    assert all(point['H3'] == 0.0 for point in block['trace'])
    assert 'exogenous_melatonin' not in result
    assert not any('melatonin_phase_shift_hours' in row for row in result['trace'])


@pytest.mark.provenance_platform_bound
def test_doses_outside_window_are_filtered_and_recorded():
    reference = grid_run(START, END)
    doses = [dose(START - timedelta(hours=1), 3.0), dose(END + timedelta(hours=2), 3.0)]
    result = grid_run(START, END, doses=doses)
    assert result['trace'] == reference['trace']
    assert result['final_checkpoint']['checkpoint_hash'] == GOLDEN_DARK_FINAL_HASH
    summary = result['provenance']['exogenous']['doses']
    assert summary['applied_count'] == 0
    assert summary['ignored_outside_window'] == {'count': 2, 'total_dose_mg': 6.0}


# ---------------------------------------------------------------------------
# 4. Dose-mode integration: bolus placement, merging, checkpoints.
# ---------------------------------------------------------------------------

def test_mid_grid_bolus_applied_exactly_at_dose_instant():
    """A dose between grid points is applied at its own instant: rows before
    the dose carry H3 == 0; rows after follow the closed form from the dose
    instant (a=0 analytic-clearance channel, dark)."""
    config = analytic_clearance_config()
    rates = melatonin_configuration()
    initial = {'x': -0.219, 'xc': -1.22, 'n': 0.519, 'H1': 0.0, 'H2': 0.0}
    dose_instant = START + timedelta(hours=1.5)
    result = grid_run(START, START + timedelta(hours=6), lux=0.0, config=config,
                      initial=initial, doses=[dose(dose_instant, 1.0)])
    bolus = PICO_MOLAR_PER_MG
    for point in result['trace']:
        t = point['elapsed_hours']
        if t < 1.5:
            assert point['H3'] == 0.0
            assert point['H2'] == 0.0
        else:
            elapsed = t - 1.5
            assert point['H3'] == pytest.approx(
                bolus * math.exp(-rates['betaAP'] * elapsed), rel=1e-6, abs=1e-9)


def test_same_instant_doses_merge_into_one_bolus():
    result = grid_run(START, START + timedelta(hours=2),
                      doses=[dose(START + timedelta(hours=1), 1.0),
                             dose(START + timedelta(hours=1), 2.0)])
    assert result['trace'][1]['H3'] == pytest.approx(3.0 * PICO_MOLAR_PER_MG, rel=1e-12)
    summary = result['provenance']['exogenous']['doses']
    assert summary['applied_count'] == 1
    assert summary['applied_total_mg'] == pytest.approx(3.0)
    assert summary['merged_same_instant_count'] == 1


def test_dose_at_window_end_is_applied_and_checkpointed():
    result = grid_run(START, END, doses=[dose(END, 1.0)])
    assert result['trace'][-1]['H3'] == pytest.approx(PICO_MOLAR_PER_MG, rel=1e-12)
    assert result['final_checkpoint']['H3'] == pytest.approx(PICO_MOLAR_PER_MG, rel=1e-12)
    # The opening instant carries no residual H3 for a dose at the window end.
    assert result['initial_checkpoint']['H3'] == 0.0


def test_oral_checkpoint_resume_matches_single_window_run():
    doses = [dose(START + timedelta(hours=2), 1.0)]
    whole = grid_run(START, END, doses=doses)
    midpoint = START + timedelta(hours=3)
    first = grid_run(START, midpoint, doses=doses)
    second_grid = hourly_grid(midpoint, END)
    second = api.compute_melatonin(start_utc=iso(midpoint), end_utc=iso(END),
                                   grid_utc=[iso(mark) for mark in second_grid],
                                   light_lux=[0.0] * (len(second_grid) - 1),
                                   light_provenance=['assumed_dark'] * (len(second_grid) - 1),
                                   checkpoint=first['final_checkpoint'])
    assert second['final_checkpoint']['H3'] > 0.0
    for key in ('x', 'xc', 'n', 'H1', 'H2', 'H3'):
        assert second['trace'][-1][key] == pytest.approx(whole['trace'][-1][key], rel=1e-7)


# ---------------------------------------------------------------------------
# 4b. Post-dose checkpoint persistence: oral_active + synchronized baseline.
# The checkpoint stores whether an effective dose has occurred (a run
# property) -- never inferred from the transient H3 reading -- together with
# the synchronized no-dose baseline, so a resumed run restarts the coupled
# system at exactly the state the uninterrupted run held at the seam.
# ---------------------------------------------------------------------------

def _profiled_lux(start, marks, *, lux_mode):
    """Per-interval light of the run window; consistent across split seams.

    ``dark`` is the constant-dark control; ``physiological_light`` is a
    waking-day light profile (1000 lux while the interval's left edge sits in
    the first 12 h of the run window, darkness afterwards).
    """
    if lux_mode == 'dark':
        return [0.0] * (len(marks) - 1)
    assert lux_mode == 'physiological_light'
    return [1000.0 if (mark - start).total_seconds() / 3600.0 < 12.0 else 0.0
            for mark in marks[:-1]]


def _assert_exact_split_resume(*, start, end, split, doses, resume_doses, lux_mode):
    """Split the run at ``split`` and resume from the segment-1 final
    checkpoint: the stitched trajectory must reproduce the uninterrupted run
    (the persisted post-dose state restores the coupled system at the seam,
    and the seam is a shared grid point, i.e. a solver restart in both runs)."""
    whole_marks = hourly_grid(start, end)
    first_marks = hourly_grid(start, split)
    second_marks = hourly_grid(split, end)
    label = 'physiological_light' if lux_mode == 'physiological_light' else 'assumed_dark'
    whole = api.compute_melatonin(start_utc=iso(start), end_utc=iso(end),
                                  grid_utc=[iso(mark) for mark in whole_marks],
                                  light_lux=_profiled_lux(start, whole_marks, lux_mode=lux_mode),
                                  light_provenance=[label] * (len(whole_marks) - 1),
                                  dose_events=doses)
    first = api.compute_melatonin(start_utc=iso(start), end_utc=iso(split),
                                  grid_utc=[iso(mark) for mark in first_marks],
                                  light_lux=_profiled_lux(start, first_marks, lux_mode=lux_mode),
                                  light_provenance=[label] * (len(first_marks) - 1),
                                  dose_events=doses)
    checkpoint = first['final_checkpoint']
    assert checkpoint['oral_active'] is True
    assert set(checkpoint['baseline_state']) == {'x', 'xc', 'n', 'H1', 'H2'}
    second = api.compute_melatonin(start_utc=iso(split), end_utc=iso(end),
                                   grid_utc=[iso(mark) for mark in second_marks],
                                   light_lux=_profiled_lux(start, second_marks, lux_mode=lux_mode),
                                   light_provenance=[label] * (len(second_marks) - 1),
                                   dose_events=resume_doses, checkpoint=checkpoint)
    offset = len(first_marks) - 1
    worst = 0.0
    for index, row in enumerate(second['trace']):
        whole_row = whole['trace'][offset + index]
        for key in ('x', 'xc', 'n', 'H1', 'H2', 'H3'):
            worst = max(worst, abs(row[key] - whole_row[key]))
    assert worst < 1e-7, worst
    # The resumed run's final checkpoint carries the uninterrupted run's exact
    # coupled restart state: the same dosed six-state, the same synchronized
    # no-dose baseline and the same oral_active flag. Only the resumed
    # window's own identity (window_start_utc, its light-prefix digest and the
    # derived checkpoint_hash) differs, by documented checkpoint semantics.
    resumed_final = second['final_checkpoint']
    whole_final = whole['final_checkpoint']
    for key in ('x', 'xc', 'n', 'H1', 'H2', 'H3', 'at_utc', 'melatonin_model_version',
                'melatonin_api_version', 'melatonin_config_hash', 'source_sha256',
                'oral_active', 'baseline_state'):
        assert resumed_final[key] == whole_final[key], key
    return whole, first, second


@pytest.mark.parametrize('lux_mode', ['dark', 'physiological_light'])
def test_split_resume_right_after_the_dose_matches_the_uninterrupted_run(lux_mode):
    """Seam one hour after the bolus: the freshest coupled state."""
    doses = [dose(START + timedelta(hours=2), 3.0)]
    _assert_exact_split_resume(start=START, end=START + timedelta(hours=30),
                               split=START + timedelta(hours=3), doses=doses,
                               resume_doses=None, lux_mode=lux_mode)


@pytest.mark.parametrize('lux_mode', ['dark', 'physiological_light'])
def test_split_resume_after_multiple_doses_matches_the_uninterrupted_run(lux_mode):
    doses = [dose(START + timedelta(hours=2), 3.0), dose(START + timedelta(hours=14), 0.5)]
    # Seam right after the second dose.
    _assert_exact_split_resume(start=START, end=START + timedelta(hours=30),
                               split=START + timedelta(hours=15), doses=doses,
                               resume_doses=None, lux_mode=lux_mode)
    # Seam before the last dose: the still-future dose is re-supplied to the
    # resumed segment; the persisted post-dose state plus the new bolus still
    # reproduce the uninterrupted run exactly.
    _assert_exact_split_resume(start=START, end=START + timedelta(hours=30),
                               split=START + timedelta(hours=3), doses=doses,
                               resume_doses=[dose(START + timedelta(hours=14), 0.5)],
                               lux_mode=lux_mode)


@pytest.mark.parametrize('lux_mode', ['dark', 'physiological_light'])
def test_split_resume_with_decayed_h3_matches_the_uninterrupted_run(lux_mode):
    """Seam 24 h after the bolus: H3 has decayed to a near-zero residual
    while the accumulated phase shift and the delta-M coupling persist."""
    doses = [dose(START + timedelta(hours=2), 3.0)]
    _whole, first, _second = _assert_exact_split_resume(
        start=START, end=START + timedelta(hours=30), split=START + timedelta(hours=26),
        doses=doses, resume_doses=None, lux_mode=lux_mode)
    seam_h3 = first['final_checkpoint']['H3']
    assert 0.0 < seam_h3 < 1.0


def test_zero_h3_post_dose_checkpoint_stays_on_the_coupled_path():
    """The persisted ``oral_active`` flag -- never the transient ``H3``
    reading -- selects the coupled path: a post-dose checkpoint whose H3 has
    decayed to exactly zero keeps the synchronized-baseline coupling on
    resume instead of falling back to the endogenous five-state path."""
    doses = [dose(START + timedelta(hours=2), 3.0)]
    first = grid_run(START, START + timedelta(hours=26), doses=doses)
    checkpoint = first['final_checkpoint']
    assert checkpoint['oral_active'] is True
    # The zero-H3 post-dose checkpoint is rebuilt hash-consistently (a real
    # producer includes the persisted sixth state in the digest); a mutation
    # behind the recorded digest would be rejected as corrupted.
    dosed5 = [checkpoint[key] for key in ('x', 'xc', 'n', 'H1', 'H2')]
    baseline5 = [checkpoint['baseline_state'][key] for key in ('x', 'xc', 'n', 'H1', 'H2')]
    zeroed = melatonin_module._make_checkpoint(
        dosed5, dt(checkpoint['at_utc']), dt(checkpoint['window_start_utc']),
        checkpoint['melatonin_config_hash'], checkpoint['light_prefix_hash'], h3=0.0,
        oral_active=True, baseline_state=baseline5)
    resume_grid = hourly_grid(START + timedelta(hours=26), START + timedelta(hours=50))
    resumed = api.compute_melatonin(start_utc=iso(START + timedelta(hours=26)),
                                    end_utc=iso(START + timedelta(hours=50)),
                                    grid_utc=[iso(mark) for mark in resume_grid],
                                    light_lux=[0.0] * (len(resume_grid) - 1),
                                    light_provenance=['assumed_dark'] * (len(resume_grid) - 1),
                                    checkpoint=zeroed)
    # The post-dose mode is a run property: it survives the zero-H3 resume.
    assert resumed['final_checkpoint']['oral_active'] is True
    assert 'baseline_state' in resumed['final_checkpoint']
    assert all(row['H3'] == 0.0 for row in resumed['trace'])
    assert any('post-dose' in item for item in resumed['assumptions'])
    # The same zeroed five-state WITHOUT the persisted pair (the pre-fix
    # checkpoint world) silently falls back to the endogenous path. This
    # legacy checkpoint is likewise rebuilt hash-consistently (five-state
    # digest without the post-dose pair).
    stripped = melatonin_module._make_checkpoint(
        dosed5, dt(checkpoint['at_utc']), dt(checkpoint['window_start_utc']),
        checkpoint['melatonin_config_hash'], checkpoint['light_prefix_hash'], h3=0.0)
    fallback = api.compute_melatonin(start_utc=iso(START + timedelta(hours=26)),
                                     end_utc=iso(START + timedelta(hours=50)),
                                     grid_utc=[iso(mark) for mark in resume_grid],
                                     light_lux=[0.0] * (len(resume_grid) - 1),
                                     light_provenance=['assumed_dark'] * (len(resume_grid) - 1),
                                     checkpoint=stripped)
    assert 'oral_active' not in fallback['final_checkpoint']
    contrast = max(abs(resumed['trace'][index][key] - fallback['trace'][index][key])
                   for index in range(len(resumed['trace']))
                   for key in ('x', 'xc', 'n', 'H1', 'H2'))
    # The delta-M coupling term is small at this seam but the trajectories are
    # not identical: the coupled path keeps integrating against the
    # synchronized baseline while the fallback loses it entirely.
    assert contrast > 1e-8, contrast


def test_oral_delta_rhs_keeps_the_delta_m_coupling_when_h3_is_zero():
    """Unit guard for the post-dose mode: with ``H3 == 0`` and a distinct
    synchronized baseline the dosed block's derivative still carries the
    delta-M coupling term (``-gain * Delta_M``); with baseline == dosed it
    reduces exactly to the pinned endogenous right-hand side."""
    doses = [dose(START + timedelta(hours=2), 3.0)]
    checkpoint = grid_run(START, START + timedelta(hours=26), doses=doses)['final_checkpoint']
    dosed5 = [checkpoint[key] for key in ('x', 'xc', 'n', 'H1', 'H2')]
    baseline5 = [checkpoint['baseline_state'][key] for key in ('x', 'xc', 'n', 'H1', 'H2')]
    config = melatonin_configuration()
    m0 = melatonin_module.melatonin_drive(baseline5[4], config)
    delta_m = melatonin_module.melatonin_drive(dosed5[4], config) - m0
    assert delta_m != 0.0
    coupled = melatonin_module.rhs_oral_delta(0.0, dosed5 + [0.0], 0.0, config, m0)
    endogenous = melatonin_module.rhs(0.0, dosed5, 0.0, config)
    assert coupled[0] == pytest.approx(endogenous[0] - EXOGENOUS_GAIN_X_PER_HOUR * delta_m)
    assert coupled[1] == pytest.approx(endogenous[1] - EXOGENOUS_GAIN_XC_PER_HOUR * delta_m)
    # The defensive no-dose call (baseline == dosed state) is coupling-free.
    same = melatonin_module.rhs_oral_delta(0.0, dosed5 + [0.0], 0.0, config,
                                           melatonin_module.melatonin_drive(dosed5[4], config))
    assert same[0] == pytest.approx(endogenous[0])
    assert same[1] == pytest.approx(endogenous[1])


def test_post_dose_checkpoint_persists_mode_baseline_and_h3():
    doses = [dose(START + timedelta(hours=2), 3.0)]
    dosed = grid_run(START, START + timedelta(hours=6), doses=doses)
    initial, final = dosed['initial_checkpoint'], dosed['final_checkpoint']
    # The final checkpoint carries the complete post-dose restart state ...
    assert final['oral_active'] is True
    assert set(final['baseline_state']) == {'x', 'xc', 'n', 'H1', 'H2'}
    assert final['H3'] > 0.0
    # ... whose synchronized baseline is not a copy of the dosed state: the
    # delta-M coupling has already pulled the two oscillators apart.
    assert final['baseline_state']['x'] != pytest.approx(final['x'])
    # The initial checkpoint sits before the first dose: pre-dose format
    # (residual H3 zero, no flag, no baseline) so resuming it with the same
    # doses reproduces the pinned pre-dose phase bit-for-bit.
    assert initial['H3'] == 0.0
    assert 'oral_active' not in initial
    assert 'baseline_state' not in initial
    # A resumed run's initial checkpoint restores the persisted pair verbatim.
    seam = START + timedelta(hours=6)
    resumed = api.compute_melatonin(start_utc=iso(seam), end_utc=iso(START + timedelta(hours=9)),
                                    grid_utc=[iso(mark) for mark in hourly_grid(seam,
                                                                               START + timedelta(hours=9))],
                                    light_lux=[0.0] * 3,
                                    light_provenance=['assumed_dark'] * 3,
                                    checkpoint=dosed['final_checkpoint'])
    assert resumed['initial_checkpoint']['oral_active'] is True
    assert resumed['initial_checkpoint']['baseline_state'] == dosed['final_checkpoint']['baseline_state']
    assert resumed['initial_checkpoint']['H3'] == dosed['final_checkpoint']['H3']


def test_post_dose_checkpoint_fields_are_validated_on_resume():
    doses = [dose(START + timedelta(hours=2), 3.0)]
    checkpoint = grid_run(START, START + timedelta(hours=6), doses=doses)['final_checkpoint']
    seam = dt(checkpoint['at_utc'])
    resume_grid = hourly_grid(seam, seam + timedelta(hours=2))

    def resume_with(bad_checkpoint):
        return api.compute_melatonin(start_utc=iso(seam),
                                     end_utc=iso(seam + timedelta(hours=2)),
                                     grid_utc=[iso(mark) for mark in resume_grid],
                                     light_lux=[0.0] * (len(resume_grid) - 1),
                                     light_provenance=['assumed_dark'] * (len(resume_grid) - 1),
                                     checkpoint=bad_checkpoint)

    with pytest.raises(ValueError, match='oral_active must be a boolean'):
        resume_with(dict(checkpoint, oral_active='yes'))
    stripped = {key: value for key, value in checkpoint.items() if key != 'baseline_state'}
    with pytest.raises(ValueError, match='baseline_state'):
        resume_with(stripped)
    with pytest.raises(ValueError, match='baseline_state'):
        resume_with(dict(checkpoint, baseline_state={'x': 1.0}))
    with pytest.raises(TypeError, match='baseline_state values must be numbers'):
        resume_with(dict(checkpoint,
                         baseline_state=dict(checkpoint['baseline_state'], H2='bad')))
    with pytest.raises(ValueError, match='baseline_state requires n in'):
        resume_with(dict(checkpoint,
                         baseline_state=dict(checkpoint['baseline_state'], n=7.0)))


def test_post_dose_checkpoint_hash_is_strictly_verified_on_resume():
    """The recorded ``checkpoint_hash`` is recomputed on resume exactly as
    ``_make_checkpoint`` builds it and strictly compared: any post-dose field
    tampered behind the recorded digest (dosed state, ``H3``, ``oral_active``
    or the synchronized ``baseline_state``) is rejected as stale or corrupted,
    and the post-dose restart state is never accepted without its attesting
    digest. The intact checkpoint still resumes onto the coupled path."""
    doses = [dose(START + timedelta(hours=2), 3.0)]
    checkpoint = grid_run(START, START + timedelta(hours=6), doses=doses)['final_checkpoint']
    seam = dt(checkpoint['at_utc'])
    resume_grid = hourly_grid(seam, seam + timedelta(hours=2))

    def resume_with(bad_checkpoint):
        return api.compute_melatonin(start_utc=iso(seam),
                                     end_utc=iso(seam + timedelta(hours=2)),
                                     grid_utc=[iso(mark) for mark in resume_grid],
                                     light_lux=[0.0] * (len(resume_grid) - 1),
                                     light_provenance=['assumed_dark'] * (len(resume_grid) - 1),
                                     checkpoint=bad_checkpoint)

    for field, value in (('x', checkpoint['x'] + 1e-6), ('xc', checkpoint['xc'] - 1e-6),
                         ('n', checkpoint['n'] + 1e-6),
                         ('H3', checkpoint['H3'] + 1e-6),
                         ('oral_active', False)):
        with pytest.raises(ValueError, match='checkpoint_hash'):
            resume_with(dict(checkpoint, **{field: value}))
    tampered_baseline = dict(checkpoint['baseline_state'],
                             H2=checkpoint['baseline_state']['H2'] + 1e-6)
    with pytest.raises(ValueError, match='checkpoint_hash'):
        resume_with(dict(checkpoint, baseline_state=tampered_baseline))
    # The attesting digest itself is mandatory for the post-dose restart state.
    stripped_hash = {key: value for key, value in checkpoint.items()
                     if key != 'checkpoint_hash'}
    with pytest.raises(ValueError, match='checkpoint_hash'):
        resume_with(stripped_hash)
    # The intact checkpoint resumes onto the coupled path unchanged.
    resumed = resume_with(dict(checkpoint))
    assert resumed['final_checkpoint']['oral_active'] is True
    assert 'baseline_state' in resumed['final_checkpoint']


def test_oral_checkpoint_without_hash_is_rejected_on_resume():
    """Any checkpoint carrying ``H3`` -- the oral compartment's persisted
    sixth state, whatever the post-dose mode -- is never accepted without its
    attesting digest: deleting ``checkpoint_hash`` (with ``oral_active`` and
    ``baseline_state`` gone too) rejects the resume as stale or corrupted."""
    doses = [dose(START + timedelta(hours=2), 3.0)]
    checkpoint = grid_run(START, START + timedelta(hours=6), doses=doses)['final_checkpoint']
    assert checkpoint['H3'] > 0.0
    stripped = {key: value for key, value in checkpoint.items()
                if key not in ('checkpoint_hash', 'oral_active', 'baseline_state')}
    assert 'H3' in stripped and 'checkpoint_hash' not in stripped
    seam = dt(checkpoint['at_utc'])
    resume_grid = hourly_grid(seam, seam + timedelta(hours=2))
    with pytest.raises(ValueError, match='checkpoint_hash'):
        api.compute_melatonin(start_utc=iso(seam), end_utc=iso(seam + timedelta(hours=2)),
                              grid_utc=[iso(mark) for mark in resume_grid],
                              light_lux=[0.0] * (len(resume_grid) - 1),
                              light_provenance=['assumed_dark'] * (len(resume_grid) - 1),
                              checkpoint=stripped)


def test_oral_mode_records_summary_and_boundary():
    result = grid_run(START, END, doses=[dose(START + timedelta(hours=2), 3.0)])
    exogenous = result['provenance']['exogenous']
    assert exogenous['population_defaults'] == {'oral_bioavailability': 0.10,
                                                'blood_volume_liters': 5.0,
                                                'molar_mass_g_per_mol': 232.278}
    assert exogenous['doses']['applied_count'] == 1
    assert exogenous['doses']['applied_total_mg'] == pytest.approx(3.0)
    assert 'no acute hypnotic' in exogenous['boundary']
    assert any('no acute hypnotic' in item for item in result['assumptions'])
    assert result['provenance']['exogenous']['bolus_pM_per_mg'] == pytest.approx(
        PICO_MOLAR_PER_MG, rel=1e-12)


# ---------------------------------------------------------------------------
# 5. End-to-end wiring: pipeline, sleep forecast, reactive review.
# ---------------------------------------------------------------------------

NOW = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)


def _e2e_doses():
    # A single 3 mg dose one hour after the knowledge cutoff.
    return [{'time_utc': iso(NOW + timedelta(hours=1)), 'dose_mg': 3.0}]


def test_pipeline_doses_shift_ump_fields_and_surface_provenance():
    snapshot = habit_snapshot(now=NOW)
    blocks = [opportunity(NOW + timedelta(hours=11), NOW + timedelta(hours=19))]
    base = api.compute(snapshot, blocks, end_utc=iso(NOW + timedelta(days=1)))
    dosed = api.compute(snapshot, blocks, end_utc=iso(NOW + timedelta(days=1)),
                        melatonin_doses=_e2e_doses())
    assert 'exogenous_melatonin' in dosed
    assert 'exogenous_melatonin' not in base
    summary = dosed['exogenous_melatonin']['summary']
    assert summary['exogenous']['doses']['applied_count'] == 1
    assert 'no acute hypnotic' in summary['boundary']
    assert 'population_defaults' in summary['exogenous']
    assert any('no acute hypnotic' in item for item in dosed['assumptions'])
    assert dosed['provenance']['input_hash'] != base['provenance']['input_hash']

    rows_with_shift = [row for row in dosed['trace'] if 'melatonin_phase_shift_hours' in row]
    assert rows_with_shift and len(rows_with_shift) == len(dosed['trace'])
    shifted = [row for row in rows_with_shift if row['melatonin_phase_shift_hours'] != 0.0]
    assert shifted  # the bolus moves the modeled clock after the dose instant
    assert not any('melatonin_phase_shift_hours' in row for row in base['trace'])

    # The combined delta_phi is the wrapped sum of the Forger99 offset and the
    # melatonin shift; SOL follows the combined phase.
    changed = 0
    for base_row, dose_row in zip(base['trace'], dosed['trace']):
        shift = dose_row['melatonin_phase_shift_hours']
        base_offset = base_row['ump_phase_offset_hours']
        dose_offset = dose_row['ump_phase_offset_hours']
        if shift != 0.0 and base_offset is not None and dose_offset is not None:
            residual = ((dose_offset - base_offset - shift + 12.0) % 24.0) - 12.0
            assert residual == pytest.approx(0.0, abs=1e-9)
        if dose_row['ump_sol_min'] != base_row['ump_sol_min']:
            changed += 1
    assert changed > 0
    # Zero-dose equivalence at the pipeline level: [] is byte-identical to None.
    empty = api.compute(snapshot, blocks, end_utc=iso(NOW + timedelta(days=1)),
                        melatonin_doses=[])
    assert empty['trace'] == base['trace']
    assert empty['provenance']['input_hash'] == base['provenance']['input_hash']


def test_input_hash_covers_kernel_and_melatonin_config_but_keeps_the_legacy_default():
    """The input identity covers every output-affecting input: a non-default
    physiology kernel, a non-empty melatonin override and (as before) a
    non-empty dose list each change the input_hash, while default/None
    selections keep the documented legacy payload -- and its recorded hashes
    (the frozen fixtures) -- byte-identical."""
    snapshot = habit_snapshot(now=NOW)
    blocks = [opportunity(NOW + timedelta(hours=11), NOW + timedelta(hours=19))]
    end = iso(NOW + timedelta(days=1))
    default = api.compute(snapshot, blocks, end_utc=end)
    # Default/None selections preserve the legacy identity payload verbatim.
    legacy_payload = {'snapshot': snapshot, 'opportunities': blocks, 'mode': default['mode'],
                      'start_utc': default['evaluation_start_utc'],
                      'end_utc': default['evaluation_end_utc']}
    assert default['provenance']['input_hash'] == digest(legacy_payload)
    for kwargs in ({'melatonin_doses': []}, {'melatonin_config': None},
                   {'kernel': None}, {'kernel': 'ump_vl2021'}):
        variant = api.compute(snapshot, blocks, end_utc=end, **kwargs)
        assert variant['provenance']['input_hash'] == default['provenance']['input_hash']
    # A non-default kernel changes both the computation and the identity.
    other = api.compute(snapshot, blocks, end_utc=end, kernel='dbb84')
    assert other['provenance']['input_hash'] != default['provenance']['input_hash']
    assert api.compute(snapshot, blocks, end_utc=end, kernel='dbb84')[
        'provenance']['input_hash'] == other['provenance']['input_hash']
    # A non-empty melatonin override joins the identity as well.
    configured = api.compute(snapshot, blocks, end_utc=end, melatonin_config={'sigma': 51.0})
    assert configured['provenance']['input_hash'] != default['provenance']['input_hash']
    assert configured['provenance']['input_hash'] == api.compute(
        snapshot, blocks, end_utc=end, melatonin_config={'sigma': 51.0})[
            'provenance']['input_hash']
    # The pre-existing dose extension keeps working unchanged.
    dosed = api.compute(snapshot, blocks, end_utc=end, melatonin_doses=_e2e_doses())
    assert dosed['provenance']['input_hash'] != default['provenance']['input_hash']


def test_integrated_melatonin_block_reports_dosed_trace():
    snapshot = habit_snapshot(now=NOW)
    dosed = api.compute(snapshot, [], end_utc=iso(NOW + timedelta(days=1)),
                        components=['melatonin'], melatonin_doses=_e2e_doses())
    block = dosed['melatonin']
    assert any(point['H3'] > 0.0 for point in block['trace'])
    assert block['provenance']['exogenous']['doses']['applied_count'] == 1
    assert block['provenance']['exogenous']['boundary'] == \
        dosed['exogenous_melatonin']['summary']['boundary']


def test_sleep_expectation_consumes_the_melatonin_phase_shift():
    from app.sleep_model.ump import advance_ump, initial_ump_state
    block_start = datetime(2027, 1, 12, 15, 0, tzinfo=UTC)  # 15:00 UTC onset
    block_end = block_start + timedelta(hours=8)
    state = advance_ump(initial_ump_state(), 16.0, asleep=False)  # awake persona
    base = sleep_expectation(block_start, block_end, state=state)
    shifted = sleep_expectation(block_start, block_end, state=state,
                                melatonin_phase_shift_hours=0.5)
    assert shifted['melatonin_phase_shift_hours'] == pytest.approx(0.5)
    assert base['melatonin_phase_shift_hours'] == 0.0
    assert shifted['sleep_latency_minutes'] != base['sleep_latency_minutes']
    assert (shifted['spontaneous_sleep_duration_hours']
            != base['spontaneous_sleep_duration_hours'])
    assert shifted['cliff_margin_hours'] != base['cliff_margin_hours']


def test_reactive_review_passthrough_consumes_doses():
    snapshot = habit_snapshot(now=NOW)
    onset = NOW + timedelta(hours=11)
    block = opportunity(onset, onset + timedelta(hours=8))
    window = (iso(NOW), iso(NOW + timedelta(days=1)))
    base = reactive_review.review(snapshot, [block], window)
    dosed = reactive_review.review(snapshot, [block], window, melatonin_doses=_e2e_doses())
    assert 'soft_feasibility' in base and 'soft_feasibility' in dosed
    base_offset = base['soft_feasibility']['proposals'][0]['phase_offset_hours']
    dose_offset = dosed['soft_feasibility']['proposals'][0]['phase_offset_hours']
    assert dose_offset != base_offset


def test_reactive_review_offset_equals_nearest_row_shift():
    snapshot = habit_snapshot(now=NOW)
    onset = NOW + timedelta(hours=11)
    block = opportunity(onset, onset + timedelta(hours=8))
    window = (iso(NOW), iso(NOW + timedelta(days=1)))
    model = api.compute(snapshot, [block], end_utc=iso(NOW + timedelta(days=1)),
                        melatonin_doses=_e2e_doses())
    nearest = min(model['trace'], key=lambda row: abs((dt(row['time_utc']) - onset).total_seconds()))
    result = reactive_review.review(snapshot, [block], window, melatonin_doses=_e2e_doses())
    dose_offset = result['soft_feasibility']['proposals'][0]['phase_offset_hours']
    base_offset = reactive_review.review(snapshot, [block], window)[
        'soft_feasibility']['proposals'][0]['phase_offset_hours']
    residual = ((dose_offset - base_offset - nearest['melatonin_phase_shift_hours'] + 12.0) % 24.0) - 12.0
    assert residual == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# 6. Input validation.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('bad_dose_mg', [-0.5, 0, 10.5, float('nan'), float('inf'),
                                         float('-inf'), True, False, '3', None, [3.0]])
def test_invalid_dose_mg_raises(bad_dose_mg):
    event = {'time_utc': iso(START + timedelta(hours=1)), 'dose_mg': bad_dose_mg}
    with pytest.raises((ValueError, TypeError)):
        grid_run(START, END, doses=[event])


def test_boundary_doses_are_accepted():
    low = grid_run(START, END, doses=[dose(START + timedelta(hours=1), 1e-9)])
    assert low['trace'][1]['H3'] > 0.0
    top = grid_run(START, END, doses=[dose(START + timedelta(hours=1), 10.0)])
    assert top['trace'][1]['H3'] == pytest.approx(10.0 * PICO_MOLAR_PER_MG, rel=1e-12)


@pytest.mark.parametrize('bad_time_utc', ['2027-01-05T01:00:00', 'not-a-time', 12345,
                                          None, '2027-13-45T99:00:00Z'])
def test_invalid_dose_time_raises(bad_time_utc):
    event = {'time_utc': bad_time_utc, 'dose_mg': 3.0}
    with pytest.raises(ValueError):
        grid_run(START, END, doses=[event])


@pytest.mark.parametrize('bad_events', [
    'dose', 42, {'time_utc': iso(START), 'dose_mg': 1.0},
    [{'dose_mg': 3.0}],                              # missing time_utc
    [{'time_utc': iso(START)}],                      # missing dose_mg
    [{'time_utc': iso(START), 'dose_mg': 3.0, 'id': 'extra'}],   # unknown key
    ['not-a-mapping'],
    [[iso(START), 3.0]],
])
def test_invalid_dose_structure_raises(bad_events):
    with pytest.raises((ValueError, TypeError)):
        grid_run(START, END, doses=bad_events)


def test_timezone_offsets_normalize_to_the_same_instant():
    """The same instant in another timezone merges with its UTC twin."""
    result = grid_run(START, END, doses=[
        {'time_utc': '2027-01-05T02:00:00+02:00', 'dose_mg': 1.0},
        dose(START, 1.0),
    ])
    assert result['trace'][0]['H3'] == pytest.approx(2.0 * PICO_MOLAR_PER_MG, rel=1e-12)
    summary = result['provenance']['exogenous']['doses']
    assert summary['applied_count'] == 1
    assert summary['merged_same_instant_count'] == 1
