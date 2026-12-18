"""Exogenous-melatonin (Breslow13 oral ``H3``) channel: contract tests.

Covers the approved Layer 1 capping spec for the oral dose channel:

1. Pharmacokinetics: the pinned bolus conversion (``eps=0.10``, ``V=5.0 L``,
   ``Mw=232.278 g/mol`` -> ~86103.72 pM per mg), the analytic plasma ``H2``
   peak time ``t_peak = ln(betaCP/betaAP)/(betaCP - betaAP) ~ 1.17 h`` (paper
   narrative ~1.2 h / 100 min gelatin capsule), bolus linearity, and the
   two-compartment closed form under the ``a=0`` analytic-clearance channel.
2. PRC direction and dose response: evening / pre-DLMO doses advance the
   modeled clock, morning / biological-night doses delay it, and 3.0 mg shifts
   more than 0.5 mg (Breslow et al. 2013 Figures 4-5; the executable oral
   path carries the documented receptor-coupling sign deviation that makes the
   simulated PRC match the published direction -- see ``DEVIATIONS``).
3. Zero-dose compatibility: ``dose_events=None``/``[]`` reproduce the
   endogenous-only implementation bit-for-bit (``H3 == 0``), including
   checkpoint hashes (golden values captured against the pre-dose build).
4. End-to-end wiring: ``pipeline``/``api.compute``/``sleep_forecast``/
   ``reactive_review`` pass ``melatonin_doses`` through; the melatonin-induced
   ``delta_phi`` shifts the UMP SOL, spontaneous duration and cliff outputs,
   and the exogenous provenance (population defaults, dose summary, the
   no-acute-hypnotic boundary) is surfaced.
5. Input validation: per-dose structure/value/time errors, deterministic
   same-instant merging and out-of-window filtering recorded in provenance.
"""
from copy import deepcopy
from datetime import datetime, timedelta, timezone

import math
import pytest

from app.sleep_model import api
from app.sleep_model import melatonin as melatonin_module
from app.sleep_model.contracts import digest
from app.sleep_model.entrainment import melatonin_phase_offsets
from app.sleep_model.melatonin import (BLOOD_VOLUME_LITERS, MELATONIN_MOLAR_MASS_G_PER_MOL,
                                       ORAL_BIOAVAILABILITY, ORAL_DOSE_MAX_MG,
                                       PICO_MOLAR_PER_MG, melatonin_configuration)
from app.sleep_model.normalize import dt, stamp
from app.sleep_model.sleep_forecast import sleep_expectation
from app.planning import reactive_review
from tests.test_route1_fix1_rework import habit_snapshot, iso, opportunity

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
# 2. PRC direction and dose response (Breslow 2013 Figures 4-5).
# ---------------------------------------------------------------------------

def _prc_shift(dose_instant, mg):
    """Tail phase shift (hours) of a single dark dose against the zero-dose run.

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
    tail = shifts[-48:]  # last 12 h of quarter-hour samples: post-transient shift
    return sum(tail) / len(tail)


def test_evening_dose_advances_and_night_dose_delays():
    advance = _prc_shift(24.0, 3.0)
    delay = _prc_shift(32.5, 3.0)
    # Positive = phase advance (internal clock ahead), the UMP delta_phi sign.
    assert advance > 0.03
    assert delay < -0.02
    # Dose-response: 3.0 mg shifts more than 0.5 mg at the same circadian phase.
    small = _prc_shift(24.0, 0.5)
    assert small > 0.0
    assert advance > small


def test_entrained_helper_reports_direction_and_boundary():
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
    doses = [dose(start + timedelta(hours=24.0), 3.0)]
    shifts, meta = melatonin_phase_offsets(doses, grid_utc=grid, light_lux=lux,
                                           light_provenance=['assumed'] * len(lux))
    assert len(shifts) == len(grid)
    assert all(-12.0 <= value <= 12.0 for value in shifts)
    assert shifts[-1] > 0.03  # evening dose -> advance at the tail
    summary = meta['summary']
    assert summary['melatonin_model_version'] == melatonin_module.MELATONIN_MODEL_VERSION
    assert 'phase' in summary['phase_shift_definition']
    assert 'no acute hypnotic' in summary['boundary']
    assert summary['exogenous']['population_defaults'] == {
        'oral_bioavailability': 0.10, 'blood_volume_liters': 5.0,
        'molar_mass_g_per_mol': 232.278}
    assert summary['exogenous']['doses']['applied_count'] == 1
    with pytest.raises(ValueError, match='dose'):
        melatonin_phase_offsets([], grid_utc=grid, light_lux=lux)


def test_oral_rhs_deviation_is_symmetric_with_tiny_endogenous_drive():
    """The documented receptor-coupling sign deviation: the oral-path RHS
    implements +eta*M / +xi*M (the pinned print has minus signs and simulates
    a PRC antiphase to the paper's Figures 4-5). At endogenous plasma scales
    (H2 ~ pM << Hsat) the two signs agree to far below solver tolerance."""
    config = melatonin_configuration()
    state = (-0.219, -1.22, 0.519, 1.3, 2.6, 0.0)
    base = melatonin_module.rhs(0.0, state[:5], 0.0, config)
    oral = melatonin_module.rhs_oral(0.0, state, 0.0, config)
    for index in range(5):
        assert oral[index] == pytest.approx(base[index], abs=1e-8)
    saturated = (-0.219, -1.22, 0.519, 1.3, 60000.0, 0.0)
    base = melatonin_module.rhs(0.0, saturated[:5], 0.0, config)
    oral = melatonin_module.rhs_oral(0.0, saturated, 0.0, config)
    drive = melatonin_module.melatonin_drive(60000.0, config)
    assert oral[0] - base[0] == pytest.approx(2.0 * config['eta'] * drive / config['kappa'],
                                              rel=1e-9)
    assert oral[1] - base[1] == pytest.approx(2.0 * config['xi'] * drive / config['kappa'],
                                              rel=1e-9)
    assert any('coupling' in deviation for deviation in melatonin_module.DEVIATIONS)


# ---------------------------------------------------------------------------
# 3. Zero-dose compatibility (bit-for-bit against the pre-dose build).
# ---------------------------------------------------------------------------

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
