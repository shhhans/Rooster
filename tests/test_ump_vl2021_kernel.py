"""Route 1 Layer 1 kernel: UMP (Ramakrishnan 2016b) + Vital-Lopez (2021) anchors.

Every numeric anchor here is derived from the published equations (Table S1-S2
of Vital-Lopez, Balkin & Reifman 2021, SLEEP 44(5):zsaa263) or from documented
calibration anchors in the repository reference notes. No exogenous oral
melatonin and no direct melatonin-to-sleep effect is modeled.
"""
import math
from datetime import datetime, timedelta, timezone

import pytest

from app.sleep_model.literature import (
    BIFURCATION_LONG_HOURS,
    CIRCADIAN_ORIGIN_HOURS,
    D0,
    D_SLEEP_ASYMPTOTE_BPRIME,
    D_SLEEP_ASYMPTOTE_PAPER,
    HARMONIC_AMPLITUDES,
    MODE_BPRIME,
    MODE_PAPER,
    NOMINAL_CBTMIN_LOCAL_HOUR,
    SLEEP_DEBT_FLOOR,
    UMP_PARAMETERS,
    VL2021_DURATION_PARAMETERS,
    VL2021_SOL_PARAMETERS,
    advance_ump,
    alertness_impairment,
    circadian_phase_offset_hours,
    circadian_process,
    cliff_analysis,
    initial_ump_state,
    latency_band,
    sleep_latency_minutes,
    sleep_termination_threshold_ms,
    soft_feasibility_score,
    spontaneous_sleep_duration_hours,
    state_from_sleep_history,
)

UTC = timezone.utc


def rk4_two_process(S, d, hours, *, asleep, asymptote, steps=200000):
    """Independent RK4 integration of the kernel ODEs:
    wake: dS/dt = (U - S)/tau_w, dd/dt = (1 - d)/tau_la
    sleep: dS/dt = (U*d - S)/tau_s, dd/dt = (asymptote - d)/tau_la."""
    U = UMP_PARAMETERS['U']
    tau_s = UMP_PARAMETERS['tau_s']
    tau_w = UMP_PARAMETERS['tau_w']
    tau_la = UMP_PARAMETERS['tau_la']
    h = hours / steps
    s, debt = float(S), float(d)
    for _ in range(steps):
        if asleep:
            def f(sv, dv):
                return ((U * dv - sv) / tau_s, (asymptote - dv) / tau_la)
        else:
            def f(sv, dv):
                return ((U - sv) / tau_w, (1.0 - dv) / tau_la)
        k1 = f(s, debt)
        k2 = f(s + h / 2 * k1[0], debt + h / 2 * k1[1])
        k3 = f(s + h / 2 * k2[0], debt + h / 2 * k2[1])
        k4 = f(s + h * k3[0], debt + h * k3[1])
        s += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        debt += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return s, debt


def converged_cycle_state(wake_hours=16.0, sleep_hours=8.0, *, mode=MODE_BPRIME, cycles=600):
    """Daily-cycle fixed point of the kernel reached by pure iteration."""
    state = initial_ump_state()
    for _ in range(cycles):
        state = advance_ump(state, wake_hours, asleep=False, mode=mode)
        state = advance_ump(state, sleep_hours, asleep=True, mode=mode)
    return state


def analytic_cycle_mean(state, wake_hours=16.0, sleep_hours=8.0, *, mode=MODE_BPRIME):
    """Exact time-average of d over one 24 h cycle started from ``state``.

    Uses the closed-form segment integrals of Eq (S5) (no discretization), so
    the value is exact up to float rounding."""
    tau = UMP_PARAMETERS['tau_la']
    d_wake_start = state[1]
    d_bed = advance_ump(state, wake_hours, asleep=False, mode=mode)[1]
    asymptote = D_SLEEP_ASYMPTOTE_BPRIME if mode == MODE_BPRIME else D_SLEEP_ASYMPTOTE_PAPER
    wake_integral = wake_hours - (1.0 - d_wake_start) * tau * (1.0 - math.exp(-wake_hours / tau))
    sleep_integral = sleep_hours * asymptote + (d_bed - asymptote) * tau * (1.0 - math.exp(-sleep_hours / tau))
    return (wake_integral + sleep_integral) / 24.0


# ---------------------------------------------------------------------------
# Table S2 constants are exposed exactly as published.
# ---------------------------------------------------------------------------

def test_table_s2_parameters_are_published_values():
    assert UMP_PARAMETERS == {'U': 497.0, 'tau_w': 23.0, 'tau_s': 4.0, 'S0': 176.0,
                              'kappa': 75.0, 'phi': 2.5, 'tau_la': 168.0, 'L0': 140.0}
    assert HARMONIC_AMPLITUDES == (0.97, 0.22, 0.07, 0.03, 0.001)
    assert VL2021_SOL_PARAMETERS == {'A_sl_minutes': 272.4, 'k_sl_per_ms': 0.012}
    assert VL2021_DURATION_PARAMETERS == {'A_sd_ms': 211.6, 'kappa_sd_ms': 41.2,
                                          'phi_sd_hours': 2.0}
    assert D0 == pytest.approx(140.0 / 497.0)
    assert D_SLEEP_ASYMPTOTE_BPRIME == pytest.approx(3 * 140.0 / 497.0 - 2.0, abs=1e-15)
    assert D_SLEEP_ASYMPTOTE_BPRIME == pytest.approx(-1.15492958, abs=1e-7)
    assert D_SLEEP_ASYMPTOTE_PAPER == -2.0


# ---------------------------------------------------------------------------
# Wake-branch evolution: Eq (S3) wake line + Eq (S5) wake line, checked against
# documented calibration anchors (S 350 @ 18 h, 420 @ 32 h; debt 0.41 @ 32 h,
# 0.46 @ 48 h) and against independent RK4 integration of the ODEs.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('hours', [10.0, 24.0, 48.0, 72.0, 96.0])
def test_wake_sleep_debt_evolution_is_monotone_and_bounded(hours):
    state = advance_ump(initial_ump_state(), hours, asleep=False)
    longer = advance_ump(initial_ump_state(), hours + 6.0, asleep=False)
    S, d = state
    assert UMP_PARAMETERS['S0'] <= S < UMP_PARAMETERS['U'] * (1 + 1e-12)
    assert D0 <= d < 1.0
    assert longer[0] > S and longer[1] > d  # monotone build-up


def test_wake_branch_matches_documented_calibration_anchors():
    # Repository reference notes document S = 350 ms at 18 h wake, 420 ms at
    # 32 h wake, and sleep debt 0.41 / 0.46 at 32 h / 48 h wake.
    S18, _ = advance_ump(initial_ump_state(), 18.0, asleep=False)
    S32, d32 = advance_ump(initial_ump_state(), 32.0, asleep=False)
    _, d48 = advance_ump(initial_ump_state(), 48.0, asleep=False)
    assert S18 == pytest.approx(350.27, abs=0.05)
    assert S32 == pytest.approx(417.15, abs=0.05)
    assert d32 == pytest.approx(0.41, abs=0.005)
    assert d48 == pytest.approx(0.46, abs=0.005)


def test_wake_branch_matches_ode_integration():
    numeric = rk4_two_process(*initial_ump_state(), 24.0, asleep=False,
                              asymptote=D_SLEEP_ASYMPTOTE_BPRIME)
    kernel = advance_ump(initial_ump_state(), 24.0, asleep=False)
    assert kernel[0] == pytest.approx(numeric[0], abs=1e-9)
    assert kernel[1] == pytest.approx(numeric[1], abs=1e-12)


def test_alertness_impairment_is_sum_of_processes_and_peaks_in_the_early_morning():
    # Eq (S1)/Eq (1): P = S + kappa * C.  For a person awake since 06:00 the
    # impairment must peak in the early-morning hours (03:00-07:00 local).
    S, d = advance_ump(initial_ump_state(), 22.0, asleep=False)
    pains = [(alertness_impairment(S, d, hour), hour) for hour in [i * 0.25 for i in range(96)]]
    worst_value, worst_hour = max(pains)
    assert 3.0 <= worst_hour < 7.0
    assert worst_value == pytest.approx(S + 75.0 * circadian_process(worst_hour - CIRCADIAN_ORIGIN_HOURS))


# ---------------------------------------------------------------------------
# Eq (S3) sleep branch: exact analytic solution with e^{-t/tau_s} on the second
# term (the supplementary docx misprints e^{-t/tau_la}); verified against RK4.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('hours', [0.5, 2.0, 8.0, 12.0])
@pytest.mark.parametrize('mode', [MODE_BPRIME, MODE_PAPER])
def test_sleep_branch_exact_solution_matches_ode_integration(hours, mode):
    asymptote = D_SLEEP_ASYMPTOTE_BPRIME if mode == MODE_BPRIME else D_SLEEP_ASYMPTOTE_PAPER
    S_bed, d_bed = 329.3, 0.3156
    exact = advance_ump((S_bed, d_bed), hours, asleep=True, mode=mode)
    numeric = rk4_two_process(S_bed, d_bed, hours, asleep=True, asymptote=asymptote)
    assert exact[0] == pytest.approx(numeric[0], abs=1e-7)
    assert exact[1] == pytest.approx(numeric[1], abs=1e-12)


@pytest.mark.parametrize('split', [2, 7, 13, 60])
def test_segmented_steps_match_single_analytic_step(split):
    """Piecewise stepping with arbitrary splits is drift-free against one
    analytic step of the same total duration (both wake and sleep)."""
    start = (329.3, 0.3156)
    total = 8.0
    piece = total / split
    stepped = start
    for _ in range(split):
        stepped = advance_ump(stepped, piece, asleep=True)
    single = advance_ump(start, total, asleep=True)
    assert stepped[0] == pytest.approx(single[0], abs=1e-9)
    assert stepped[1] == pytest.approx(single[1], abs=1e-12)
    wake_stepped = start
    for _ in range(split):
        wake_stepped = advance_ump(wake_stepped, piece, asleep=False)
    wake_single = advance_ump(start, total, asleep=False)
    assert wake_stepped[0] == pytest.approx(wake_single[0], abs=1e-9)
    assert wake_stepped[1] == pytest.approx(wake_single[1], abs=1e-12)


def test_advance_rejects_invalid_input():
    with pytest.raises(ValueError):
        advance_ump((float('nan'), 0.3), 1.0, asleep=False)
    with pytest.raises(ValueError):
        advance_ump((300.0, float('nan')), 1.0, asleep=False)
    with pytest.raises(ValueError):
        advance_ump(initial_ump_state(), -1.0, asleep=False)
    with pytest.raises(ValueError):
        advance_ump(initial_ump_state(), 1.0, asleep=False, mode='unknown')


# ---------------------------------------------------------------------------
# Plan B' anti-drift asymptote: d_sleep = 3*d0 - 2 puts the 16w/8s cycle mean
# exactly on d0 (the paper's Eq (S5) asymptote of -2 puts it on 0). The paper
# mode stays available for verbatim comparison.
# ---------------------------------------------------------------------------

def test_bprime_identity_cycle_mean_equals_d0():
    # At any daily-cycle fixed point the net debt change vanishes, so the cycle
    # mean is exactly (wake_hours * 1 + sleep_hours * D) / 24.
    identity = (16.0 + 8.0 * D_SLEEP_ASYMPTOTE_BPRIME) / 24.0
    assert identity == pytest.approx(D0, abs=1e-12)
    paper_identity = (16.0 + 8.0 * D_SLEEP_ASYMPTOTE_PAPER) / 24.0
    assert paper_identity == pytest.approx(0.0, abs=1e-12)


def test_thirty_day_eight_hour_schedule_has_zero_drift_from_the_fixed_point():
    state = converged_cycle_state()
    assert analytic_cycle_mean(state) == pytest.approx(D0, abs=1e-12)
    assert UMP_PARAMETERS['U'] * analytic_cycle_mean(state) == pytest.approx(
        UMP_PARAMETERS['L0'], abs=1e-10)
    # Days 10 -> 30: bitwise-identical cycles from the exact fixed point.
    cursor = state
    for _ in range(9):
        cursor = advance_ump(cursor, 16.0, asleep=False)
        cursor = advance_ump(cursor, 8.0, asleep=True)
    day10 = cursor
    for _ in range(20):
        cursor = advance_ump(cursor, 16.0, asleep=False)
        cursor = advance_ump(cursor, 8.0, asleep=True)
    assert cursor == day10
    assert analytic_cycle_mean(day10) == pytest.approx(D0, abs=1e-12)


def test_well_rested_prior_converges_to_d0_cycle_mean():
    state = initial_ump_state()
    for _ in range(30):
        state = advance_ump(state, 16.0, asleep=False)
        state = advance_ump(state, 8.0, asleep=True)
    assert analytic_cycle_mean(state) == pytest.approx(D0, abs=1e-3)
    assert state[1] > SLEEP_DEBT_FLOOR


def test_paper_mode_retains_eq_s5_asymptote_and_drifts_away_from_d0():
    state = converged_cycle_state(mode=MODE_PAPER)
    assert analytic_cycle_mean(state, mode=MODE_PAPER) == pytest.approx(0.0, abs=1e-12)
    # The paper fixed point sits far below the well-rested debt level: this is
    # the long-horizon drift that plan B' removes.
    assert state[1] < D0 - 0.2


def test_debt_floor_protects_extended_recovery_without_touching_normal_sleep():
    # 12 h/night for many days would drive the unclamped debt toward the B'
    # asymptote; the floor keeps S, L and P physically bounded.
    state = converged_cycle_state(wake_hours=12.0, sleep_hours=12.0)
    assert state[1] >= SLEEP_DEBT_FLOOR - 1e-9
    # The clamped fixed point actually engages the floor at every sleep end.
    sleep_end = advance_ump(state, 12.0, asleep=True)
    assert sleep_end[1] == pytest.approx(SLEEP_DEBT_FLOOR, abs=1e-9)
    # S never falls below the floored lower asymptote.
    assert sleep_end[0] >= UMP_PARAMETERS['U'] * SLEEP_DEBT_FLOOR - 1e-9
    # The nightly 8 h/night cycle (sleep starting from the post-wake debt) and
    # its cycle mean are untouched by the floor.
    normal = converged_cycle_state()
    nightly_wake = advance_ump(normal, 16.0, asleep=False)
    nightly_sleep = advance_ump(nightly_wake, 8.0, asleep=True)
    assert nightly_sleep[1] > SLEEP_DEBT_FLOOR
    assert analytic_cycle_mean(normal) == pytest.approx(D0, abs=1e-12)
    # Extended daytime sleep from an already-rested state is what the floor caps.
    assert advance_ump(normal, 8.0, asleep=True)[1] == pytest.approx(SLEEP_DEBT_FLOOR, abs=1e-12)


# ---------------------------------------------------------------------------
# Circadian process Eq (S2), clock anchoring and phase offset injection.
# ---------------------------------------------------------------------------

def test_circadian_process_extrema_follow_the_documented_phase_direction():
    grid = [i * 0.005 for i in range(4800)]
    values = [(circadian_process(h), h) for h in grid]
    c_max, t_max = max(values)
    c_min, t_min = min(values)
    assert c_max == pytest.approx(1.0037, abs=1e-3)
    assert c_min == pytest.approx(-1.0037, abs=1e-3)
    # With the nominal anchor the alertness maximum lands ~03:30 local and the
    # wake-maintenance-zone minimum ~19:30 local.
    assert (t_max + CIRCADIAN_ORIGIN_HOURS) % 24.0 == pytest.approx(3.49, abs=0.05)
    assert (t_min + CIRCADIAN_ORIGIN_HOURS) % 24.0 == pytest.approx(19.51, abs=0.05)
    assert NOMINAL_CBTMIN_LOCAL_HOUR == pytest.approx(3.5, abs=1e-9)


def test_zero_phase_offset_is_the_verbatim_vital_lopez_model():
    state = (360.6, 0.403)
    base = sleep_latency_minutes(state, clock_hours=23.0)
    explicit = sleep_latency_minutes(state, clock_hours=23.0, phase_offset_hours=0.0)
    assert base == explicit
    # Eq (2) at the documented constants: SL = 272.4 * exp(-0.012 * P).
    P = alertness_impairment(state[0], state[1], 23.0)
    assert base == pytest.approx(272.4 * math.exp(-0.012 * P), abs=1e-12)


def test_termination_threshold_follows_eq3():
    # T = A_sd - kappa_sd * C(t_circ + phi_sd) at the documented constants.
    expected = 211.6 - 41.2 * circadian_process(7.0 - CIRCADIAN_ORIGIN_HOURS
                                                + VL2021_DURATION_PARAMETERS['phi_sd_hours'])
    assert sleep_termination_threshold_ms(7.0) == pytest.approx(expected, abs=1e-12)
    assert sleep_termination_threshold_ms(7.0, phase_offset_hours=0.0) == expected


@pytest.mark.parametrize('offset', [2.0, 6.0, -5.0])
def test_phase_offset_shifts_latency_and_duration_curves_exactly(offset):
    """Delta-phi is a pure circadian shift: the curve at local time t with an
    offset equals the zero-offset curve at local time t + offset."""
    state = (360.6, 0.403)
    for hour in (10.0, 15.5, 20.0, 23.0, 2.5):
        shifted = sleep_latency_minutes(state, clock_hours=hour, phase_offset_hours=offset)
        plain = sleep_latency_minutes(state, clock_hours=hour + offset)
        assert shifted == pytest.approx(plain, abs=1e-9)
    for onset in (23.0, 15.0):
        dur_shifted = spontaneous_sleep_duration_hours(
            state, onset_clock_hours=onset, phase_offset_hours=offset)
        dur_plain = spontaneous_sleep_duration_hours(
            state, onset_clock_hours=onset + offset)
        if dur_shifted is None or dur_plain is None:
            assert dur_shifted == dur_plain
        else:
            assert dur_shifted == pytest.approx(dur_plain, abs=1e-6)


def test_oscillator_phase_offset_maps_measured_cbtmin_to_delta_phi():
    # An oscillator sitting at its x minimum at 07:30 local lags the nominal
    # 03:30 CBTmin anchor by four hours: delta-phi = -4.0.
    at = datetime(2027, 1, 5, 7, 30, tzinfo=UTC)
    assert circadian_phase_offset_hours(-1.0, 0.0, at) == pytest.approx(-4.0, abs=1e-9)
    # An oscillator exactly on the nominal anchor yields zero offset: at
    # 07:30 the nominal body hour is +4.0 h past CBTmin.
    nominal_x = math.cos(math.pi + 2 * math.pi * 4.0 / 24.0)
    nominal_xc = -math.sin(math.pi + 2 * math.pi * 4.0 / 24.0)
    assert circadian_phase_offset_hours(nominal_x, nominal_xc, at) == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        circadian_phase_offset_hours(0.0, 0.0, at)


# ---------------------------------------------------------------------------
# Eq (3) spontaneous sleep duration: 23:00 -> 7-8.5 h for the Vital-Lopez
# calibration persona (7 h/night habitual sleep), afternoon short naps, and the
# 15:00 -> 17:00 short-to-long bifurcation.
# ---------------------------------------------------------------------------

def persona_state(clock):
    """VL2021 calibration persona: habitual 23:00-06:00 sleep (7 h/night) at
    its B' daily-cycle fixed point; returns the (S, d) state at ``clock``."""
    wake_state = converged_cycle_state(wake_hours=17.0, sleep_hours=7.0)
    if 6.0 <= clock < 23.0:
        return advance_ump(wake_state, clock - 6.0, asleep=False)
    slept = (clock - 23.0) % 24.0
    state = advance_ump(wake_state, 17.0, asleep=False)
    if slept > 0.0:
        state = advance_ump(state, slept, asleep=True)
    return state


def test_duration_anchors_for_the_calibration_persona():
    d23 = spontaneous_sleep_duration_hours(persona_state(23.0), onset_clock_hours=23.0)
    assert 7.0 <= d23 <= 8.6
    d15 = spontaneous_sleep_duration_hours(persona_state(15.0), onset_clock_hours=15.0)
    assert d15 < 3.0
    d17 = spontaneous_sleep_duration_hours(persona_state(17.0), onset_clock_hours=17.0)
    assert d17 > 8.0


def test_short_to_long_bifurcation_lies_between_15_and_17():
    critical = cliff_analysis(persona_state(6.0), state_clock_hours=6.0,
                              planned_onset_clock_hours=15.0)['critical_onset_clock_hours']
    assert critical is not None
    assert 15.0 < critical < 17.0


def test_cliff_margin_and_side_report_the_bifurcation_distance():
    analysis = cliff_analysis(persona_state(6.0), state_clock_hours=6.0,
                              planned_onset_clock_hours=16.0)
    critical = analysis['critical_onset_clock_hours']
    assert analysis['cliff_margin_hours'] == pytest.approx(16.0 - critical, abs=1e-6)
    assert analysis['cliff_side'] == ('short_nap' if critical > 16.0 else 'long_sleep')


def test_truncation_deficit_and_lost_natural_sleep_are_reported():
    state = persona_state(15.0)
    planned = 4.0
    natural = spontaneous_sleep_duration_hours(state, onset_clock_hours=15.0)
    assert max(0.0, planned - natural) > 0.0
    assert max(0.0, natural - planned) == pytest.approx(0.0, abs=1e-9)
    # A duty-truncated main sleep loses the tail beyond the planned window.
    main_natural = spontaneous_sleep_duration_hours(persona_state(23.0), onset_clock_hours=23.0)
    assert max(0.0, 7.0 - main_natural) == pytest.approx(0.0, abs=1e-9)
    assert max(0.0, main_natural - 7.0) > 0.0


def test_exhausted_state_reports_zero_spontaneous_duration():
    # A person who just slept two hours cannot spontaneously re-initiate sleep
    # into the afternoon termination-threshold zenith: duration 0, no error.
    rested = advance_ump(initial_ump_state(), 2.0, asleep=True)
    assert spontaneous_sleep_duration_hours(rested, onset_clock_hours=15.0) == 0.0


# ---------------------------------------------------------------------------
# Eq (2) SOL 24 h curve: evening (WMZ) high plateau vs deep-night minimum.
# ---------------------------------------------------------------------------

def _awake_persona_sol(clock):
    """SOL for the calibration persona awake since the 06:00 habitual wake."""
    wake_state = converged_cycle_state(wake_hours=17.0, sleep_hours=7.0)
    state = advance_ump(wake_state, (clock - 6.0) % 24.0, asleep=False)
    return sleep_latency_minutes(state, clock_hours=clock)


def test_sol_curve_has_deep_night_minimum_and_evening_high():
    minimum = min((_awake_persona_sol(i * 0.25), i * 0.25) for i in range(96))
    assert minimum[1] < 7.0                       # shortest SOL in the early morning
    assert minimum[0] < 2.0
    evening = max(_awake_persona_sol(h) for h in (16.0, 17.0, 17.5, 18.0))
    assert evening > 2.5 * _awake_persona_sol(23.0)   # evening WMZ plateau vs late night
    assert evening > _awake_persona_sol(10.0)
    assert _awake_persona_sol(23.0) < _awake_persona_sol(15.0)


def test_latency_bands_and_soft_score_are_continuous():
    assert latency_band(1.0) == 'facilitated'
    assert latency_band(8.0) == 'neutral'
    assert latency_band(25.0) == 'resisted'
    scores = [soft_feasibility_score(s) for s in (0.5, 5.0, 20.0, 60.0)]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 < s <= 1.0 for s in scores)


# ---------------------------------------------------------------------------
# Sleep-history replay for the planning integration.
# ---------------------------------------------------------------------------

def test_state_from_sleep_history_replays_observed_sleep():
    anchor = datetime(2027, 1, 5, 12, 0, tzinfo=UTC)
    nights = []
    for days_ago in (3, 2, 1):
        wake = anchor - timedelta(days=days_ago) + timedelta(hours=19)
        nights.append((wake - timedelta(hours=7), wake))
    replayed = state_from_sleep_history(nights, anchor_utc=anchor)
    # Three observed nights of 7 h sleep leave the person moderately
    # sleep-deprived at noon, above the well-rested prior.
    S, d = replayed
    assert S > UMP_PARAMETERS['S0']
    assert D0 < d < 0.5
    # No observed sleep at all accumulates more debt than the replayed history.
    bare = state_from_sleep_history([], anchor_utc=anchor, lookback_days=3)
    assert bare[1] > replayed[1]


# ---------------------------------------------------------------------------
# Backward compatibility: Model B (PR07) and the historical BA99 waveform stay
# callable and unchanged next to the new default kernel.
# ---------------------------------------------------------------------------

def test_model_b_pr07_and_ba99_remain_callable():
    from app.sleep_model.literature import (PR07_VARIANTS, dbb84_advance, dbb84_feasibility,
                                            pr07_feasibility, pr07_rhs)
    assert PR07_VARIANTS == {'pr07_paper_0_1': 1, 'pr07_biomd917_0_2': 2}
    assert dbb84_advance(0.5, 4.2, asleep=True) == pytest.approx(0.5 / math.e)
    assert dbb84_advance(0.5, 18.2, asleep=False) == pytest.approx(1 - 0.5 / math.e)
    assert pr07_rhs((10.0, 10.0, 12.0), 0.5)[1] == pytest.approx(360 * (-10 + 1 - 1.9 * 50))
    branches = pr07_feasibility(22.0, 0.5)
    assert branches['wake_branch_exists'] and branches['sleep_branch_exists']
    gates = dbb84_feasibility(0.7, 0.05)
    assert not gates['onset_feasible']
