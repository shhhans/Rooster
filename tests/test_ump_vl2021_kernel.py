"""Route 1 Layer 1 kernel: UMP (Ramakrishnan 2016b) + Vital-Lopez (2021) anchors.

Every numeric anchor here is derived from the published equations (Table S1-S2
of Vital-Lopez, Balkin & Reifman 2021, SLEEP 44(5):zsaa263) or from documented
calibration anchors in the repository reference notes. No exogenous oral
melatonin and no direct melatonin-to-sleep effect is modeled.
"""
import math
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from app.sleep_model.api import (advance_ump, alertness_impairment, circadian_phase_offset_hours,
                                 cliff_analysis, entrained_baseline, initial_ump_state,
                                 kernel_label, sleep_expectation, sleep_latency_minutes,
                                 spontaneous_sleep_duration_hours)
from app.sleep_model.contracts import physiological_configuration
from app.sleep_model.literature import (
    BIFURCATION_LONG_HOURS,
    CIRCADIAN_ORIGIN_HOURS,
    D0,
    D_MEAN_HABITUAL_BPRIME,
    D_SLEEP_ASYMPTOTE_BPRIME,
    D_SLEEP_ASYMPTOTE_PAPER,
    HABITUAL_SLEEP_HOURS,
    HABITUAL_WAKE_HOURS,
    HARMONIC_AMPLITUDES,
    MODE_BPRIME,
    MODE_PAPER,
    NOMINAL_CBTMIN_LOCAL_HOUR,
    SLEEP_DEBT_FLOOR,
    UMP_PARAMETERS,
    VL2021_DURATION_PARAMETERS,
    VL2021_SOL_PARAMETERS,
    baseline_orbit_hours,
    circadian_process,
    latency_band,
    sleep_termination_threshold_ms,
    soft_feasibility_score,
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


def converged_cycle_state(wake_hours=HABITUAL_WAKE_HOURS, sleep_hours=HABITUAL_SLEEP_HOURS,
                          *, mode=MODE_BPRIME, cycles=600):
    """Daily-cycle fixed point of the kernel reached by pure iteration."""
    state = initial_ump_state()
    for _ in range(cycles):
        state = advance_ump(state, wake_hours, asleep=False, mode=mode)
        state = advance_ump(state, sleep_hours, asleep=True, mode=mode)
    return state


def analytic_cycle_mean(state, wake_hours=HABITUAL_WAKE_HOURS, sleep_hours=HABITUAL_SLEEP_HOURS,
                        *, mode=MODE_BPRIME):
    """Exact time-average of d over one 24 h cycle started from ``state``.

    Uses the closed-form segment integrals of Eq (S5) (no discretization), so
    the value is exact up to float rounding."""
    tau = UMP_PARAMETERS['tau_la']
    d_wake_start = state[1]
    d_bed = advance_ump(state, wake_hours, asleep=False, mode=mode)[1]
    asymptote = D_SLEEP_ASYMPTOTE_BPRIME if mode == MODE_BPRIME else D_SLEEP_ASYMPTOTE_PAPER
    wake_integral = wake_hours - (1.0 - d_wake_start) * tau * (1.0 - math.exp(-wake_hours / tau))
    sleep_integral = sleep_hours * asymptote + (d_bed - asymptote) * tau * (1.0 - math.exp(-sleep_hours / tau))
    return (wake_integral + sleep_integral) / (wake_hours + sleep_hours)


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
    # Plan B' (Issue #13): the exact closed form that pins the 16w/8s fixed
    # point's 07:00 wake state on d0 (Ramakrishnan 2016b Table 3: S0 = 176 ms,
    # L0 = 140 ms). This fixed-point interpretation is a calibration choice.
    d0 = 140.0 / 497.0
    tau_la = UMP_PARAMETERS['tau_la']
    d_bed = 1.0 - (1.0 - d0) * math.exp(-16.0 / tau_la)
    expected = (d0 - d_bed * math.exp(-8.0 / tau_la)) / (1.0 - math.exp(-8.0 / tau_la))
    assert D_SLEEP_ASYMPTOTE_BPRIME == pytest.approx(expected, rel=0, abs=1e-15)
    assert D_SLEEP_ASYMPTOTE_BPRIME == pytest.approx(-1.05627216, abs=1e-8)
    assert D_MEAN_HABITUAL_BPRIME == pytest.approx((16.0 + 8.0 * expected) / 24.0, abs=1e-15)
    assert D_MEAN_HABITUAL_BPRIME == pytest.approx(0.31457595, abs=1e-8)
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


def test_alertness_impairment_is_sum_of_processes_and_peaks_at_0630_local():
    # Eq (S1)/Eq (1): P = S + kappa * C.  For a fixed state the impairment
    # peaks exactly where C(t) peaks: 06:30 local under the Issue #13 origin
    # calibration (CIRCADIAN_ORIGIN_HOURS = 5.0).
    S, d = advance_ump(initial_ump_state(), 22.0, asleep=False)
    pains = [(alertness_impairment(S, d, hour), hour) for hour in [i * 0.01 for i in range(2400)]]
    worst_value, worst_hour = max(pains)
    assert worst_hour == pytest.approx(6.49, abs=0.05)
    assert worst_value == pytest.approx(S + 75.0 * circadian_process(worst_hour - CIRCADIAN_ORIGIN_HOURS))


# ---------------------------------------------------------------------------
# Eq (S3) sleep branch: exact analytic solution with e^{-t/tau_s} on the second
# term (the supplementary docx misprints e^{-t/tau_la}); verified against RK4.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('hours', [0.5, 2.0, 8.0, 12.0])
@pytest.mark.parametrize('mode', [MODE_BPRIME, MODE_PAPER])
def test_sleep_branch_exact_solution_matches_ode_integration(hours, mode):
    # Sleep-start debt 0.41 is the zsaa263 Fig 5A anchor value; it stays above
    # the protective floor for over 21 h of sleep, so the pure Eq (S3) branch
    # (no floor seam) is what both sides integrate over the tested durations.
    asymptote = D_SLEEP_ASYMPTOTE_BPRIME if mode == MODE_BPRIME else D_SLEEP_ASYMPTOTE_PAPER
    S_bed, d_bed = 329.3, 0.41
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
# Plan B' 07:00-wake fixed-point asymptote (Issue #13): the sleep-branch
# asymptote is the exact closed form that pins the 16w/8s fixed point's 07:00
# wake state on d0 (Issue #13 calibration). The 24 h cycle mean is therefore
# above d0 (D_MEAN_HABITUAL_BPRIME); the paper Eq (S5) value (-2) stays
# available for verbatim comparison.
# ---------------------------------------------------------------------------

def test_bprime_identity_wake_fixed_point_equals_d0():
    # Exact fixed point of the 16w/8s cycle: the 07:00 wake state's debt is
    # d0 to machine precision (the closed form is defined to make it so),
    # while the exact 24 h cycle mean is D_MEAN_HABITUAL_BPRIME.
    d_bed = 1.0 - (1.0 - D0) * math.exp(-16.0 / UMP_PARAMETERS['tau_la'])
    fixed = (D0 - d_bed * math.exp(-8.0 / UMP_PARAMETERS['tau_la'])) \
        / (1.0 - math.exp(-8.0 / UMP_PARAMETERS['tau_la']))
    assert D_SLEEP_ASYMPTOTE_BPRIME == pytest.approx(fixed, abs=1e-15)
    state = converged_cycle_state()
    assert state[1] == pytest.approx(D0, rel=0, abs=1e-12)
    assert analytic_cycle_mean(state) == pytest.approx(D_MEAN_HABITUAL_BPRIME, abs=1e-12)
    paper_identity = (16.0 + 8.0 * D_SLEEP_ASYMPTOTE_PAPER) / 24.0
    assert paper_identity == pytest.approx(0.0, abs=1e-12)


def test_thirty_day_eight_hour_schedule_has_zero_drift_from_the_fixed_point():
    state = converged_cycle_state()
    assert state[1] == pytest.approx(D0, rel=0, abs=1e-12)
    assert analytic_cycle_mean(state) == pytest.approx(D_MEAN_HABITUAL_BPRIME, abs=1e-12)
    # The 07:00 wake state's L lands on the published L0 = 140 ms (S0 = 176 ms).
    assert UMP_PARAMETERS['U'] * state[1] == pytest.approx(UMP_PARAMETERS['L0'], rel=0, abs=1e-10)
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
    assert analytic_cycle_mean(day10) == pytest.approx(D_MEAN_HABITUAL_BPRIME, abs=1e-12)


def test_well_rested_prior_converges_to_the_0700_wake_fixed_point():
    state = initial_ump_state()
    for _ in range(30):
        state = advance_ump(state, 16.0, asleep=False)
        state = advance_ump(state, 8.0, asleep=True)
    assert state[1] == pytest.approx(D0, abs=1e-3)
    assert analytic_cycle_mean(state) == pytest.approx(D_MEAN_HABITUAL_BPRIME, abs=1e-3)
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
    assert analytic_cycle_mean(normal) == pytest.approx(D_MEAN_HABITUAL_BPRIME, abs=1e-12)
    # Extended daytime sleep from an already-rested state is what the floor caps.
    assert advance_ump(normal, 8.0, asleep=True)[1] == pytest.approx(SLEEP_DEBT_FLOOR, abs=1e-12)


# ---------------------------------------------------------------------------
# Circadian process Eq (S2), clock anchoring and phase offset injection.
# ---------------------------------------------------------------------------

def test_circadian_process_extrema_follow_the_published_phase_anchor():
    grid = [i * 0.005 for i in range(4800)]
    values = [(circadian_process(h), h) for h in grid]
    c_max, t_max = max(values)
    c_min, t_min = min(values)
    assert c_max == pytest.approx(1.0037, abs=1e-3)
    assert c_min == pytest.approx(-1.0037, abs=1e-3)
    # Issue #13 calibration (origin 5.0): the alertness maximum lands at
    # ~06:30 local and the wake-maintenance-zone minimum at ~22:30 local,
    # the primary-source anchor (Ramakrishnan 2016b Fig 5B/6B/7B, Vital-Lopez
    # 2021a Fig 2A, Vital-Lopez 2021b p. 3/p. 7).
    assert (t_max + CIRCADIAN_ORIGIN_HOURS) % 24.0 == pytest.approx(6.49, abs=0.05)
    assert (t_min + CIRCADIAN_ORIGIN_HOURS) % 24.0 == pytest.approx(22.51, abs=0.05)
    # The nominal CBTmin anchor is the *biological* core-body-temperature
    # minimum (~03:30-03:46 for entrained 23:00-07:00 habits), deliberately
    # distinct from the UMP C(t) alertness peak at 06:30: P = S + kappa*C
    # worst alertness lags CBTmin by ~2-3 h.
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
    # 03:30 *biological* CBTmin anchor by four hours: delta-phi = -4.0. (This
    # mapping is about the biological CBTmin and is unaffected by the UMP
    # C(t) origin calibration: the two anchors are distinct quantities.)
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
# Issue #13 primary-source hard anchors (Ramakrishnan 2016a p. 3; Vital-Lopez
# 2021b zsab144 p. 3/p. 7; Vital-Lopez 2021a zsaa263 Fig 2A/2C/5). Every value
# is the measured kernel output under the calibrated clock origin (5.0) and
# the 07:00-wake fixed-point B' asymptote, compared against the published
# 1-decimal figures.
# ---------------------------------------------------------------------------

def _habitual_16w8s_wake_state():
    """16w/8s (23:00-07:00) plan-B' fixed point's 07:00 wake state."""
    return converged_cycle_state(wake_hours=16.0, sleep_hours=8.0)


def test_anchor_1_fixed_point_wake_state_is_the_published_well_rested_level():
    # Ramakrishnan 2016b Table 3: S0 = 176 ms, L0 = 140 ms.
    # The recurring 07:00 fixed point is the chosen calibration.
    S, d = _habitual_16w8s_wake_state()
    assert d == pytest.approx(D0, rel=0, abs=1e-12)
    assert UMP_PARAMETERS['U'] * d == pytest.approx(UMP_PARAMETERS['L0'], rel=0, abs=1e-10)
    assert S == pytest.approx(176.19, abs=0.01)  # paper S0 = 176 ms


def test_anchor_2_habitual_waking_peak_impairment_matches_zsab144_p7():
    # zsab144 p. 7: recurring 23:00-07:00 8 h sleep, peak waking impairment
    # 274 ms (paper rounding); measured kernel maximum 272.26 ms.
    wake_state = _habitual_16w8s_wake_state()
    worst = max(alertness_impairment(*advance_ump(wake_state, t, asleep=False), 7.0 + t)
                for t in [i * 0.01 for i in range(1601)])
    assert worst == pytest.approx(272.26, abs=0.05)
    assert worst == pytest.approx(274.0, abs=2.0)


def test_anchor_3_nineteen_hour_wake_impairment_matches_zsab144_p3():
    # zsab144 p. 3: 19 h continuous wake (02:00 local) -> 340 ms (0.06% BAC
    # context); measured 339.6 ms.
    state = advance_ump(_habitual_16w8s_wake_state(), 19.0, asleep=False)
    assert alertness_impairment(*state, 2.0) == pytest.approx(339.6, abs=0.1)
    assert alertness_impairment(*state, 2.0) == pytest.approx(340.0, abs=0.5)


def test_anchor_4_twentyfour_hour_wake_impairment_matches_zsab144_p3():
    # zsab144 p. 3: 24 h continuous wake (07:00 local) -> 460 ms (0.08% BAC
    # context); measured 458.6 ms.
    state = advance_ump(_habitual_16w8s_wake_state(), 24.0, asleep=False)
    assert alertness_impairment(*state, 7.0) == pytest.approx(458.6, abs=0.1)
    assert alertness_impairment(*state, 7.0) == pytest.approx(460.0, abs=1.5)


def test_anchor_5_study_v12_spontaneous_durations_match_zsaa263_fig2c():
    # zsaa263 Fig 2C (Study V12): 32 h awake -> 15:00 onset = 5.1 h;
    # 34 h awake -> 17:00 onset = 13.3 h.
    state32 = advance_ump(_habitual_16w8s_wake_state(), 32.0, asleep=False)
    state34 = advance_ump(_habitual_16w8s_wake_state(), 34.0, asleep=False)
    d15 = spontaneous_sleep_duration_hours(state32, onset_clock_hours=15.0)
    d17 = spontaneous_sleep_duration_hours(state34, onset_clock_hours=17.0)
    assert d15 == pytest.approx(5.09, abs=0.05)
    assert d15 == pytest.approx(5.1, abs=0.1)
    assert d17 == pytest.approx(13.27, abs=0.05)
    assert d17 == pytest.approx(13.3, abs=0.1)


def test_anchor_6_fig5a_pivot_durations_match_zsaa263():
    # zsaa263 Fig 5A (S = 420 ms, d = 0.41): the 17:00 onset sits on the long
    # side of the jump (13.09 h) and the 00:00 onset at 10.05 h.
    d17 = spontaneous_sleep_duration_hours((420.0, 0.41), onset_clock_hours=17.0)
    d00 = spontaneous_sleep_duration_hours((420.0, 0.41), onset_clock_hours=0.0)
    assert d17 == pytest.approx(13.09, abs=0.05)
    assert d00 == pytest.approx(10.05, abs=0.05)


def test_anchor_7_fig5d_boundary_lies_near_s350():
    # zsaa263 Fig 5D (onset 18:00, d = 0.41): the short/long sleep boundary
    # sits near S = 350 ms. Scan for the S whose duration crosses the 6 h
    # bifurcation threshold.
    low, high = 100.0, 500.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        duration = spontaneous_sleep_duration_hours((mid, 0.41), onset_clock_hours=18.0)
        if duration is not None and duration > BIFURCATION_LONG_HOURS:
            high = mid
        else:
            low = mid
    boundary = 0.5 * (low + high)
    assert boundary == pytest.approx(352.7, abs=0.1)
    assert boundary == pytest.approx(350.0, abs=10.0)


def test_anchor_8_fig5g_boundary_lies_near_debt_037():
    # zsaa263 Fig 5G (onset 18:00, S = 420 ms): the short/long sleep boundary
    # sits near debt d = 0.37.
    low, high = 0.0, 0.6
    for _ in range(60):
        mid = 0.5 * (low + high)
        duration = spontaneous_sleep_duration_hours((420.0, mid), onset_clock_hours=18.0)
        if duration is not None and duration > BIFURCATION_LONG_HOURS:
            high = mid
        else:
            low = mid
    boundary = 0.5 * (low + high)
    assert boundary == pytest.approx(0.361, abs=0.001)
    assert boundary == pytest.approx(0.37, abs=0.02)


def test_anchor_9_habitual_night_sol_duration_and_efficiency():
    # Recurring 23:00-07:00 at the 16w/8s fixed point: SOL ~ 11.7 min
    # (<= 15 min neutral band), spontaneous duration ~ 7.990 h (within 41 s
    # of the published 8.00 h: A_sd = 211.6 ms is rounded to 1 decimal), and
    # a night in the 8 h window sleeps (8 h - SOL)/8 h ~ 97.6% efficiently.
    state23 = advance_ump(_habitual_16w8s_wake_state(), 16.0, asleep=False)
    sol = sleep_latency_minutes(state23, clock_hours=23.0)
    duration = spontaneous_sleep_duration_hours(state23, onset_clock_hours=23.0)
    assert sol == pytest.approx(11.7, abs=0.1)
    assert sol <= 15.0
    assert duration == pytest.approx(7.990, abs=0.01)
    # Within ~41 s of the published 8.00 h (A_sd = 211.6 ms is rounded to
    # 1 decimal in the paper, so the exact-threshold value sits just short).
    assert duration == pytest.approx(8.0, abs=0.015)
    efficiency = (8.0 - sol / 60.0) / 8.0 * 100.0
    assert efficiency == pytest.approx(97.6, abs=0.1)


# ---------------------------------------------------------------------------
# Eq (3) spontaneous sleep duration: 23:00 -> 7-8.5 h for the Vital-Lopez
# calibration persona (7 h/night habitual sleep), afternoon short naps, and
# the short-to-long bifurcation.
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
    # 7 h/night persona (23:00-06:00) at its plan-B' cycle fixed point, under
    # the Issue #13 clock calibration: the 23:00 onset sits on the descending
    # side of the Eq (3) threshold zenith (now ~20:30 local), so the
    # higher-debt persona spontaneously extends past its habitual 7 h window
    # (recovery-length sleep), while the afternoon onsets stay on the short
    # side of the bifurcation (~18:25 for this state).
    d23 = spontaneous_sleep_duration_hours(persona_state(23.0), onset_clock_hours=23.0)
    assert d23 == pytest.approx(10.89, abs=0.1)
    assert d23 > 8.0
    d15 = spontaneous_sleep_duration_hours(persona_state(15.0), onset_clock_hours=15.0)
    assert d15 == pytest.approx(3.13, abs=0.1)
    assert d15 < BIFURCATION_LONG_HOURS
    d17 = spontaneous_sleep_duration_hours(persona_state(17.0), onset_clock_hours=17.0)
    assert d17 == pytest.approx(3.34, abs=0.1)
    assert d17 < BIFURCATION_LONG_HOURS


def test_v12_state_bifurcation_lies_between_15_and_17():
    # The published bifurcation anchor (zsaa263 Fig 2C, Study V12): for the
    # 32 h-awake state the 15:00 onset yields a short sleep (5.1 h) and the
    # 17:00 onset a long sleep (13.3 h), so the critical onset must lie
    # between 15:00 and 17:00 local.
    state32 = advance_ump(_habitual_16w8s_wake_state(), 32.0, asleep=False)
    critical = cliff_analysis(state32, state_clock_hours=15.0,
                              planned_onset_clock_hours=15.0)['critical_onset_clock_hours']
    assert critical is not None
    assert 15.0 < critical < 17.0


def test_persona_bifurcation_follows_the_calibrated_threshold_zenith():
    # For the rested 7 h persona the bifurcation follows the Eq (3) threshold
    # zenith (~20:30 local under the calibrated origin): measured critical
    # onset ~18:25.
    critical = cliff_analysis(persona_state(6.0), state_clock_hours=6.0,
                              planned_onset_clock_hours=15.0)['critical_onset_clock_hours']
    assert critical is not None
    assert critical == pytest.approx(18.25, abs=0.1)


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


def test_sol_curve_has_deep_night_minimum_and_evening_wmz_plateau():
    minimum = min((_awake_persona_sol(i * 0.25), i * 0.25) for i in range(96))
    assert minimum[1] < 7.0                       # shortest SOL in the early morning (C peak 06:30)
    assert minimum[0] < 2.0
    # The wake-maintenance-zone plateau follows the calibrated C(t) trough at
    # ~22:30 local: latency peaks in the late evening, far above the
    # deep-night minimum and above afternoon values.
    wmz = max(_awake_persona_sol(i * 0.25) for i in range(76, 92))  # 19:00-22:45
    assert wmz > 4.0 * minimum[0]
    assert _awake_persona_sol(22.5) > _awake_persona_sol(15.0)
    assert _awake_persona_sol(23.0) > _awake_persona_sol(10.0)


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
    from app.sleep_model.api import dbb84_feasibility, pr07_feasibility
    from app.sleep_model.literature import (PR07_VARIANTS, dbb84_advance, pr07_rhs)
    assert PR07_VARIANTS == {'pr07_paper_0_1': 1, 'pr07_biomd917_0_2': 2}
    assert dbb84_advance(0.5, 4.2, asleep=True) == pytest.approx(0.5 / math.e)
    assert dbb84_advance(0.5, 18.2, asleep=False) == pytest.approx(1 - 0.5 / math.e)
    assert pr07_rhs((10.0, 10.0, 12.0), 0.5)[1] == pytest.approx(360 * (-10 + 1 - 1.9 * 50))
    branches = pr07_feasibility(22.0, 0.5)
    assert branches['wake_branch_exists'] and branches['sleep_branch_exists']
    gates = dbb84_feasibility(0.7, 0.05)
    assert not gates['onset_feasible']


# ---------------------------------------------------------------------------
# Sleep expectation outputs (continuous UMP/Vital-Lopez metrics).
# ---------------------------------------------------------------------------

def test_sleep_expectation_reports_continuous_metrics():
    block_start = datetime(2027, 1, 5, 23, 0, tzinfo=UTC)
    block_end = block_start + timedelta(hours=8)
    # A realistic bedtime state: the well-rested prior after a 16 h day.
    state = advance_ump(initial_ump_state(), 16.0, asleep=False)
    result = sleep_expectation(block_start, block_end, state=state)
    for key in ('sleep_latency_minutes', 'latency_band', 'soft_score',
                'spontaneous_sleep_duration_hours', 'planned_hours',
                'unfilled_plan_hours', 'truncation_deficit_hours',
                'onset_clock_hours', 'phase_offset_hours', 'kernel'):
        assert key in result
    assert result['sleep_latency_minutes'] > 0
    assert 0 < result['soft_score'] <= 1
    assert result['planned_hours'] == pytest.approx(8.0)
    natural = result['spontaneous_sleep_duration_hours']
    assert natural is None or natural > 0
    # unfilled_plan_hours: plan beyond the natural sleep; truncation_deficit_hours:
    # natural sleep lost to the window edge (sleep-science truncation deficit).
    assert result['unfilled_plan_hours'] == pytest.approx(
        max(0.0, 8.0 - natural) if natural is not None else 0.0)
    assert result['truncation_deficit_hours'] == pytest.approx(
        max(0.0, natural - 8.0) if natural is not None else None)
    assert result['latency_band'] in ('facilitated', 'neutral', 'resisted')
    assert result['kernel'].startswith('ump-vl2021')


def test_sleep_expectation_deficit_for_over_allocated_nap():
    # A well-rested person in an early-afternoon 4 h block cannot fill it.
    block_start = datetime(2027, 1, 5, 15, 0, tzinfo=UTC)
    rested = advance_ump(initial_ump_state(), 2.0, asleep=True)
    result = sleep_expectation(block_start, block_start + timedelta(hours=4),
                               state=rested)
    assert result['spontaneous_sleep_duration_hours'] == pytest.approx(0.0)
    assert result['unfilled_plan_hours'] == pytest.approx(4.0)
    assert result['truncation_deficit_hours'] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Soft-surface mode labels and named-baseline phase contract.
# ---------------------------------------------------------------------------

def test_soft_surfaces_report_documented_kernel_modes():
    block_start = datetime(2027, 1, 5, 23, 0, tzinfo=UTC)
    state = state_from_sleep_history([], anchor_utc=block_start, lookback_days=0.0)
    direct = sleep_expectation(block_start, block_start + timedelta(hours=8), state=state)
    assert direct['kernel'] == kernel_label(MODE_BPRIME) == 'ump-vl2021-bprime'
    assert sleep_expectation(block_start, block_start + timedelta(hours=8),
                             state=state, mode=MODE_PAPER)['kernel'] == 'ump-vl2021-paper'
    with pytest.raises(ValueError):
        kernel_label('unknown-mode')


def test_circadian_phase_offset_uses_named_baseline_fields():
    profile = {'home_timezone': 'UTC', 'habit_bed_local': '23:00', 'habit_wake_local': '07:00'}
    real_baseline = entrained_baseline(profile, physiological_configuration())
    # A non-indexable namespace exposing only the named EntrainedBaseline fields
    # proves circadian_phase_offset_hours does not rely on positional indexing.
    named_only = SimpleNamespace(
        cbtmin_local_hour=real_baseline.cbtmin_local_hour,
        orbit=real_baseline.orbit,
    )
    hour, x, xc = real_baseline.orbit[0]
    instant = datetime(2000, 1, 1, tzinfo=UTC) + timedelta(hours=float(hour))
    offset = circadian_phase_offset_hours(x, xc, instant, home_timezone='UTC', baseline=named_only)
    assert abs(offset) < 1e-6


# ---------------------------------------------------------------------------
# Thread-safe orbit-index registry under concurrent pipeline lookups.
# ---------------------------------------------------------------------------

def test_orbit_index_registry_is_thread_safe():
    """Concurrent batch orbit lookups never corrupt the cached index registry.

    Threads interleave inserts of short-lived synthetic orbits (forcing dead
    entry sweeps) with queries against one shared orbit; every result must
    stay identical to a single-threaded run with zero exceptions.
    """
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(7)
    count = 16
    hours = np.arange(count) * (24.0 / count)
    wobble = 0.05 * rng.standard_normal((count, 2))
    shared_orbit = np.column_stack([hours, np.cos(hours) + wobble[:, 0],
                                    np.sin(hours) + wobble[:, 1]])
    probes = rng.normal(0.0, 0.6, size=(64, 2))
    xs = probes[:, 0]
    xcs = probes[:, 1]
    expected = baseline_orbit_hours(xs, xcs, shared_orbit)
    errors = []

    def worker(seed):
        local_rng = np.random.default_rng(seed)
        try:
            for _ in range(30):
                wobble = 0.05 * local_rng.standard_normal((count, 2))
                synth = np.column_stack([hours, np.cos(hours) + wobble[:, 0],
                                         np.sin(hours) + wobble[:, 1]])
                synth_result = baseline_orbit_hours(xs, xcs, synth)
                assert np.all(np.isfinite(synth_result))
                shared = baseline_orbit_hours(xs, xcs, shared_orbit)
                assert np.array_equal(shared, expected)
        except Exception as exc:  # collected and re-asserted on the main thread
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))
    assert errors == []
