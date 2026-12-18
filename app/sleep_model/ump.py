"""Unified Model of Performance (UMP) kernel with Vital-Lopez (2021) outputs.

This is the Route 1 Layer 1 default physiological kernel. It implements the
caffeine-free UMP equations exactly as published in Table S1-S2 of the
supplementary material to Vital-Lopez, Balkin & Reifman (2021), "Models for
predicting sleep latency and sleep duration", SLEEP 44(5):zsaa263 (parameters
originate from Ramakrishnan, Wesensten, Balkin & Reifman 2016b, Sleep 39(1)):
Eq (S1) alertness impairment ``P = S + kappa*C``; Eq (S2) the five-harmonic
circadian process; Eq (S3) the piecewise homeostatic process; Eq (S4)
``L(t) = U*d(t)``; Eq (S5) the sleep-debt dynamics; plus the paper's Eq (2)
sleep-onset latency and Eq (3) spontaneous-sleep-duration threshold.

Two deliberate, documented deviations from the printed supplementary text:

1. Eq (S3) sleep-branch misprint. The supplementary docx prints the second
   sleep-branch term as ``(S0 - L0) * e^(-t/tau_LA)``. The exact analytic
   solution of the underlying ODE pair (``dS/dt = (L - S)/tau_s`` with
   ``dL/dt = (L_inf - L)/tau_la``) carries ``e^(-t/tau_S)`` on that term; the
   published coefficient group ``(L0 + 2U) * tau_s / (tau_la - tau_s) *
   (e^(-t/tau_LA) - e^(-t/tau_S))`` is unaffected. This module implements the
   exact ODE solution (verified against numerical integration in
   ``tests/test_ump_vl2021_kernel.py``) and treats the docx exponent as a
   typesetting error.

2. Plan B' anti-drift asymptote (Hans, decided). Eq (S5) drives the sleep debt
   toward ``-2`` during sleep. Under a recurring 16 h-wake / 8 h-sleep cycle
   that puts the exact cycle mean of ``d`` on ``0`` (net debt change vanishes
   over a fixed-point cycle, so ``mean = (16*1 + 8*(-2))/24 = 0``), far below
   the well-rested initial condition ``d0 = L0/U``: multi-month simulations
   drift away from the calibrated state and ``S``/``L``/``P`` collapse to
   unphysical levels. The default ``'bprime'`` mode replaces the sleep-branch
   asymptote with the analytic value ``d_sleep = 3*d0 - 2`` (about -1.15493),
   which places the 16w/8s cycle mean exactly on ``d0`` because
   ``(16*1 + 8*(3*d0 - 2))/24 = d0``. The paper-verbatim asymptote (``-2``)
   remains available as ``'paper'`` mode for benchmark comparison.

On top of the B' asymptote, a protective sleep-debt floor
(``SLEEP_DEBT_FLOOR``, the exact 24 h cycle-mean debt of a hypothetical 8.9 h/
night sleeper) bounds multi-day hypersomnia: the floor never engages for the
8 h/night steady state (which oscillates in [0.247, 0.316]) nor for normal
recovery sleep, and it keeps ``L(t) = U*d(t)`` at or above a physically
reasonable level under extreme over-sleep.

Circadian phase injection: the Forger99 / endogenous Breslow13 engines supply
a real-time internal-phase offset ``delta_phi(t)`` in hours
(``circadian_phase_offset_hours``). The kernel evaluates every circadian
quantity at ``t_circ = local_clock_hours - CIRCADIAN_ORIGIN_HOURS +
delta_phi``. With ``delta_phi = 0`` the kernel is the verbatim Vital-Lopez
(2021) model under the documented nominal anchor: the Eq (S2) waveform with
``phi = +2.5 h`` peaks at ~03:30 local (worst alertness, shortest SOL) and
troughs at ~19:30 local (wake-maintenance zone, longest SOL), and the Eq (3)
termination threshold reaches its evening zenith at ~17:30 local, producing
the published 15:00 -> 17:00 short-nap/long-sleep bifurcation for the
calibration population. The product path anchors delta_phi on the profile's
own entrained equilibrium CBTmin (``app.sleep_model.entrainment``), so any
habitual schedule without travel or light shift reports ``delta_phi = 0`` and
runs the paper model verbatim; real relocations/shifts tilt ``delta_phi``
away from zero with the classic jet-lag sign. The exogenous-melatonin channel
(Breslow13 oral ``H3`` doses) contributes an additional chronobiotic shift
that is summed into ``delta_phi`` when the caller supplies doses; no acute
hypnotic melatonin effect is ever modeled.
"""
import math
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

TWO_PI = 2.0 * math.pi

#: Table S2, caffeine-free UMP parameters for mean PVT response time (ms / h / d).
UMP_PARAMETERS = {
    'U': 497.0,      # ms, upper asymptote of process S
    'tau_w': 23.0,   # h, sleep-pressure time constant during wakefulness
    'tau_s': 4.0,    # h, sleep-pressure time constant during sleep
    'S0': 176.0,     # ms, initial state value of process S
    'kappa': 75.0,   # ms, circadian amplitude
    'phi': 2.5,      # h, Eq (S2) circadian phase
    'tau_la': 168.0, # h (7.0 d), time constant of the sleep-history decay
    'L0': 140.0,     # ms, initial state value of the lower asymptote
}

#: Eq (S2) five-harmonic amplitudes a1..a5.
HARMONIC_AMPLITUDES = (0.97, 0.22, 0.07, 0.03, 0.001)

#: Vital-Lopez (2021) Eq (2) sleep-onset-latency constants.
VL2021_SOL_PARAMETERS = {'A_sl_minutes': 272.4, 'k_sl_per_ms': 0.012}

#: Vital-Lopez (2021) Eq (3) spontaneous-sleep-termination threshold constants.
VL2021_DURATION_PARAMETERS = {'A_sd_ms': 211.6, 'kappa_sd_ms': 41.2, 'phi_sd_hours': 2.0}

#: Well-rested initial sleep debt, Eq (S4)/(S5): d0 = L0 / U = 140 / 497.
D0 = UMP_PARAMETERS['L0'] / UMP_PARAMETERS['U']

#: Sleep-branch debt asymptotes. ``'paper'`` is Eq (S5) verbatim (-2.0);
#: ``'bprime'`` is the decided anti-drift value 3*d0 - 2 (see module docstring).
MODE_PAPER = 'paper'
MODE_BPRIME = 'bprime'
D_SLEEP_ASYMPTOTE_PAPER = -2.0
D_SLEEP_ASYMPTOTE_BPRIME = 3.0 * D0 - 2.0

#: Protective sleep-debt floor: the exact 24 h cycle-mean debt of a
#: hypothetical 8.9 h/night sleeper under plan B' (mean = (W + S*D)/24 with
#: W = 15.1 h, S = 8.9 h). The 8 h/night steady state (debt in [0.247, 0.316])
#: never reaches it; only extreme multi-day over-sleep does.
SLEEP_DEBT_FLOOR = ((24.0 - 8.9) + 8.9 * D_SLEEP_ASYMPTOTE_BPRIME) / 24.0

#: Local-clock anchoring of the Eq (S2) waveform: t_circ = local hours since
#: midnight minus this origin (plus delta_phi). With phi = +2.5 h the waveform
#: maximum then falls at ~03:30 local and its minimum at ~19:30 local.
CIRCADIAN_ORIGIN_HOURS = 2.0

#: Verbatim-paper nominal CBTmin local hour under the anchor above (waveform
#: peak t_circ ~ 1.5 h + origin 2.0 h). This is the *paper* reference point,
#: used when no profile-specific entrained baseline is supplied; the product
#: path passes the profile's own entrained equilibrium CBTmin hour (see
#: ``app.sleep_model.entrainment``) so that any habitual schedule without
#: travel or phase shift yields delta_phi identically 0.
NOMINAL_CBTMIN_LOCAL_HOUR = 3.5

#: Spontaneous duration above which a sleep opportunity is on the "long sleep"
#: side of the Eq (3) bifurcation (short naps terminate within ~1-3 h).
BIFURCATION_LONG_HOURS = 6.0

_U = UMP_PARAMETERS['U']
_TAU_W = UMP_PARAMETERS['tau_w']
_TAU_S = UMP_PARAMETERS['tau_s']
_TAU_LA = UMP_PARAMETERS['tau_la']
_KAPPA = UMP_PARAMETERS['kappa']
_PHI = UMP_PARAMETERS['phi']
_A_SL = VL2021_SOL_PARAMETERS['A_sl_minutes']
_K_SL = VL2021_SOL_PARAMETERS['k_sl_per_ms']
_A_SD = VL2021_DURATION_PARAMETERS['A_sd_ms']
_K_SD = VL2021_DURATION_PARAMETERS['kappa_sd_ms']
_PHI_SD = VL2021_DURATION_PARAMETERS['phi_sd_hours']


def _finite(value, name):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(name + ' must be a finite number')
    return float(value)


def circadian_process(tc_hours):
    """Eq (S2): five-harmonic circadian process ``C`` at circadian time ``tc``.

    ``C(t) = sum_i a_i * sin(i * 2*pi * (t + phi) / 24)`` with
    ``a = (0.97, 0.22, 0.07, 0.03, 0.001)`` and ``phi = 2.5 h``. The argument
    is reduced modulo the 24 h period so that phase-shifted evaluations are
    bitwise identical to the equivalent unshifted one."""
    tc = _finite(tc_hours, 'tc_hours') % 24.0
    total = 0.0
    for i, amplitude in enumerate(HARMONIC_AMPLITUDES, 1):
        total += amplitude * math.sin(i * TWO_PI * (tc + _PHI) / 24.0)
    return total


def local_clock_hours(instant, *, home_timezone='UTC'):
    """Hours since local midnight at ``instant`` in ``home_timezone``."""
    local = instant.astimezone(ZoneInfo(home_timezone))
    return (local.hour + local.minute / 60.0 + local.second / 3600.0
            + local.microsecond / 3.6e9)


def _wrap_pm12(hours):
    """Wrap an hour count into (-12, +12]."""
    return ((hours + 12.0) % 24.0) - 12.0


#: Public alias of the kernel's phase-offset wrap convention, shared with the
#: exogenous-melatonin phase channel so every delta_phi consumer wraps alike.
wrap_pm12 = _wrap_pm12


def _baseline_orbit_hour(x, xc, baseline):
    """Hour-of-day on the entrained baseline orbit nearest to ``(x, xc)``.

    The orbit is an ``(N, 3)`` array of ``(hour_of_day, x, xc)`` samples of
    the converged habitual prior cycle on a uniform minute grid. The nearest
    sample in the ``(x, xc)`` plane is refined by projecting the state onto
    the local orbit tangent, which is exact to first order and -- unlike a
    parabolic fit of the distance -- reads a state sitting exactly on an
    orbit sample back as that sample's own hour with no bias. Reading the
    phase off the baseline orbit (instead of assuming a uniform angular rate
    for the raw ``atan2`` phase) is what makes ``delta_phi`` vanish identically
    on the baseline orbit: the real oscillator's angular velocity varies with
    light, so the raw phase accumulates an O(0.5 h) systematic wobble even on
    the entrained cycle.
    """
    samples = np.asarray(baseline, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 3 or len(samples) < 8:
        raise ValueError('baseline must be an (N, 3) array of (hour, x, xc) orbit samples')
    distances = (samples[:, 1] - x) ** 2 + (samples[:, 2] - xc) ** 2
    index = int(np.argmin(distances))
    count = len(samples)
    hour = float(samples[index, 0])
    following = (index + 1) % count
    previous = (index - 1) % count
    step = ((float(samples[following, 0]) - float(samples[previous, 0])) % 24.0) / 2.0
    if step <= 0.0:
        return hour % 24.0
    speed_x = (float(samples[following, 1]) - float(samples[previous, 1])) / (2.0 * step)
    speedxc = (float(samples[following, 2]) - float(samples[previous, 2])) / (2.0 * step)
    speed_squared = speed_x * speed_x + speedxc * speedxc
    if speed_squared <= 0.0:
        return hour % 24.0
    delta = ((x - float(samples[index, 1])) * speed_x
             + (xc - float(samples[index, 2])) * speedxc) / speed_squared
    # The true nearest point cannot sit further than one grid step from the
    # nearest sample; clamp pathological projections.
    delta = max(-step, min(step, delta))
    return (hour + delta) % 24.0


def circadian_phase_offset_hours(x, xc, at_utc, *, home_timezone='UTC', baseline=None,
                                 nominal_cbtmin_local_hour=None):
    """Real-time internal-phase offset delta_phi (hours) of a Forger99 /
    Breslow13 oscillator state against the nominal entrained anchor.

    ``(x, xc)`` and ``at_utc`` must describe the same instant: the caller
    supplies an oscillator state and the clock time it was sampled at, and
    this function evaluates the local clock only at ``at_utc``.

    The nominal reference point is the CBTmin local hour of a fully entrained
    sleeper. With ``baseline=None`` (verbatim-paper default) it is
    :data:`NOMINAL_CBTMIN_LOCAL_HOUR` (3.5 h), overridable through
    ``nominal_cbtmin_local_hour``. With the profile's entrained equilibrium
    (``baseline`` from :func:`app.sleep_model.entrainment.entrained_baseline`)
    the state is read against that baseline cycle: a habitual schedule under
    no travel and no phase shift gives ``delta_phi(t) == 0``, so the kernel
    degenerates 100% to the verbatim Vital-Lopez (2021) model, while a real
    cross-timezone relocation or light shift produces the classic jet-lag
    offset: negative when the internal clock lags local time (e.g. after
    eastward travel), positive when it runs ahead (e.g. after westward travel).

    The repository convention (``app.sleep_model.simulation``) places the
    modeled CBT minimum at oscillator phase ``atan2(-xc, x) = pi``. Oscillator
    amplitude below 1e-3 is rejected as phase-unavailable, matching the rest
    of the codebase."""
    x = _finite(x, 'x')
    xc = _finite(xc, 'xc')
    if not isinstance(at_utc, datetime):
        raise ValueError('at_utc must be a datetime')
    amplitude = math.hypot(x, xc)
    if amplitude < 1e-3:
        raise ValueError('circadian phase is unavailable')
    local_hour = local_clock_hours(at_utc, home_timezone=home_timezone)
    if baseline is not None:
        # Entrained-baseline anchoring: the state's own hour on the baseline
        # cycle minus the wall-clock hour, so a state living the baseline
        # orbit at wall-clock hour h reads delta_phi = 0 at that same hour.
        orbit_hour = _baseline_orbit_hour(x, xc, baseline.orbit)
        nominal_body_hour = _wrap_pm12(local_hour - baseline.cbtmin_local_hour)
        body_hour = _wrap_pm12(orbit_hour - baseline.cbtmin_local_hour)
        return _wrap_pm12(body_hour - nominal_body_hour)
    nominal = NOMINAL_CBTMIN_LOCAL_HOUR if nominal_cbtmin_local_hour is None \
        else _finite(nominal_cbtmin_local_hour, 'nominal_cbtmin_local_hour')
    phase_rad = math.atan2(-xc, x)
    body_hour = _wrap_pm12((phase_rad - math.pi) / TWO_PI * 24.0)
    nominal_body_hour = _wrap_pm12(local_hour - nominal)
    return _wrap_pm12(body_hour - nominal_body_hour)


def sample_row_phase_offset(row, instant, *, home_timezone='UTC', baseline=None, default=None):
    """Sample ``delta_phi`` (hours) from one trajectory row at its own instant.

    Shared helper for both the physiological pipeline trace annotator and the
    planning-layer reactive review: ``(row['x'], row['xc'])`` and ``instant``
    always come from the same trajectory row, and phase-unavailable rows
    (missing oscillator coordinates or amplitude < 1e-3) return ``default``.
    """
    if row is None or row.get('x') is None or row.get('xc') is None:
        return default
    amplitude = row.get('amplitude')
    if amplitude is not None and amplitude < 1e-3:
        return default
    try:
        return circadian_phase_offset_hours(
            row['x'], row['xc'], instant, home_timezone=home_timezone,
            baseline=baseline)
    except ValueError:
        return default


def initial_ump_state():
    """Well-rested Vital-Lopez initial state ``(S0, d0)`` (S in ms)."""
    return (UMP_PARAMETERS['S0'], D0)


def _sleep_branch(S, d, asymptote, t):
    """Exact Eq (S3) sleep-branch solution at elapsed sleep time ``t``.

    ``L(t) = U * (asymptote + (d - asymptote) * e^(-t/tau_la))`` from Eq (S4)/(S5);
    ``S(t) = L(t) + (S - L0) * e^(-t/tau_s) + (L0 - L_inf) * tau_s/(tau_la -
    tau_s) * (e^(-t/tau_la) - e^(-t/tau_s))`` -- the second term carries
    ``e^(-t/tau_s)`` (docx misprint fix, see module docstring). Returns ``(S, d)``."""
    L_inf = _U * asymptote
    L_seg = _U * d
    e_la = math.exp(-t / _TAU_LA)
    e_s = math.exp(-t / _TAU_S)
    L_t = L_inf + (L_seg - L_inf) * e_la
    S_t = (L_t + (S - L_seg) * e_s
           + (L_seg - L_inf) * (_TAU_S / (_TAU_LA - _TAU_S)) * (e_la - e_s))
    d_t = asymptote + (d - asymptote) * e_la
    return S_t, d_t


def _floor_crossing_time(d, floor, asymptote):
    """Sleep elapsed time at which the debt trajectory first reaches ``floor``."""
    return -_TAU_LA * math.log((floor - asymptote) / (d - asymptote))


def _sleep_homeostat_trajectory(S, d, mode):
    """Exact ``S(t)`` during sleep including the protective-floor split.

    Returns ``(f, t_star)`` where ``f(t)`` is the homeostatic value after ``t``
    hours of sleep and ``t_star`` (or ``None``) is the floor-crossing time."""
    asymptote = _asymptote(mode)
    floor = SLEEP_DEBT_FLOOR if mode == MODE_BPRIME else None
    t_star = None
    if floor is not None and d > floor and asymptote < floor:
        t_star = _floor_crossing_time(d, floor, asymptote)
    clamped_now = floor is not None and d <= floor

    def S_at(t):
        if clamped_now:
            L_floor = _U * floor
            return L_floor + (S - L_floor) * math.exp(-t / _TAU_S)
        if t_star is not None and t > t_star:
            S_star, _ = _sleep_branch(S, d, asymptote, t_star)
            L_floor = _U * floor
            return L_floor + (S_star - L_floor) * math.exp(-(t - t_star) / _TAU_S)
        return _sleep_branch(S, d, asymptote, t)[0]

    return S_at, t_star


def _asymptote(mode):
    if mode == MODE_BPRIME:
        return D_SLEEP_ASYMPTOTE_BPRIME
    if mode == MODE_PAPER:
        return D_SLEEP_ASYMPTOTE_PAPER
    raise ValueError('unknown UMP mode: ' + str(mode))


def advance_ump(state, hours, *, asleep, mode=MODE_BPRIME):
    """Exact one-segment analytic advance of the UMP state ``(S, d)``.

    Wakefulness follows the Eq (S3) wake line and the Eq (S5) wake branch
    (debt toward +1). Sleep follows the exact Eq (S3) sleep branch with the
    mode's debt asymptote; ``'bprime'`` additionally clamps the debt at the
    protective floor with an exact seam split (see module docstring). Arbitrary
    step sizes are drift-free: piecewise stepping matches a single step to
    floating precision."""
    S = _finite(state[0], 'S')
    d = _finite(state[1], 'd')
    hours = _finite(hours, 'hours')
    if hours < 0:
        raise ValueError('hours must be nonnegative')
    asymptote = _asymptote(mode)
    if hours == 0.0:
        return (S, d)
    if not asleep:
        S_t = _U - (_U - S) * math.exp(-hours / _TAU_W)
        d_t = 1.0 - (1.0 - d) * math.exp(-hours / _TAU_LA)
        return (S_t, d_t)
    floor = SLEEP_DEBT_FLOOR if mode == MODE_BPRIME else None
    if floor is not None and d <= floor:
        L_floor = _U * floor
        return (L_floor + (S - L_floor) * math.exp(-hours / _TAU_S), floor)
    if floor is not None and asymptote < floor:
        t_star = _floor_crossing_time(d, floor, asymptote)
        if hours > t_star:
            S_star, _ = _sleep_branch(S, d, asymptote, t_star)
            L_floor = _U * floor
            return (L_floor + (S_star - L_floor) * math.exp(-(hours - t_star) / _TAU_S),
                    floor)
    return _sleep_branch(S, d, asymptote, hours)


def alertness_impairment(S_ms, debt, clock_hours, *, phase_offset_hours=0.0):
    """Eq (S1)/Eq (1): mean PVT response time ``P = S + kappa * C(t_circ)`` in ms.

    ``clock_hours`` are hours since local midnight; ``phase_offset_hours`` is
    the injected internal-phase offset delta_phi(t)."""
    S_ms = _finite(S_ms, 'S_ms')
    debt = _finite(debt, 'debt')
    tc = _finite(clock_hours, 'clock_hours') - CIRCADIAN_ORIGIN_HOURS + phase_offset_hours
    return S_ms + _KAPPA * circadian_process(tc)


def sleep_latency_minutes(state, *, clock_hours, phase_offset_hours=0.0):
    """Vital-Lopez (2021) Eq (2): predicted sleep-onset latency in minutes.

    ``SL = A_sl * exp(-k_sl * P)`` with ``A_sl = 272.4 min`` and
    ``k_sl = 0.012 /ms`` at the state's alertness impairment ``P``."""
    P = alertness_impairment(state[0], state[1], clock_hours,
                             phase_offset_hours=phase_offset_hours)
    return _A_SL * math.exp(-_K_SL * P)


def sleep_termination_threshold_ms(clock_hours, *, phase_offset_hours=0.0):
    """Vital-Lopez (2021) Eq (3): spontaneous-wake threshold
    ``T = A_sd - kappa_sd * C(t_circ + phi_sd)`` in ms at local ``clock_hours``."""
    tc = (_finite(clock_hours, 'clock_hours') - CIRCADIAN_ORIGIN_HOURS
          + _PHI_SD + phase_offset_hours)
    return _A_SD - _K_SD * circadian_process(tc)


def spontaneous_sleep_duration_hours(state, *, onset_clock_hours, phase_offset_hours=0.0,
                                     mode=MODE_BPRIME, max_hours=18.0, grid_hours=0.05):
    """Vital-Lopez (2021) Eq (3): spontaneous sleep duration in hours.

    Sleep ends at the first time the descending homeostatic process touches
    the circadian termination threshold. Returns ``0.0`` when the state is
    already below the threshold at onset and ``None`` when no crossing occurs
    within ``max_hours``. The crossing is resolved by bisection to sub-second
    precision; the scan grid only brackets it."""
    S_at, t_star = _sleep_homeostat_trajectory(_finite(state[0], 'S'),
                                               _finite(state[1], 'd'), mode)

    def gap(t):
        return S_at(t) - sleep_termination_threshold_ms(onset_clock_hours + t,
                                                        phase_offset_hours=phase_offset_hours)

    if gap(0.0) <= 0.0:
        return 0.0
    steps = int(math.ceil(max_hours / grid_hours))
    previous = 0.0
    for index in range(1, steps + 1):
        t = min(index * grid_hours, max_hours)
        if gap(t) <= 0.0:
            lo, hi = previous, t
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if gap(mid) <= 0.0:
                    hi = mid
                else:
                    lo = mid
            return hi
        previous = t
    return None


def cliff_analysis(state, *, state_clock_hours, planned_onset_clock_hours,
                   phase_offset_hours=0.0, mode=MODE_BPRIME, search_hours=24.0,
                   scan_hours=0.25):
    """Bifurcation (cliff) boundary and margin for a planned sleep onset.

    The critical onset is the local clock time at which the predicted
    spontaneous duration crosses ``BIFURCATION_LONG_HOURS`` while the person
    stays awake from ``state`` (wake-branch advance). ``cliff_margin_hours``
    is ``planned_onset - critical_onset`` (negative: short-nap side);
    ``cliff_side`` labels which side of the bifurcation the plan sits on.
    ``None`` values mean no long-sleep onset exists within the search window
    (e.g. a fully rested person), and the margin is reported as such."""
    state_clock_hours = _finite(state_clock_hours, 'state_clock_hours')
    planned = _finite(planned_onset_clock_hours, 'planned_onset_clock_hours')

    def long_sleep_at(onset):
        S_on, d_on = advance_ump(state, onset - state_clock_hours, asleep=False, mode=mode)
        duration = spontaneous_sleep_duration_hours((S_on, d_on), onset_clock_hours=onset,
                                                    phase_offset_hours=phase_offset_hours,
                                                    mode=mode)
        return duration is not None and duration > BIFURCATION_LONG_HOURS

    critical = None
    window_end = state_clock_hours + search_hours
    if long_sleep_at(state_clock_hours):
        # The onset at the state itself already yields long sleep: the
        # bifurcation boundary lies at or before the state clock.
        critical = state_clock_hours
    else:
        cursor = state_clock_hours
        while cursor < window_end - 1e-9:
            nxt = min(cursor + scan_hours, window_end)
            if long_sleep_at(nxt):
                lo, hi = cursor, nxt
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    if long_sleep_at(mid):
                        hi = mid
                    else:
                        lo = mid
                critical = hi
                break
            cursor = nxt
    if critical is None:
        return {'critical_onset_clock_hours': None, 'cliff_margin_hours': None,
                'cliff_side': None}
    margin = planned - critical
    return {'critical_onset_clock_hours': critical, 'cliff_margin_hours': margin,
            'cliff_side': 'long_sleep' if margin >= 0 else 'short_nap'}


def state_from_sleep_history(sleep_intervals, *, anchor_utc, initial=None,
                             lookback_days=4.0, mode=MODE_BPRIME):
    """Replay the UMP state over observed sleep history up to ``anchor_utc``.

    ``sleep_intervals`` are ``(start, end)`` datetime pairs (overlaps are
    merged). Everything outside sleep is wakefulness; the replay starts at
    ``anchor - lookback_days`` from the well-rested prior. This is the
    planning-layer bridge: the UMP kernel owns its own state, separate from
    the DBB84 process-S pipeline."""
    start = anchor_utc - timedelta(days=lookback_days)
    state = tuple(initial) if initial is not None else initial_ump_state()
    intervals = []
    for a, b in sorted(sleep_intervals, key=lambda pair: pair[0]):
        a, b = max(a, start), min(b, anchor_utc)
        if a >= b:
            continue
        if intervals and a <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], b))
        else:
            intervals.append((a, b))
    cursor = start
    for a, b in intervals:
        if a > cursor:
            state = advance_ump(state, (a - cursor).total_seconds() / 3600.0,
                                asleep=False, mode=mode)
        state = advance_ump(state, (b - a).total_seconds() / 3600.0,
                            asleep=True, mode=mode)
        cursor = b
    if cursor < anchor_utc:
        state = advance_ump(state, (anchor_utc - cursor).total_seconds() / 3600.0,
                            asleep=False, mode=mode)
    return state


def latency_band(minutes):
    """Interpretable SOL band: 'facilitated' (<= 5 min), 'neutral' (<= 15),
    'resisted' (longer). Continuous SOL stays the primary signal."""
    if minutes <= 5.0:
        return 'facilitated'
    if minutes <= 15.0:
        return 'neutral'
    return 'resisted'


def soft_feasibility_score(minutes):
    """Continuous soft-feasibility score in (0, 1] from a SOL in minutes:
    ``1 / (1 + SOL / 10)`` -- 1.0 at instant onset, 0.5 at 10 min, decaying
    smoothly without thresholds."""
    return 1.0 / (1.0 + _finite(minutes, 'minutes') / 10.0)


#: Prefix of the UMP kernel label reported by the soft surfaces
#: (``sleep_expectation`` / ``assess_soft_feasibility`` / pipeline provenance).
UMP_KERNEL_LABEL_PREFIX = 'ump-vl2021-'


def kernel_label(mode=MODE_BPRIME):
    """Kernel label for a UMP debt-asymptote mode (e.g. ``ump-vl2021-bprime``)."""
    if mode not in (MODE_BPRIME, MODE_PAPER):
        raise ValueError('unknown UMP mode: ' + str(mode))
    return UMP_KERNEL_LABEL_PREFIX + mode
