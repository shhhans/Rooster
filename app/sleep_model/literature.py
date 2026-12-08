"""Sleep dynamics using published population parameters, not personal predictions.

The DBB84 threshold representation uses the fundamental sinusoid (the 1984
paper also considered a multi-harmonic threshold). C is a dimensionless phase
proxy, one at core-body-temperature minimum and zero half a cycle later.
The optional endogenous Breslow oscillator supplies its own phase; no oral
melatonin dose or direct melatonin-to-sleep effect is modeled here.
"""
import math
from functools import lru_cache

from scipy.special import expit
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
import numpy as np
from .normalize import dt


def dbb84_advance(pressure, hours, *, asleep):
    """1984 Process S, dimensionless; time constants 4.2 h and 18.2 h.

    Daan, Beersma and Borbely, Am J Physiol 246:R161-R183 (1984),
    doi:10.1152/ajpregu.1984.246.2.R161. Asymptotes are 0 and 1.
    """
    if not math.isfinite(pressure) or not 0 <= pressure <= 1:
        raise ValueError('pressure must be finite and in [0, 1]')
    if not math.isfinite(hours) or hours < 0:
        raise ValueError('hours must be finite and nonnegative')
    if asleep:
        return pressure * math.exp(-hours / 4.2)
    return 1 - (1 - pressure) * math.exp(-hours / 18.2)


def dbb84_feasibility(pressure, circadian):
    """Threshold and margins; circadian=1 at modeled CBT minimum.

    Dimensionless thresholds have mean levels 0.67 and 0.17 and sinusoidal
    amplitude 0.12. Feasibility is the spontaneous threshold crossing; it
    does not predict sleep following a forced intervention.
    """
    if not math.isfinite(pressure) or not 0 <= pressure <= 1:
        raise ValueError('pressure must be finite and in [0, 1]')
    if not math.isfinite(circadian) or not 0 <= circadian <= 1:
        raise ValueError('circadian must be finite and in [0, 1]')
    modulation = 0.12 * (1 - 2 * circadian)
    upper, lower = 0.67 + modulation, 0.17 + modulation
    return {'onset_feasible': bool(pressure >= upper), 'onset_margin': float(pressure - upper),
            'maintenance_margin': float(pressure - lower),
            'upper_threshold': float(upper), 'lower_threshold': float(lower)}


def simulate_dbb84(hours, circadian, asleep, *, initial_pressure):
    """Replay prescribed sleep/wake intervals and report pressure and gates.

    Each boolean in ``asleep`` describes the interval beginning at the
    corresponding grid point. Times are in hours; circadian is one at CBTmin.
    """
    times = np.asarray(hours, dtype=float)
    phases = np.asarray(circadian, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or phases.shape != times.shape
            or len(asleep) != len(times) - 1 or not np.isfinite(times).all()
            or not np.isfinite(phases).all() or np.any(np.diff(times) <= 0)
            or np.any((phases < 0) | (phases > 1))
            or any(not isinstance(value, (bool, np.bool_)) for value in asleep)):
        raise ValueError('invalid DBB84 integration input')
    pressure = initial_pressure
    result = []
    for i, phase in enumerate(phases):
        result.append({'pressure': pressure, **dbb84_feasibility(pressure, float(phase))})
        if i < len(asleep):
            pressure = dbb84_advance(pressure, float(times[i + 1] - times[i]), asleep=asleep[i])
    return result


def pr07_rhs(state, circadian):
    """PR07 equations 1-5 and table 2; time in hours.

    Voltages V_v and V_m are mV, H is nM, firing rates are s^-1, and the
    circadian drive is dimensionless. Phillips & Robinson, J Biol Rhythms
    22:167-179 (2007), doi:10.1177/0748730406297512. The 360 factor converts
    the 10-second voltage time constants into hours, while 3600 converts the
    firing-rate unit in the somnogen production term.
    """
    vv, vm, homeostat = state
    if not all(math.isfinite(x) for x in (vv, vm, homeostat, circadian)):
        raise ValueError('non-finite state or circadian drive')
    if not 0 <= circadian <= 1:
        raise ValueError('circadian drive must be in [0, 1]')
    qv = 100 * expit((vv - 10) / 3)
    qm = 100 * expit((vm - 10) / 3)
    return (360 * (-vv - 1.9 * qm - 6.3 * circadian + 0.19 * homeostat),
            360 * (-vm + 1.0 - 1.9 * qv),
            (3.6 * qm - homeostat) / 10.8)


@lru_cache(maxsize=1)
def _pr07_switch_drives():
    """Saddle-node drives for the nominal, fast VLPO/MA subsystem (mV)."""
    def slope(vv):
        qv = 100 * expit((vv - 10) / 3)
        vm = 1 - 1.9 * qv
        qm = 100 * expit((vm - 10) / 3)
        return -1 + 1.9 ** 2 * qv * (1 - qv / 100) * qm * (1 - qm / 100) / 9

    grid = np.linspace(-200, 5, 1026)
    roots = [brentq(slope, a, b) for a, b in zip(grid, grid[1:])
             if slope(a) * slope(b) < 0]
    if len(roots) != 2:
        raise ArithmeticError('PR07 saddle points not resolved')
    drives = []
    for vv in roots:
        qv = 100 * expit((vv - 10) / 3)
        qm = 100 * expit((1 - 1.9 * qv - 10) / 3)
        drives.append(float(vv + 1.9 * qm))
    return tuple(sorted(drives))


def simulate_pr07(hours, circadian, initial_state, *, rtol=1e-7, atol=1e-9):
    """Integrate PR07 on a supplied circadian grid, returning (V_v,V_m,H).

    ``hours`` is strictly increasing elapsed time in hours. Circadian values
    are linearly interpolated, with one meaning maximum wake-promoting input.
    The stiff full system is integrated directly; no wake/sleep state is
    imposed by a schedule. An externally forced sleep episode would require
    an additional specified neural input, which the base model does not give.
    """
    times = np.asarray(hours, dtype=float)
    drive = np.asarray(circadian, dtype=float)
    state = np.asarray(initial_state, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or drive.shape != times.shape
            or state.shape != (3,) or not np.isfinite(times).all()
            or not np.isfinite(drive).all() or not np.isfinite(state).all()
            or np.any(np.diff(times) <= 0) or np.any((drive < 0) | (drive > 1))):
        raise ValueError('invalid PR07 integration input')
    sol = solve_ivp(lambda t, y: pr07_rhs(y, float(np.interp(t, times, drive))),
                    (times[0], times[-1]), state, t_eval=times,
                    method='LSODA', rtol=rtol, atol=atol)
    if not sol.success or not np.isfinite(sol.y).all():
        raise ArithmeticError('PR07 integration failed: ' + sol.message)
    return [tuple(map(float, row)) for row in sol.y.T]


def compare_models(trace, *, pr_initial, melatonin_trace=None):
    """Run both models on one UTC grid from the existing physiological API.

    If supplied, the endogenous Breslow oscillator replaces the independent
    Forger phase on this grid. For either oscillator (x, xc), C_sleep is
    (1 - x/sqrt(x*x + xc*xc))/2, so C_sleep=1 at modeled x minimum (CBTmin
    convention), while PR07 receives C_wake=1-C_sleep. This phase projection
    is an explicit coupling assumption, not a clinically calibrated curve or
    a validated DLMO measurement.
    DBB84 replays the supplied sleep events. PR07 is autonomous; forcing it to
    follow those events would require an independently specified neural input.
    """
    if len(trace) < 2:
        raise ValueError('trace needs at least two points')
    instants = [dt(point['time_utc']) for point in trace]
    hours = [(instant - instants[0]).total_seconds() / 3600 for instant in instants]
    if melatonin_trace is None:
        circadian = [point['C'] for point in trace]
        oscillator = 'Forger99'
    else:
        if len(melatonin_trace) != len(trace) or any(
                dt(left['time_utc']) != right for left, right in zip(melatonin_trace, instants)):
            raise ValueError('melatonin and physiology grids differ')
        circadian = []
        for row in melatonin_trace:
            amplitude = math.hypot(row['x'], row['xc'])
            if amplitude < 1e-3:
                raise ValueError('circadian phase is unavailable')
            circadian.append((1 - row['x'] / amplitude) / 2)
        oscillator = 'Breslow13 endogenous'
    if any(value is None for value in circadian):
        raise ValueError('circadian phase is unavailable')
    dbb = simulate_dbb84(hours, circadian, [point['asleep'] for point in trace[:-1]],
                         initial_pressure=trace[0]['S'])
    # PR07 C is a wake-promoting drive; the input C above peaks at CBT minimum.
    states = simulate_pr07(hours, [1 - value for value in circadian], pr_initial)
    lower, upper = _pr07_switch_drives()
    return {'time_utc': [point['time_utc'] for point in trace], 'circadian': circadian,
            'oscillator': oscillator, 'dbb84': dbb,
            'pr07': [{'V_v_mV': vv, 'V_m_mV': vm, 'H_nM': h,
                      'onset_feasible': bool(.19*h - 6.3*(1-c) > upper),
                      'sleep_branch_exists': bool(.19*h - 6.3*(1-c) > lower),
                      'onset_margin_mV': float(.19*h - 6.3*(1-c) - upper)}
                     for (vv, vm, h), c in zip(states, circadian)],
            'pr07_forcing': 'autonomous'}


def pr07_feasibility(homeostat, circadian):
    """Find stable fast-system branches at fixed somnogen and circadian drive.

    Onset is spontaneous when the wake branch no longer exists. Sleep can
    exist in the bistable region but needs a perturbation to leave wake; this
    stationary-branch calculation does not predict a forced transition.
    """
    if not math.isfinite(homeostat) or homeostat < 0 or not 0 <= circadian <= 1:
        raise ValueError('invalid drive')

    def value(vv):
        qv = 100 * expit((vv - 10) / 3)
        vm = 1 - 1.9 * qv
        qm = 100 * expit((vm - 10) / 3)
        return -vv - 1.9 * qm - 6.3 * circadian + 0.19 * homeostat

    grid = np.linspace(-200, 5, 1026)
    roots = [brentq(value, a, b) for a, b in zip(grid, grid[1:])
             if value(a) * value(b) < 0]
    stable = []
    for vv in roots:
        qv = 100 * expit((vv - 10) / 3)
        vm = 1 - 1.9 * qv
        qm = 100 * expit((vm - 10) / 3)
        slope_v = qv * (1 - qv / 100) / 3
        slope_m = qm * (1 - qm / 100) / 3
        if 1 - 1.9 ** 2 * slope_v * slope_m > 0:
            stable.append((qm, vv, vm, qv))
    stable.sort()
    sleep = next((branch for branch in stable if branch[3] > branch[0]), None)
    wake = next((branch for branch in reversed(stable) if branch[0] > branch[3]), None)
    return {'onset_feasible': sleep is not None and wake is None,
            'sleep_branch_exists': sleep is not None, 'wake_branch_exists': wake is not None,
            'sleep_rate_hz': sleep[0] if sleep else None,
            'wake_rate_hz': wake[0] if wake else None}
