"""Sleep dynamics using published population parameters, not personal predictions.

The two-process model has separately named original and revised five-harmonic
threshold variants. C is a dimensionless phase proxy, one at modeled
core-body-temperature minimum and zero half a cycle later.
The optional endogenous Breslow oscillator supplies its own phase; an oral
melatonin dose list contributes only the Breslow13 chronobiotic phase shift
(no acute hypnotic or direct melatonin-to-sleep effect is modeled here).

This module is the unified literature contract for Layer 1: the historical
DBB84/PR07 equations below stay importable for research comparison, and the
Route 1 default kernel (UMP, Ramakrishnan 2016b, with the Vital-Lopez 2021
SOL/duration equations and the plan B' anti-drift asymptote) is re-exported
from :mod:`app.sleep_model.ump` at the bottom of this file.
"""
import math
from functools import lru_cache

from scipy.special import expit
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
import numpy as np
from .normalize import dt


#: Single module-level registry of the named PR07 circadian-drive variants:
#: the Phillips & Robinson (2007) paper variant drives the wake-promoting C
#: over [0, 1]; BIOMD0000000917 documents the separately named [0, 2]
#: sensitivity variant. Values are the drive scale/range shared by every
#: PR07 entry point (``pr07_rhs``, ``simulate_pr07``, ``pr07_feasibility``
#: and ``compare_models``); import this mapping instead of rebuilding it.
PR07_VARIANTS = {'pr07_paper_0_1': 1, 'pr07_biomd917_0_2': 2}


def _pr07_wake_drive(homeostat_nM, c_sleep, scale):
    """Fast-subsystem wake drive ``0.19*H - 6.3*C`` at the variant's scale.

    ``c_sleep`` is the [0, 1] sleep-phase projection (one at modeled CBTmin);
    PR07 receives the wake-promoting drive ``scale*(1 - c_sleep)``.
    """
    return .19 * homeostat_nM - 6.3 * scale * (1 - c_sleep)


def threshold_waveform(phase_rad, *, variant='dbb84_original'):
    """Five harmonics aligned to minimum at oscillator phase pi.

    The 1984 original and the opposite-skew 1999 variant are distinct;
    the alignment to oscillator phase is an explicit coupling assumption.
    """
    if not math.isfinite(phase_rad):
        raise ValueError('phase must be finite')
    extrema = {'dbb84_original': (5.2381282278, 1),
               'ba99_revised': (1.0450570794, -1)}
    if variant not in extrema:
        raise ValueError('unknown threshold waveform')
    anchor, sign = extrema[variant]
    theta = anchor + phase_rad - math.pi
    return sign * sum(a * math.sin(i * theta) for i, a in
                      enumerate((0, .97, .22, .07, .03, .001)) if i)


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


def dbb84_feasibility(pressure, circadian, *, phase_rad=None, variant='dbb84_original'):
    """Threshold and margins; circadian=1 at modeled CBT minimum.

    Dimensionless thresholds have mean levels 0.67 and 0.17 and amplitude
    0.12. When phase_rad is supplied, use the named five-harmonic variant;
    otherwise the scalar projection alone cannot recover phase direction and
    the original sinusoidal approximation is used. Feasibility is the
    spontaneous threshold crossing, not a forced-sleep prediction.
    """
    if not math.isfinite(pressure) or not 0 <= pressure <= 1:
        raise ValueError('pressure must be finite and in [0, 1]')
    if not math.isfinite(circadian) or not 0 <= circadian <= 1:
        raise ValueError('circadian must be finite and in [0, 1]')
    modulation = (0.12 * (1 - 2 * circadian) if phase_rad is None else
                  0.12 * threshold_waveform(phase_rad, variant=variant))
    upper, lower = 0.67 + modulation, 0.17 + modulation
    return {'onset_feasible': bool(pressure >= upper), 'onset_margin': float(pressure - upper),
            'maintenance_margin': float(pressure - lower),
            'upper_threshold': float(upper), 'lower_threshold': float(lower)}


def simulate_dbb84(hours, circadian, asleep, *, initial_pressure, phase_angles=None, variant='dbb84_original'):
    """Replay prescribed sleep/wake intervals and report pressure and gates.

    Each boolean in ``asleep`` describes the interval beginning at the
    corresponding grid point. Times are in hours; circadian is one at CBTmin.
    Supply phase_angles to resolve the named five-harmonic waveform.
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
    if phase_angles is not None and len(phase_angles) != len(times):
        raise ValueError('phase grid mismatch')
    result = []
    for i, phase in enumerate(phases):
        angle = None if phase_angles is None else float(phase_angles[i])
        result.append({'pressure': pressure, **dbb84_feasibility(pressure, float(phase), phase_rad=angle, variant=variant)})
        if i < len(asleep):
            pressure = dbb84_advance(pressure, float(times[i + 1] - times[i]), asleep=asleep[i])
    return result


def pr07_rhs(state, circadian, *, variant='pr07_paper_0_1'):
    """PR07 equations 1-5 and table 2; time in hours.

    Voltages V_v and V_m are mV, H is nM, firing rates are s^-1, and the
    circadian drive is dimensionless. Phillips & Robinson, J Biol Rhythms
    22:167-179 (2007), doi:10.1177/0748730406297512, p. 173 uses [0,1].
    BIOMD0000000917 supplies the separately named [0,2] sensitivity variant.
    The 360 factor converts 10 seconds to hours; 3.6 is 0.001 times 3600.
    """
    vv, vm, homeostat = state
    if not all(math.isfinite(x) for x in (vv, vm, homeostat, circadian)):
        raise ValueError('non-finite state or circadian drive')
    bound = PR07_VARIANTS.get(variant)
    if bound is None or not 0 <= circadian <= bound:
        raise ValueError('circadian drive outside variant range')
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


def simulate_pr07(hours, circadian, initial_state, *, rtol=1e-7, atol=1e-9, variant='pr07_paper_0_1'):
    """Integrate PR07 on a supplied circadian grid, returning (V_v,V_m,H).

    ``hours`` is strictly increasing elapsed time in hours. Circadian values
    are linearly interpolated; their allowed range depends on the variant.
    The stiff full system is integrated directly; no wake/sleep state is
    imposed by a schedule. An externally forced sleep episode would require
    an additional specified neural input, which the base model does not give.
    """
    times = np.asarray(hours, dtype=float)
    drive = np.asarray(circadian, dtype=float)
    state = np.asarray(initial_state, dtype=float)
    bound = PR07_VARIANTS.get(variant)
    if (bound is None or times.ndim != 1 or len(times) < 2 or drive.shape != times.shape
            or state.shape != (3,) or not np.isfinite(times).all()
            or not np.isfinite(drive).all() or not np.isfinite(state).all()
            or np.any(np.diff(times) <= 0) or np.any((drive < 0) | (drive > bound))):
        raise ValueError('invalid PR07 integration input')
    sol = solve_ivp(lambda t, y: pr07_rhs(y, float(np.interp(t, times, drive)), variant=variant),
                    (times[0], times[-1]), state, t_eval=times,
                    method='LSODA', rtol=rtol, atol=atol)
    if not sol.success or not np.isfinite(sol.y).all():
        raise ArithmeticError('PR07 integration failed: ' + sol.message)
    return [tuple(map(float, row)) for row in sol.y.T]


def compare_models(trace, *, pr_initial, melatonin_trace=None, pr_variant='pr07_paper_0_1', dbb_variant='dbb84_original'):
    """Run both models on one UTC grid from the existing physiological API.

    If supplied, the endogenous Breslow oscillator replaces the independent
    Forger phase on this grid. For either oscillator (x, xc), C_sleep is
    (1 - x/sqrt(x*x + xc*xc))/2, so C_sleep=1 at modeled x minimum (CBTmin
    convention), while PR07 receives C=scale*(1-C_sleep), with scale 1 for
    the paper variant and 2 for the BIOMD sensitivity variant.
    This phase projection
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
    source = trace if melatonin_trace is None else melatonin_trace
    if all('x' in p and 'xc' in p for p in source):
        angles = [math.atan2(-p['xc'], p['x']) for p in source]
    else:
        angles = None
    dbb = simulate_dbb84(hours, circadian, [point['asleep'] for point in trace[:-1]],
                         initial_pressure=trace[0]['S'], phase_angles=angles, variant=dbb_variant)
    # PR07 C is a wake-promoting drive; the input C above peaks at CBT minimum.
    scale = PR07_VARIANTS.get(pr_variant)
    if scale is None:
        raise ValueError('unknown PR07 variant')
    states = simulate_pr07(hours, [scale * (1 - value) for value in circadian], pr_initial, variant=pr_variant)
    lower, upper = _pr07_switch_drives()
    drives = [_pr07_wake_drive(h, c, scale)
              for (_, _, h), c in zip(states, circadian)]
    return {'time_utc': [point['time_utc'] for point in trace], 'circadian': circadian,
            'oscillator': oscillator, 'dbb84': dbb,
            'pr07': [{'V_v_mV': vv, 'V_m_mV': vm, 'H_nM': h,
                      'onset_feasible': bool(drive > upper),
                      'sleep_branch_exists': bool(drive > lower),
                      'onset_margin_mV': float(drive - upper)}
                     for ((vv, vm, h), drive) in zip(states, drives)],
            'pr07_forcing': 'autonomous'}


def pr07_feasibility(homeostat, circadian, *, variant='pr07_paper_0_1'):
    """Find stable fast-system branches at fixed somnogen and circadian drive.

    Onset is spontaneous when the wake branch no longer exists. Sleep can
    exist in the bistable region but needs a perturbation to leave wake; this
    stationary-branch calculation does not predict a forced transition.
    """
    if (variant not in PR07_VARIANTS or not math.isfinite(homeostat) or homeostat < 0
            or not 0 <= circadian <= PR07_VARIANTS[variant]):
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


# ---------------------------------------------------------------------------
# Route 1 default kernel: UMP (Ramakrishnan 2016b) + Vital-Lopez (2021) with
# the plan B' anti-drift asymptote. The names below are the unified Layer 1
# literature surface; see app/sleep_model/ump.py for the equations, the Eq (S3)
# docx-misprint fix and the B' vs Eq (S5) asymptote comparison.
# ---------------------------------------------------------------------------
from .ump import (  # noqa: E402  (deliberate contract re-exports)
    BIFURCATION_LONG_HOURS,
    CIRCADIAN_ORIGIN_HOURS,
    D0,
    D_MEAN_HABITUAL_BPRIME,
    D_SLEEP_ASYMPTOTE_BPRIME,
    D_SLEEP_ASYMPTOTE_PAPER,
    HABITUAL_SLEEP_HOURS,
    HABITUAL_WAKE_HOURS,
    HARMONIC_AMPLITUDES,
    MCCAULEY2024_SLEEP_INERTIA_PARAMETERS,
    MODE_BPRIME,
    MODE_PAPER,
    NOMINAL_CBTMIN_LOCAL_HOUR,
    P_RESTED_MIN_MS,
    SLEEP_DEBT_FLOOR,
    UMP_KERNEL_LABEL_PREFIX,
    UMP_PARAMETERS,
    VL2021_DURATION_PARAMETERS,
    VL2021_SOL_PARAMETERS,
    advance_sleep_inertia,
    advance_ump,
    alertness_impairment,
    baseline_orbit_hours,
    circadian_phase_offset_hours,
    circadian_process,
    cliff_analysis,
    initial_ump_state,
    kernel_label,
    latency_band,
    local_clock_hours,
    phase_coordinates,
    sample_row_phase_offset,
    sleep_latency_minutes,
    sleep_termination_threshold_ms,
    sleep_inertia_rt_eff,
    soft_feasibility_score,
    spontaneous_sleep_duration_hours,
    state_from_sleep_history,
)
from .entrainment import entrained_baseline, entrained_cbtmin_local_hour, habit_hours  # noqa: E402

# ---------------------------------------------------------------------------
# Layer 1 physiology kernel registry: the default main kernel plus the
# explicit research-comparison selections. ``resolve_layer1_kernel`` is the
# single selection entry point used by the pipeline and the public API; the
# legacy DBB84/BA99 and PR07 selections keep the published-equation comparison
# surfaces callable (see ``compare_models``, ``dbb84_feasibility``,
# ``pr07_feasibility`` above).
# ---------------------------------------------------------------------------
DEFAULT_LAYER1_KERNEL = 'ump_vl2021'

LAYER1_KERNELS = {
    'ump_vl2021': "UMP (Ramakrishnan 2016b) + Vital-Lopez (2021) Eq (2)/(3) with the "
                  "plan B' asymptote; delta_phi injected from the Forger99 oscillator "
                  "against the profile's entrained baseline (default main kernel)",
    'dbb84': 'Daan, Beersma & Borbely (1984) process S with the dbb84_original '
             'five-harmonic thresholds (legacy compatibility kernel)',
    'ba99': 'Daan, Beersma & Borbely (1984) process S with the Borbely & Achermann '
            '(1999) ba99_revised five-harmonic thresholds (legacy compatibility kernel)',
    'pr07': 'Phillips & Robinson (2007) wake-sleep regulatory model integrated on the '
            'shared oscillator trace (research comparison kernel, paper drive variant)',
}


def resolve_layer1_kernel(selection=None):
    """Resolve a Layer 1 kernel selection; ``None`` picks the default main kernel.

    Unknown names are an explicit ``ValueError``; the returned name is one of
    :data:`LAYER1_KERNELS` and is recorded in the compute provenance as
    ``physiology_kernel``."""
    name = DEFAULT_LAYER1_KERNEL if selection is None else selection
    if name not in LAYER1_KERNELS:
        raise ValueError('unknown Layer 1 kernel: ' + str(name)
                         + ' (available: ' + ','.join(sorted(LAYER1_KERNELS)) + ')')
    return name
