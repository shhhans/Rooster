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

2. Plan B' 07:00-wake fixed-point asymptote (Hans, decided; Issue #13 calibration).
   Eq (S5) drives the sleep debt toward ``-2`` during sleep. Under a recurring
   16 h-wake / 8 h-sleep cycle that puts the exact cycle mean of ``d`` on ``0``
   (net debt change vanishes over a fixed-point cycle, so
   ``mean = (16*1 + 8*(-2))/24 = 0``), far below the well-rested initial
   condition ``d0 = L0/U``: multi-month simulations drift away from the
   calibrated state and ``S``/``L``/``P`` collapse to unphysical levels. The
   default ``'bprime'`` mode replaces the sleep-branch asymptote with the
   exact closed form that pins the 16w/8s fixed point's **07:00 wake state**
   (the state right after the recurring 8 h baseline night) identically on the
   reference level. Ramakrishnan et al. (2016b), Table 3, reports
   ``S0 = 176 ms`` and ``L0 = 140 ms`` (``d0 = L0/U = 140/497``);
   Ramakrishnan et al. (2016a), p. 3, describes initializing validation
   studies from the end of an 8 h baseline. Pinning this reference at the
   recurring 07:00 wake state is the chosen calibration, not a stated
   steady-state identity in the paper. Solving the wake branch from ``d0`` for the
   16 h day and requiring the 8 h sleep segment to land back on ``d0`` gives
   ``d_bed = 1 - (1 - d0) e^(-16/tau_la)`` and
   ``d_sleep = (d0 - d_bed e^(-8/tau_la)) / (1 - e^(-8/tau_la))``
   (about -1.056272), with the exact 16w/8s 24 h cycle mean exposed as
   ``D_MEAN_HABITUAL_BPRIME = (16 + 8*d_sleep)/24`` (about 0.314576). The
   paper-verbatim asymptote (``-2``) remains available as ``'paper'`` mode for
   benchmark comparison.

On top of the B' asymptote, a protective sleep-debt floor
(``SLEEP_DEBT_FLOOR``, the linear 24 h cycle-mean debt estimate of a
hypothetical 8.9 h/night sleeper) bounds multi-day hypersomnia: the floor never engages for the
8 h/night steady state (which oscillates in [d0, d_bed] =
[0.28169, 0.34694], above the floor 0.23747) nor for normal recovery sleep,
and it keeps ``L(t) = U*d(t)`` at or above a physically reasonable level under
extreme over-sleep.

Circadian phase injection: the Forger99 / endogenous Breslow13 engines supply
a real-time internal-phase offset ``delta_phi(t)`` in hours
(``circadian_phase_offset_hours``). The kernel evaluates every circadian
quantity at ``t_circ = local_clock_hours - CIRCADIAN_ORIGIN_HOURS +
delta_phi``. With ``CIRCADIAN_ORIGIN_HOURS = 5.0`` (Issue #13 calibration) and
``delta_phi = 0`` the kernel is the verbatim Vital-Lopez (2021) model under
the primary-source anchor: ``C(t_circ)`` is equivalent to
``sum_i a_i sin(i * 2*pi * (h - 2.5) / 24)`` in local hours ``h``, the Eq (S2)
waveform peaks at ~06:30 local (worst alertness, shortest SOL) and troughs at
~22:30 local (wake-maintenance zone, longest SOL), and the Eq (3) termination
threshold reaches its evening zenith at ~20:30 local -- together reproducing
the published hard anchors (``zsab144`` p. 3 ``340 ms`` @ 19 h wake / 02:00,
``460 ms`` @ 24 h wake / 07:00, p. 7 ``274 ms`` waking peak; ``zsaa263``
Fig 2A/Fig 5-6 bifurcations) within rounding. **This UMP alertness peak is a
different quantity from the biological core-body-temperature minimum**: the
entrained Forger99 CBTmin for 23:00-07:00 habits sits at ~03:30-03:46 local
(``NOMINAL_CBTMIN_LOCAL_HOUR`` and ``app.sleep_model.entrainment``), and
``P = S + kappa*C`` worst alertness lags CBTmin by ~2-3 h. The product path
anchors delta_phi on the profile's own entrained equilibrium CBTmin
(``app.sleep_model.entrainment``), so any habitual schedule without travel or
light shift reports ``delta_phi = 0`` and runs the paper model verbatim; real
relocations/shifts tilt ``delta_phi`` away from zero with the classic jet-lag
sign. The exogenous-melatonin channel (Breslow13 oral ``H3`` doses)
contributes an additional chronobiotic shift that is summed into
``delta_phi`` when the caller supplies doses; no acute hypnotic melatonin
effect is ever modeled.
"""
import math
import threading
import weakref
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
from scipy.spatial import cKDTree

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

#: McCauley et al. (2024), J Theor Biol 590:111851 (``mccauley2024biomathematical``)
#: Table 2 sleep-inertia parameters for the PVT scale are defined together with
#: the model-derived ``p_f`` calibration in
#: :data:`MCCAULEY2024_SLEEP_INERTIA_PARAMETERS` below: decay rate constant
#: ``nu = 1.37 h^-1`` (time constant ``tau = 0.73 h``, half-life
#: ``t_0.5 = 0.51 h``), dynamic asymptote scaling ``gamma = 0.71``, additive
#: scaling ``xi_h = 1.09`` (PVT), and metric floor ``p_f`` calibrated to the
#: rested UMP cycle's 24 h minimum alertness (see
#: :func:`_rested_cycle_minimum_alertness_ms`). The overlay is opt-in
#: (``enable_sleep_inertia`` flag, default off) and does not retune any UMP
#: homeostat parameter.

#: Well-rested initial sleep debt, Eq (S4)/(S5): d0 = L0 / U = 140 / 497.
#: Ramakrishnan et al. (2016b), Table 3, reports S0 = 176 ms and L0 = 140 ms;
#: this calibration assigns d0 to the recurring 07:00 wake state.
D0 = UMP_PARAMETERS['L0'] / UMP_PARAMETERS['U']

#: Sleep-branch debt asymptotes. ``'paper'`` is Eq (S5) verbatim (-2.0);
#: ``'bprime'`` is the decided 07:00-wake fixed-point closed form (see module
#: docstring): the 16 h wake branch started from d0 ends at
#: ``d_bed = 1 - (1 - d0) * exp(-16/tau_la)``, and the 8 h sleep asymptote is
#: the exact value that returns that state to ``d0`` at 07:00:
#: ``(d0 - d_bed * exp(-8/tau_la)) / (1 - exp(-8/tau_la))`` (about -1.056272).
MODE_PAPER = 'paper'
MODE_BPRIME = 'bprime'
D_SLEEP_ASYMPTOTE_PAPER = -2.0

#: Habitual 16 h-wake / 8 h-sleep reference cycle. The plan-B' asymptote and
#: its cycle mean are calibrated on this schedule's 07:00 wake state (Issue
#: #13); the benchmark and test helpers reuse these exports instead of
#: restating the 16.0 / 8.0 literals.
HABITUAL_WAKE_HOURS = 16.0
HABITUAL_SLEEP_HOURS = 8.0

_D_BED_HABITUAL_BPRIME = 1.0 - (1.0 - D0) * math.exp(-HABITUAL_WAKE_HOURS / UMP_PARAMETERS['tau_la'])
D_SLEEP_ASYMPTOTE_BPRIME = (D0 - _D_BED_HABITUAL_BPRIME
                            * math.exp(-HABITUAL_SLEEP_HOURS / UMP_PARAMETERS['tau_la'])) \
    / (1.0 - math.exp(-HABITUAL_SLEEP_HOURS / UMP_PARAMETERS['tau_la']))

#: Exact 24 h cycle-mean debt of the 16w/8s plan-B' fixed point: the wake
#: branch sits on d0 at 07:00 and rises during the day, so the cycle mean is
#: above d0 (about 0.314576) even though every 07:00 wake state is exactly d0.
D_MEAN_HABITUAL_BPRIME = (HABITUAL_WAKE_HOURS
                          + HABITUAL_SLEEP_HOURS * D_SLEEP_ASYMPTOTE_BPRIME) \
    / (HABITUAL_WAKE_HOURS + HABITUAL_SLEEP_HOURS)

#: Protective sleep-debt floor: the linear 24 h cycle-mean debt estimate of a
#: hypothetical 8.9 h/night sleeper under plan B', ``(W + S * D) / 24`` with
#: W = 15.1 h, S = 8.9 h and D the plan-B' sleep asymptote. The linear
#: weighting coincides with the exact exponential cycle mean only when
#: W = 2S (the 16w/8s reference cycle); for 15.1w/8.9s the exact analytic
#: mean is about 0.26958 while this linear estimate is about 0.23747. The
#: 8 h/night steady state (debt in [d0, d_bed] = [0.28169, 0.34694]) never
#: reaches it; only extreme multi-day over-sleep does.
SLEEP_DEBT_FLOOR = ((24.0 - 8.9) + 8.9 * D_SLEEP_ASYMPTOTE_BPRIME) / 24.0

#: Local-clock anchoring of the Eq (S2) waveform: t_circ = local hours since
#: midnight minus this origin (plus delta_phi). With phi = +2.5 h the waveform
#: maximum then falls at ~06:30 local and its minimum at ~22:30 local, the
#: primary-source anchor (Ramakrishnan 2016b Fig 5B/6B/7B, Vital-Lopez 2021a
#: Fig 2A, Vital-Lopez 2021b p. 3/p. 7): ``C(t_circ)`` at ``delta_phi = 0`` is
#: equivalent to ``sum_i a_i sin(i * 2*pi * (h - 2.5) / 24)`` in local hours
#: ``h``. Issue #13 calibration (previously 2.0, which put the peak 3 h early).
CIRCADIAN_ORIGIN_HOURS = 5.0

#: Nominal *biological* CBTmin local hour of the fully entrained reference
#: sleeper (Forger99 entrainment for 23:00-07:00 habits lands at ~03:46;
#: the verbatim-paper nominal anchor is 3.5). This
#: is deliberately NOT the UMP ``C(t)`` alertness peak (06:30 local with the
#: origin above): ``P = S + kappa*C`` worst alertness lags biological CBTmin by
#: ~2-3 h, so the two anchors must never be conflated. This constant is the
#: *paper* reference point for ``circadian_phase_offset_hours`` with
#: ``baseline=None`` (oscillator-state-to-delta_phi mapping); the product path
#: passes the profile's own entrained equilibrium CBTmin hour (see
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


#: Oscillator amplitude floor below which the phase ``(x, xc)`` carries is
#: treated as unavailable. Shared by the scalar phase reader, the batch orbit
#: lookup filter and the pipeline's batch precompute so all three agree on
#: exactly which rows are phase-available.
PHASE_AMPLITUDE_FLOOR = 1e-3


def phase_coordinates(x, xc):
    """Return ``(float(x), float(xc))`` when the state is phase-available.

    Single shared availability predicate for the phase readers: a state is
    phase-available when both coordinates convert to finite floats and the
    oscillator amplitude ``hypot(x, xc)`` reaches ``PHASE_AMPLITUDE_FLOOR``
    (the 1e-3 floor used across the codebase). Returns ``None`` for missing,
    non-numeric, non-finite or sub-floor-amplitude states; callers either
    skip such rows (the pipeline's batch precompute) or fall back to their
    default (``sample_row_phase_offset``).
    """
    try:
        fx, fxc = float(x), float(xc)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(fx) and math.isfinite(fxc)) \
            or math.hypot(fx, fxc) < PHASE_AMPLITUDE_FLOOR:
        return None
    return fx, fxc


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


#: Pre-indexed nearest-point structures per baseline orbit. numpy arrays are
#: unhashable, so the registry is keyed by ``id(orbit)`` with a live weak
#: reference guard: an entry only matches while that exact orbit object is
#: alive, and a dead entry (or an id reused by a new array) is replaced.
#: Every read, insert and dead-entry sweep of this registry happens under
#: ``_ORBIT_INDEXES_LOCK``: the pipeline's annotation path runs on FastAPI's
#: sync worker threadpool, so concurrent ``_orbit_index`` calls are the normal
#: case, and an unsynchronized sweep once the registry grows past the
#: threshold below raised ``RuntimeError: dictionary changed size during
#: iteration`` under load.
_ORBIT_INDEXES = {}
_ORBIT_INDEXES_LOCK = threading.Lock()

#: Dead-entry sweeps of ``_ORBIT_INDEXES`` are triggered once the registry
#: holds more than this many slots. The cached baseline count is bounded by
#: ``_entrained_baseline``'s ``maxsize`` (256), so a healthy registry stays
#: well under one live entry per cached baseline; the threshold only exists
#: to bound the number of dead slots that can accumulate between sweeps.
_ORBIT_INDEX_SWEEP_THRESHOLD = 64


class _OrbitIndex:
    """Precomputed nearest-point search structures for one baseline orbit.

    ``tree`` is an exact cKDTree over the ``(x, xc)`` plane; ``hours`` /
    ``steps`` / ``speed_x`` / ``speed_xc`` / ``sample_x`` / ``sample_xc``
    precompute the per-index local tangent values of ``_baseline_orbit_hour``
    so a batch query only gathers them. Every value is produced by the same
    elementwise operations as the scalar path, so batch results are bitwise
    identical to per-row scalar calls.
    """

    __slots__ = ('tree', 'hours', 'steps', 'speed_x', 'speed_xc', 'sample_x', 'sample_xc')


def _orbit_index(orbit):
    """Return (building on first use) the pre-indexed structures for ``orbit``.

    The registry key is the orbit array's identity guarded by a weak
    reference; the cached frozen orbit arrays are stable objects, so repeated
    batch lookups never rebuild the index. Callers passing a fresh array or
    list rebuild it (correct, just slower) -- pass the cached
    ``baseline.orbit`` for the fast path.

    Thread safety: the registry lookup, insertion and dead-entry sweep all
    run under ``_ORBIT_INDEXES_LOCK``. The index build itself (cKDTree
    construction) runs outside the lock -- it touches only thread-local
    inputs, and a duplicated concurrent build for the same orbit is
    idempotent (the last insert wins with identical content).
    """
    samples = np.asarray(orbit, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 3 or len(samples) < 8:
        raise ValueError('baseline must be an (N, 3) array of (hour, x, xc) orbit samples')
    key = id(orbit)
    with _ORBIT_INDEXES_LOCK:
        entry = _ORBIT_INDEXES.get(key)
        if entry is not None and entry[0]() is orbit:
            return entry[1]
    try:
        reference = weakref.ref(orbit)
    except TypeError:  # not weak-referenceable (e.g. a plain list): build uncached
        reference = None
    count = len(samples)
    following = (np.arange(count) + 1) % count
    previous = (np.arange(count) - 1) % count
    index = _OrbitIndex()
    index.tree = cKDTree(samples[:, 1:3])
    index.hours = samples[:, 0].copy()
    index.sample_x = samples[:, 1].copy()
    index.sample_xc = samples[:, 2].copy()
    with np.errstate(divide='ignore', invalid='ignore'):
        index.steps = ((samples[following, 0] - samples[previous, 0]) % 24.0) / 2.0
        index.speed_x = (samples[following, 1] - samples[previous, 1]) / (2.0 * index.steps)
        index.speed_xc = (samples[following, 2] - samples[previous, 2]) / (2.0 * index.steps)
    if reference is not None:
        with _ORBIT_INDEXES_LOCK:
            if len(_ORBIT_INDEXES) > _ORBIT_INDEX_SWEEP_THRESHOLD:
                # Snapshot the dead keys first, then delete: the loop and the
                # deletions share the lock, so no concurrent insert can mutate
                # the dict during iteration.
                for dead in [dead for dead, (ref, _value) in _ORBIT_INDEXES.items()
                             if ref() is None]:
                    del _ORBIT_INDEXES[dead]
            _ORBIT_INDEXES[key] = (reference, index)
    return index


def baseline_orbit_hours(x, xc, baseline):
    """Vectorized ``_baseline_orbit_hour`` for a whole trace batch.

    ``x`` / ``xc`` are equal-length array-likes of oscillator states and
    ``baseline`` is the ``(N, 3)`` orbit array (``baseline.orbit``); returns a
    float64 array of nearest baseline-orbit hours, elementwise identical to
    calling ``_baseline_orbit_hour`` per state. The nearest-point search uses
    an exact cKDTree pre-indexed once per cached orbit (weakly cached on the
    orbit array), so a 30-day minute trace costs one indexed query per row
    instead of a fresh 1440-point scan. Tie-break: the scalar full-scan takes
    the lowest index among exactly equidistant samples (``np.argmin``
    first-index rule); the batch query asks for the two nearest candidates and
    replicates that rule on exact distance ties, so results stay bitwise
    identical to the scalar path (verified over all 1440 adjacent midpoints).
    Mismatched, non-finite or malformed inputs raise ``ValueError``.
    """
    samples = np.asarray(baseline, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 3 or len(samples) < 8:
        raise ValueError('baseline must be an (N, 3) array of (hour, x, xc) orbit samples')
    xs = np.asarray(x, dtype=float)
    xcs = np.asarray(xc, dtype=float)
    if xs.shape != xcs.shape or xs.ndim != 1:
        raise ValueError('x and xc must be equal-length 1-D state arrays')
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(xcs))):
        raise ValueError('x and xc must be finite numbers')
    index = _orbit_index(samples)
    _distance, nearest = index.tree.query(np.column_stack([xs, xcs]), k=2, workers=1)
    nearest = np.asarray(nearest)
    distance = np.asarray(_distance)
    idx = nearest[:, 0]
    # Tie-break: the scalar full-scan takes the lowest index among exactly
    # equidistant samples (``np.argmin`` first-index rule), while cKDTree may
    # return either of a tied pair. Exact distance equality is the tie test --
    # a strict comparison never alters a non-tie result -- and the lower of
    # the two candidate indices replicates the scalar rule. (A probe exactly
    # equidistant to three or more samples stays degenerate; the converged
    # cycle's samples are distinct, so adjacent-sample probes -- the case the
    # 1440-midpoint regression covers -- always resolve as a pair.)
    tied = distance[:, 1] == distance[:, 0]
    if tied.any():
        idx = np.where(tied, np.minimum(nearest[:, 0], nearest[:, 1]), idx)
    hour = index.hours[idx]
    step = index.steps[idx]
    speed_x = index.speed_x[idx]
    speed_xc = index.speed_xc[idx]
    speed_squared = speed_x * speed_x + speed_xc * speed_xc
    with np.errstate(divide='ignore', invalid='ignore'):
        delta = ((xs - index.sample_x[idx]) * speed_x
                 + (xcs - index.sample_xc[idx]) * speed_xc) / speed_squared
    delta = np.maximum(-step, np.minimum(step, delta))
    with np.errstate(invalid='ignore'):
        return np.where((step <= 0.0) | (speed_squared <= 0.0), hour % 24.0,
                        (hour + delta) % 24.0)


def circadian_phase_offset_hours(x, xc, at_utc, *, home_timezone='UTC', baseline=None,
                                 nominal_cbtmin_local_hour=None, orbit_hour=None):
    """Real-time internal-phase offset delta_phi (hours) of a Forger99 /
    Breslow13 oscillator state against the nominal entrained anchor.

    ``(x, xc)`` and ``at_utc`` must describe the same instant: the caller
    supplies an oscillator state and the clock time it was sampled at, and
    this function evaluates the local clock only at ``at_utc``.

    The nominal reference point is the CBTmin local hour of a fully entrained
    sleeper. With ``baseline=None`` (verbatim-paper default) it is
    :data:`NOMINAL_CBTMIN_LOCAL_HOUR` (3.5 h -- the *biological* CBTmin,
    distinct from the UMP ``C(t)`` alertness peak at 06:30 local), overridable
    through ``nominal_cbtmin_local_hour``. With the profile's entrained equilibrium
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
    of the codebase.

    ``orbit_hour`` optionally supplies the nearest baseline-orbit hour
    precomputed by :func:`baseline_orbit_hours` for the same ``(x, xc)`` state
    and baseline (the pipeline's batch annotation path), skipping the per-row
    orbit scan; when omitted the hour is resolved by the scalar lookup."""
    coords = phase_coordinates(x, xc)
    if coords is None:
        raise ValueError('circadian phase is unavailable')
    x, xc = coords
    if not isinstance(at_utc, datetime):
        raise ValueError('at_utc must be a datetime')
    local_hour = local_clock_hours(at_utc, home_timezone=home_timezone)
    if baseline is not None:
        # Entrained-baseline anchoring: the state's own hour on the baseline
        # cycle minus the wall-clock hour, so a state living the baseline
        # orbit at wall-clock hour h reads delta_phi = 0 at that same hour.
        if orbit_hour is None:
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


def sample_row_phase_offset(row, instant, *, home_timezone='UTC', baseline=None, default=None,
                            orbit_hour=None):
    """Sample ``delta_phi`` (hours) from one trajectory row at its own instant.

    Shared helper for both the physiological pipeline trace annotator and the
    planning-layer reactive review: ``(row['x'], row['xc'])`` and ``instant``
    always come from the same trajectory row, and phase-unavailable rows
    (missing oscillator coordinates or amplitude < 1e-3) return ``default``.
    ``orbit_hour`` optionally supplies the nearest baseline-orbit hour
    precomputed by :func:`baseline_orbit_hours` for this row's state (the
    pipeline's batch path); it is used only when the row is phase-available.
    """
    if row is None:
        return default
    coords = phase_coordinates(row.get('x'), row.get('xc'))
    if coords is None:
        return default
    amplitude = row.get('amplitude')
    if amplitude is not None and amplitude < PHASE_AMPLITUDE_FLOOR:
        return default
    try:
        return circadian_phase_offset_hours(
            coords[0], coords[1], instant, home_timezone=home_timezone,
            baseline=baseline, orbit_hour=orbit_hour)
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


# ---------------------------------------------------------------------------
# McCauley et al. (2024) sleep inertia (Eq 7 + 9) and p_f calibration
# ---------------------------------------------------------------------------
# The overlay input is the base UMP alertness ``p_tilde(t) = S + kappa*C``
# (without inertia). McCauley's Eq (7) is ``dh/dt = -nu*(h - b(t))`` and
# Eq (9) sets ``b(t) = gamma*(p_tilde(t) - p_f)``. Eq (10) defines the
# effective output ``p = p_tilde + xi_h*h``; substituting Eq (10) into Eq (7)
# gives Eq (3b) ``dh/dt = -nu*((1 + gamma*xi_h)*h - gamma*(p - p_f))`` only
# when the full effective ``p`` drives the ODE, so feeding ``p_tilde`` into
# Eq (3b) double-counts ``1 + gamma*xi_h``. Here ``p_tilde`` drives the sleep
# ODE directly, with the baseline drive clamped to ``max(0, p_tilde - p_f)``
# so that ``h >= 0`` is invariant.
#
# Table 2's ``p_f = 0`` is a PVT-lapse scale lower bound, whereas Rooster's
# UMP output is PVT mean RT in milliseconds. The scale-consistent floor is
# the rested 16 h-wake / 8 h-sleep MODE_BPRIME fixed cycle's 24 h minimum of
# ``P`` (about 223.75 ms, at ~01:05 during the baseline night): below that
# floor a fully rested sleeper has no additional inertia drive, so a normal
# rested 23:00-07:00 night cannot manufacture a spurious >340 ms exceedance.

#: Local-clock anchors of the 16 h-wake / 8 h-sleep reference cycle used to
#: calibrate ``p_f`` (07:00 wake, 23:00 bed -- the product habit defaults).
HABITUAL_WAKE_LOCAL_HOUR = 7.0
HABITUAL_BED_LOCAL_HOUR = HABITUAL_WAKE_LOCAL_HOUR + HABITUAL_WAKE_HOURS


def _rested_cycle_fixed_point():
    """Closed-form MODE_BPRIME 16w/8s fixed-point state ``(S_wake, d_bed)``.

    From the 07:00 wake state ``(S_wake, D0)`` the wake branch maps S to
    ``S_bed = U*(1 - e_w) + e_w*S_wake`` and d to ``d_bed`` (the plan-B'
    construction pins d at D0 every 07:00). The 8 h sleep branch is affine
    in S, ``S_slept = A + e_s*S_bed``, so solving
    ``S_wake = A + e_s*(U*(1 - e_w) + e_w*S_wake)`` gives the exact fixed
    point. The protective sleep-debt floor is never reached on this cycle
    (``SLEEP_DEBT_FLOOR < D0 <= d <= d_bed`` over the sleep segment), so the
    unclamped sleep branch is exact.
    """
    e_w = math.exp(-HABITUAL_WAKE_HOURS / _TAU_W)
    d_bed = 1.0 - (1.0 - D0) * math.exp(-HABITUAL_WAKE_HOURS / _TAU_LA)
    L_inf = _U * D_SLEEP_ASYMPTOTE_BPRIME
    L_seg = _U * d_bed
    e_la = math.exp(-HABITUAL_SLEEP_HOURS / _TAU_LA)
    e_s = math.exp(-HABITUAL_SLEEP_HOURS / _TAU_S)
    L_slept = L_inf + (L_seg - L_inf) * e_la
    branch_coefficient = _TAU_S / (_TAU_LA - _TAU_S)
    constant = (L_slept - L_seg * e_s
                + (L_seg - L_inf) * branch_coefficient * (e_la - e_s))
    S_wake = (constant + e_s * _U * (1.0 - e_w)) / (1.0 - e_s * e_w)
    return S_wake, d_bed


def _circadian_process_derivative(tc_hours):
    """Time derivative ``dC/dt`` (per hour) of the Eq (S2) circadian process."""
    tc = tc_hours % 24.0
    total = 0.0
    for i, amplitude in enumerate(HARMONIC_AMPLITUDES, 1):
        total += amplitude * (i * TWO_PI / 24.0) * math.cos(
            i * TWO_PI * (tc + _PHI) / 24.0)
    return total


def _rested_cycle_minimum_alertness_ms():
    """24 h minimum of UMP ``P = S + kappa*C`` on the rested B' fixed cycle.

    Evaluates the exact closed-form fixed cycle (fixed-point state plus the
    analytic wake/sleep S branches) and solves ``dP/dt = 0`` on each segment
    by bisection over a 1 min bracket scan. The minimum is the model-derived
    ``p_f`` calibration: the lowest base alertness a fully rested sleeper
    reaches on the reference 23:00-07:00 habit cycle.
    """
    S_wake, d_bed = _rested_cycle_fixed_point()
    S_bed = _U - (_U - S_wake) * math.exp(-HABITUAL_WAKE_HOURS / _TAU_W)
    L_inf = _U * D_SLEEP_ASYMPTOTE_BPRIME
    L_seg = _U * d_bed

    def value_and_rate(asleep, elapsed):
        if asleep:
            clock = HABITUAL_BED_LOCAL_HOUR + elapsed
            S = _sleep_branch(S_bed, d_bed, D_SLEEP_ASYMPTOTE_BPRIME, elapsed)[0]
            L_t = L_inf + (L_seg - L_inf) * math.exp(-elapsed / _TAU_LA)
            dS = (L_t - S) / _TAU_S
        else:
            clock = HABITUAL_WAKE_LOCAL_HOUR + elapsed
            S = _U - (_U - S_wake) * math.exp(-elapsed / _TAU_W)
            dS = (_U - S) / _TAU_W
        tc = clock - CIRCADIAN_ORIGIN_HOURS
        P = S + _KAPPA * circadian_process(tc)
        dP = dS + _KAPPA * _circadian_process_derivative(tc)
        return P, dP

    candidates = []
    scan_step = 1.0 / 60.0
    for asleep, duration in ((False, HABITUAL_WAKE_HOURS),
                             (True, HABITUAL_SLEEP_HOURS)):
        steps = int(round(duration / scan_step))
        for index in range(steps):
            lo = index * scan_step
            hi = min((index + 1) * scan_step, duration)
            p_lo, dp_lo = value_and_rate(asleep, lo)
            p_hi, dp_hi = value_and_rate(asleep, hi)
            candidates.extend((p_lo, p_hi))
            if dp_lo == 0.0:
                candidates.append(p_lo)
            elif dp_lo * dp_hi < 0.0:
                a, b = lo, hi
                rate_a = dp_lo
                for _ in range(60):
                    mid = 0.5 * (a + b)
                    p_mid, rate_mid = value_and_rate(asleep, mid)
                    if rate_a * rate_mid <= 0.0:
                        b = mid
                    else:
                        a, rate_a = mid, rate_mid
                candidates.append(value_and_rate(asleep, 0.5 * (a + b))[0])
    return min(candidates)


#: Model-derived ``p_f`` calibration: 24 h minimum of the rested MODE_BPRIME
#: 16 h-wake / 8 h-sleep fixed cycle's ``P`` (about 223.75 ms).
P_RESTED_MIN_MS = _rested_cycle_minimum_alertness_ms()

#: McCauley et al. (2024) sleep-inertia parameters on Rooster's PVT mean-RT ms
#: scale. ``nu = 1.37 h^-1`` and ``gamma = 0.71`` / ``xi_h = 1.09`` are Table 2
#: values; ``p_f = P_RESTED_MIN_MS`` replaces Table 2's PVT-lapse-scale
#: ``0`` lower bound with the rested UMP cycle's minimum alertness (derived
#: above, no fitted magic number).
MCCAULEY2024_SLEEP_INERTIA_PARAMETERS = {
    'nu': 1.37,       # h^-1, decay rate constant (nu_w = nu_s, Eq 3a/7)
    'gamma': 0.71,    # scaling factor for the dynamic sleep asymptote (Eq 9)
    'xi_h': 1.09,     # PVT scaling factor in P_eff = P + xi_h * h (Eq 10)
    'p_f': P_RESTED_MIN_MS,  # ms, rested-cycle minimum base UMP alertness
}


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


def advance_sleep_inertia(h, hours, *, asleep=False, alertness_ms=None):
    """Advance the McCauley et al. (2024) dynamic sleep-inertia state ``h(t)``.

    ``alertness_ms`` is the base UMP alertness without inertia
    (``p_tilde = S + kappa*C``, ms), matching the call chain in
    :mod:`app.sleep_model.pipeline`.

    Wakefulness (Eq 3a): ``dh/dt = -nu * h`` so
    ``h(t+dt) = h * exp(-nu*dt)``.
    Sleep (Eq 7 + Eq 9): ``dh/dt = -nu * (h - b(t))`` with
    ``b(t) = gamma * max(0, p_tilde(t) - p_f)``. With ``p_tilde = alertness_ms``
    held constant over the step the exact linear-ODE update is
    ``h_eq + (h - h_eq) * exp(-nu*dt)`` with
    ``h_eq = gamma * max(0, alertness_ms - p_f)``; the non-negative drive
    clamp keeps the equilibrium non-negative so ``h >= 0`` is invariant.
    This is Eq (7)+(9) directly on ``p_tilde`` -- feeding ``p_tilde`` into
    Eq (3b) would double-count the ``1 + gamma*xi_h`` factor that Eq (3b)
    derives only for the effective ``p = p_tilde + xi_h*h`` (Eq 10).

    The post-wake overlay output is ``P_eff = P + xi_h * h``
    (:func:`sleep_inertia_rt_eff`). The ``alertness_ms`` argument is required
    and validated only during sleep.
    """
    h = _finite(h, 'h')
    hours = _finite(hours, 'hours')
    if hours < 0:
        raise ValueError('hours must be nonnegative')
    parameters = MCCAULEY2024_SLEEP_INERTIA_PARAMETERS
    if hours == 0.0:
        return h
    if not asleep:
        return h * math.exp(-parameters['nu'] * hours)
    if alertness_ms is None:
        raise ValueError('alertness_ms is required during sleep')
    alertness = _finite(alertness_ms, 'alertness_ms')
    drive = max(0.0, alertness - parameters['p_f'])
    equilibrium = parameters['gamma'] * drive
    return equilibrium + (h - equilibrium) * math.exp(-parameters['nu'] * hours)


def sleep_inertia_rt_eff(alertness_ms, h):
    """Eq (10) effective mean PVT response time ``P_eff = P + xi_h * h`` (ms)."""
    alertness = _finite(alertness_ms, 'alertness_ms')
    inertia = _finite(h, 'h')
    return alertness + MCCAULEY2024_SLEEP_INERTIA_PARAMETERS['xi_h'] * inertia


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
