"""Entrained baseline phase of the habitual light-dark cycle.

The Route 1 UMP kernel anchors its circadian phase injection (``delta_phi``)
on the profile's own entrained equilibrium: the limit cycle that the same
Forger99 oscillator used by the physiological pipeline settles on when driven
by the profile's habitual sleep hours and the home light prior. With that
baseline the kernel degenerates exactly to the verbatim Vital-Lopez (2021)
model for any habitual schedule under no travel and no phase shift (delta_phi
identically 0), while real cross-timezone or light shifts still produce the
classic lead/lag offset.

Two quantities come off the same converged habitual prior cycle
(:func:`app.sleep_model.initialization.prior` -- the exact orbit the pipeline
initialization reconstructs its states from):

- the CBTmin local hour (the ``xc = 0, x < 0`` crossing, refined to machine
  precision), reported for provenance and the documented nominal anchor;
- the minute-grid orbit samples themselves, used to invert an oscillator
  state back to its baseline-orbit hour. The inversion -- not a uniform-rate
  reading of the ``atan2`` phase -- is what makes ``delta_phi(t) == 0`` exact
  on the baseline orbit: the raw phase formula accumulates an O(0.5 h)
  systematic wobble because the oscillator's angular velocity is not exactly
  uniform under real light, while the nearest-orbit-point reading cancels it
  by construction.

All outputs are model calculations, not clinical measurements.
"""
import math
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from math import isfinite
from typing import NamedTuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .circadian import rhs
from .contracts import physiological_configuration
from .initialization import prior
from .light import light_at
from .melatonin import compute_melatonin, melatonin_configuration
from .normalize import clock_hours, dt
from .simulation import habit_asleep
from .ump import wrap_pm12

#: Fixed reference epoch of the synthetic habitual day. The prior cycle is
#: built in this frame (habit hours interpreted as hours-of-day), so the
#: extracted CBTmin hour-of-day is the baseline local hour of the habitual
#: frame. Daylight-saving offsets of a concrete home timezone behave like a
#: one-hour relocation and are deliberately not folded into the baseline.
_REFERENCE_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


class EntrainedBaseline(NamedTuple):
    """Entrained equilibrium of the habitual light-dark cycle.

    ``cbtmin_local_hour``: the steady-state CBTmin hour-of-day of the habitual
    frame (machine-precision ``xc = 0, x < 0`` crossing on the converged
    prior cycle). ``orbit``: an ``(N, 3)`` float array of minute-grid
    ``(hour_of_day, x, xc)`` samples of the same converged cycle, used by
    :func:`app.sleep_model.ump.circadian_phase_offset_hours` to read an
    oscillator state's baseline-orbit hour (nearest point in the ``(x, xc)``
    plane). A state on the baseline orbit reads its own instant, so
    ``delta_phi`` vanishes identically in the entrained steady state.
    """

    cbtmin_local_hour: float
    orbit: object


def habit_hours(profile):
    """Habitual bed/wake hours-of-day, extracted with ``normalize`` semantics."""
    bed_values = [clock_hours(profile[k]) for k in
                  ('habit_bed_local', 'habit_bed_hour', 'preferred_bed_hour',
                   'preferred_sleep_start_hour') if profile.get(k) is not None]
    if bed_values and max(bed_values) - min(bed_values) > 1e-8:
        raise ValueError('conflicting_profile_fields')
    bed = bed_values[0] if bed_values else 23.0
    wake = clock_hours(profile.get('habit_wake_local', 7.0))
    if bed == wake:
        raise ValueError('habit sleep must be shorter than 24 hours')
    return bed, wake


def _config_key(config):
    resolved = physiological_configuration(config)
    return (resolved['light_factor'], resolved['max_step_minutes'], resolved['rtol'],
            resolved['atol'], resolved['tau_w'], resolved['tau_s'], resolved['inertia_hours'])


def _habit_light(at, profile, factor):
    """Light of the synthetic habitual home day (the prior's own prior)."""
    events = [{'id': 'entrained-home', 'kind': 'environment', 'location': 'home',
               'timezone': 'UTC', 'start_utc': '1999-01-01T00:00:00Z',
               'end_utc': '2100-01-01T00:00:00Z'}]
    return light_at(at, habit_asleep(at, profile), events, profile, factor)


def _crossing_hour(trace, bed, wake, factor):
    """Machine-precision CBTmin hour-of-day of the supplied prior-day trace.

    The modeled CBT minimum sits at oscillator phase ``atan2(-xc, x) = pi``,
    i.e. at ``xc = 0`` with ``x < 0``. Minute-grid rows bracket the crossing;
    it is refined by re-integrating the oscillator with dense light evaluation
    and a bisection on ``xc``, giving a machine-precision crossing instead of
    a minute-grid interpolation estimate.
    """
    prior_profile = {'home_timezone': 'UTC', '_bed': bed, '_wake': wake}
    for left, right in zip(trace, trace[1:]):
        ya, yb = left['xc'], right['xc']
        if not ((ya <= 0.0 <= yb) or (yb <= 0.0 <= ya)):
            continue
        if left['x'] >= 0.0 or right['x'] >= 0.0:
            continue
        t_left = dt(left['time_utc'])
        duration = (dt(right['time_utc']) - t_left).total_seconds() / 3600.0

        def xc_after(h, state=(left['x'], left['xc'], left['n']), t0=t_left):
            if h == 0.0:
                return state[1]
            sol = solve_ivp(lambda t, y: rhs(t, y, _habit_light(t0 + timedelta(hours=float(t)),
                                                                prior_profile, factor)[0]),
                            (0.0, float(h)), state, method='DOP853',
                            rtol=1e-12, atol=1e-14)
            if not sol.success:
                raise ArithmeticError('entrained baseline integration failed: ' + sol.message)
            return float(sol.y[1, -1])

        root = brentq(xc_after, 0.0, duration, xtol=1e-14)
        crossed = t_left + timedelta(hours=root)
        return (crossed - _REFERENCE_EPOCH).total_seconds() / 3600.0 % 24.0
    raise ValueError('entrained baseline has no CBTmin crossing on the prior cycle')


def _orbit_samples(trace):
    """Minute-grid ``(hour_of_day, x, xc)`` samples of the prior-day trace."""
    samples = []
    for row in trace:
        instant = dt(row['time_utc'])
        hour = (instant - _REFERENCE_EPOCH).total_seconds() / 3600.0 % 24.0
        samples.append((hour, row['x'], row['xc']))
    # The terminal row repeats the opening hour of the next day; drop it so
    # the orbit wraps 0..24 without a duplicated hour.
    if len(samples) > 1 and abs(samples[-1][0] - samples[0][0]) < 1e-9:
        samples = samples[:-1]
    return np.array(samples, dtype=float)


@lru_cache(maxsize=32)
def _entrained_baseline(bed, wake, factor, step, rtol, atol, tau_w, tau_s, inertia_hours):
    """Cached baseline extraction on the converged habitual prior cycle."""
    trace, _converged, _days = prior(bed, wake, factor, step, rtol, atol, tau_w, tau_s,
                                     inertia_hours)
    return EntrainedBaseline(cbtmin_local_hour=_crossing_hour(trace, bed, wake, factor),
                             orbit=_orbit_samples(trace))


def _habit_profile(profile):
    if '_bed' in profile and 'habit_bed_local' not in profile:
        bed, wake = float(profile['_bed']), float(profile['_wake'])
        if bed == wake:
            raise ValueError('habit sleep must be shorter than 24 hours')
        return bed, wake
    return habit_hours(profile)


def entrained_baseline(profile, config=None):
    """Entrained equilibrium of the profile's habitual light-dark cycle.

    Computed with the same Forger99 oscillator and home light prior the
    physiological pipeline uses for its habit initialization (the cached
    ``prior`` cycle). A person living their habitual schedule with no travel
    and no phase shift -- the steady state that initialization prior
    represents -- stays on this orbit, so the phase offset measured against it
    (``circadian_phase_offset_hours`` with ``baseline=``) is identically zero
    to integrator precision, and the kernel degenerates to the verbatim
    Vital-Lopez (2021) model.

    ``profile`` needs the habitual hours (``habit_bed_local`` /
    ``habit_wake_local`` or the other ``normalize`` bed fields; the normalized
    ``_bed``/``_wake`` pair is accepted too). ``config`` is a physiological
    configuration; only its light and integrator parameters participate. The
    home timezone does not change the baseline: it is an hour-of-day in the
    frame where the habitual hours are defined.
    """
    bed, wake = _habit_profile(profile)
    key = (bed, wake) + _config_key(config)
    baseline = _entrained_baseline(*key)
    if not isfinite(baseline.cbtmin_local_hour):
        raise ValueError('entrained baseline CBTmin hour is not finite')
    return baseline


def entrained_cbtmin_local_hour(profile, config=None):
    """Steady-state CBTmin local hour of the profile's habitual light-dark cycle."""
    return entrained_baseline(profile, config).cbtmin_local_hour


# ---------------------------------------------------------------------------
# Exogenous-melatonin chronobiotic phase channel.
#
# The oral Breslow13 doses perturb the component's own limit-cycle oscillator
# (H3 bolus -> plasma H2 -> receptor drive M). The dose-induced phase shift
# is measured against the SAME oscillator without doses, under the SAME light
# scenario and the SAME initial state, so the light-driven angular-velocity
# wobble is common-mode and cancels in the difference; the residual phase
# difference converts to hours at the pinned intrinsic period ``tauc``. The
# shift sign follows the UMP kernel convention: positive = phase advance =
# the internal clock ahead of local time.
# ---------------------------------------------------------------------------

PHASE_SHIFT_DEFINITION = ('wrap12(unwrapped phase difference between the dosed and the zero-dose '
                          'Breslow13 run, converted to hours at the pinned intrinsic period tauc; '
                          'positive = phase advance = internal clock ahead)')


def melatonin_phase_offsets(doses, *, grid_utc, light_lux, light_provenance=None, config=None,
                            initial_state=None):
    """Exogenous-melatonin phase shift ``delta_phi_mel(t)`` per grid instant.

    Runs the Breslow13 component twice over the same grid, light series and
    initial state -- once with the supplied oral doses and once without -- and
    returns ``(shifts, meta)``: the per-instant shift in hours (wrapped to
    ``(-12, +12]``, positive = advance) and a metadata dict whose ``summary``
    carries the model identity, the phase-shift definition, and the exogenous
    provenance (population defaults, dose handling summary, the no-acute-
    hypnotic boundary). The full dosed and zero-dose results ride in
    ``meta['dosed_result']`` / ``meta['baseline_result']`` for callers that
    need them.

    ``doses`` must be a non-empty dose list; empty input is an explicit error
    (the zero-dose path needs no phase channel). All validation of individual
    doses happens in the component (:func:`app.sleep_model.melatonin.compute_melatonin`)
    and its errors propagate unchanged. Raises ``ValueError`` when either
    oscillator trajectory has phase-unavailable amplitude (< 1e-3).
    """
    if not doses:
        raise ValueError('melatonin_phase_offsets requires a non-empty dose list')
    instants = [dt(value) for value in grid_utc]
    for previous, current in zip(instants, instants[1:]):
        if current <= previous:
            raise ValueError('melatonin phase grid must be strictly increasing')
    common = dict(start_utc=grid_utc[0], end_utc=grid_utc[-1], grid_utc=list(grid_utc),
                  light_lux=list(light_lux), light_provenance=light_provenance,
                  config=config, initial_state=initial_state)
    dosed = compute_melatonin(dose_events=list(doses), **common)
    baseline = compute_melatonin(dose_events=None, **common)
    amplitude_dosed = [math.hypot(row['x'], row['xc']) for row in dosed['trace']]
    amplitude_baseline = [math.hypot(row['x'], row['xc']) for row in baseline['trace']]
    if min(amplitude_dosed) < 1e-3 or min(amplitude_baseline) < 1e-3:
        raise ValueError('circadian phase is unavailable for the melatonin phase channel')
    resolved = melatonin_configuration(config)
    difference = [dosed_row['phase_rad'] - baseline_row['phase_rad']
                  for dosed_row, baseline_row in zip(dosed['trace'], baseline['trace'])]
    unwrapped = np.unwrap(np.array(difference, dtype=float))
    shifts = [wrap_pm12(value / (2.0 * math.pi) * resolved['tauc']) for value in unwrapped]
    exogenous = dosed['provenance']['exogenous']
    summary = {
        'melatonin_model_version': dosed['model_version'],
        'melatonin_api_version': dosed['api_version'],
        'melatonin_config_hash': dosed['provenance']['melatonin_config_hash'],
        'phase_shift_definition': PHASE_SHIFT_DEFINITION,
        'boundary': exogenous['boundary'],
        'exogenous': exogenous,
    }
    meta = {'summary': summary, 'dosed_result': dosed, 'baseline_result': baseline}
    return shifts, meta
