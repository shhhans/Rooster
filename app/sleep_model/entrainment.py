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
import json
import math
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from math import isfinite
from typing import NamedTuple
from zoneinfo import ZoneInfo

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


@lru_cache(maxsize=256)
def _entrained_baseline(bed, wake, factor, step, rtol, atol, tau_w, tau_s, inertia_hours):
    """Cached baseline extraction on the converged habitual prior cycle.

    ``maxsize=256`` (previously 32): a cached entry is small (one frozen
    ``(1440, 3)`` orbit array plus a float), so a wide multi-user / multi-
    schedule evaluation sweep no longer thrashes the cache -- evicting this
    entry would re-run the whole warm-up (``initialization.prior``), which is
    the expensive part. The ``prior`` cache itself stays at 32 because each
    of its entries holds a full minute-grid trace (~1 MB).
    """
    trace, _converged, _days = prior(bed, wake, factor, step, rtol, atol, tau_w, tau_s,
                                     inertia_hours)
    orbit = _orbit_samples(trace)
    # The cached orbit is shared by every caller of this (bed, wake, config)
    # key: freeze it read-only so a caller cannot silently mutate future
    # computations for every profile sharing the cache.
    orbit.flags.writeable = False
    return EntrainedBaseline(cbtmin_local_hour=_crossing_hour(trace, bed, wake, factor),
                             orbit=orbit)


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
# Breslow13 habitual steady-state alignment (exogenous-channel initial state).
#
# The fixed pinned numerical initial state binds an arbitrary oscillator phase
# to the prediction start, so the same dose hits different circadian phases
# depending on when the forecast is launched. The exogenous channel instead
# aligns the Breslow13 oscillator to the user's habitual steady state: the
# limit cycle the Breslow13 oscillator settles on under the SAME synthetic
# habitual day the Forger99 prior uses (sleep-gated dark during the habit
# sleep hours, the home light prior while awake), then reads the orbit at the
# prediction start's home-local clock hour. The warm-up converges like
# ``initialization.prior`` (per-day state change < 1e-6, three stable days) and
# is cached per (bed, wake, light factor, solver settings, melatonin config).
#
# Conventions follow the Forger99 prior: the synthetic frame starts at the
# fixed reference epoch (hours-of-day in a UTC frame, no DST folding), and
# CBTmin uses the St. Hilaire 2007 angle-event convention (x minimum + 0.97 h)
# with DLMO := CBTmin - 7 h for provenance and phase-axis labeling.
# ---------------------------------------------------------------------------

MELATONIN_ALIGNMENT_LABEL = ('Breslow13 habitual steady-state warm-up alignment '
                             '(home timezone + habit bed/wake + home light prior; '
                             'not a personal measurement)')


def _melatonin_habit_lux(hour_of_day, bed, wake, factor):
    """Light of the synthetic habitual home day for the Breslow13 warm-up.

    Sleep-gated dark during the habit sleep span, flat 250 lux (the home
    daytime prior, scaled by the physiological light factor) during the habit
    wake span. The evening dimming of the indoor prior is deliberately not
    folded in: under that dimming the Breslow13 oscillator's evening light
    sensitivity would place the modeled DLMO ~2 h earlier than the population
    anchor this alignment targets (CBTmin ~ 03:40, DLMO ~ 20:40 for 23:00-07:00
    habits, the convention the audit protocol warmed up under).
    """
    asleep = (bed <= hour_of_day < wake) if bed < wake else (hour_of_day >= bed
                                                             or hour_of_day < wake)
    if asleep:
        return 0.0
    return 250.0 * factor


def _melatonin_habit_day_grid(bed, wake, factor):
    """Breakpoints of one synthetic habit day where the light actually changes.

    The habit light is piecewise constant: the sleep gate switches at ``bed``
    and ``wake``, the home light prior at the 07:00/19:00 wall-clock rules.
    Integrating over exactly these breakpoints reproduces the same
    piecewise-constant light a minute grid would sample, with at most six
    intervals per day.
    """
    return sorted({0.0, 24.0, float(bed) % 24.0, float(wake) % 24.0, 7.0, 19.0})


def _melatonin_config_json(melatonin_config):
    import json
    resolved = melatonin_configuration(melatonin_config)
    return json.dumps(resolved, sort_keys=True)


@lru_cache(maxsize=32)
def _melatonin_habit_orbit(bed, wake, factor, melatonin_config_json):
    """Cached converged Breslow13 orbit of the synthetic habitual day.

    Returns ``(orbit, converged, days)`` where ``orbit`` is a tuple of
    ``(hour_of_day, x, xc, n, H1, H2)`` samples at the day's light breakpoints
    on the converged cycle (the terminal hour-24 sample is dropped as the
    duplicate of hour 0). The warm-up runs like ``initialization.prior``:
    day-by-day integration until the day-end state repeats within 1e-6 for
    three stable days (29-day minimum, 120-day cap).
    """
    from .melatonin import DEFAULT_INITIAL_STATE, integrate, melatonin_configuration
    config = melatonin_configuration(json.loads(melatonin_config_json))
    marks = _melatonin_habit_day_grid(bed, wake, factor)
    luxes = [_melatonin_habit_lux(left, bed, wake, factor) for left in marks[:-1]]
    state = list(DEFAULT_INITIAL_STATE)
    stable = 0
    converged = False
    day = 0
    trace = None
    for day in range(120):
        states = integrate(marks, luxes, state, config)
        end_state = [float(value) for value in states[-1]]
        delta = max(abs(e - s) for e, s in zip(end_state, state))
        stable = stable + 1 if delta < 1e-6 else 0
        state = end_state
        if day >= 29 and stable >= 3:
            converged = True
            trace = states
            break
    if trace is None:
        trace = integrate(marks, luxes, state, config)
    orbit = tuple((marks[index] % 24.0,
                   float(trace[index][0]), float(trace[index][1]), float(trace[index][2]),
                   float(trace[index][3]), float(trace[index][4]))
                  for index in range(len(marks) - 1))
    return orbit, converged, day + 1


def _melatonin_orbit_state_at(orbit, hour, bed, wake, factor, config):
    """Habit-orbit state at ``hour`` (hours-of-day), refined by integration.

    Takes the orbit sample at or before ``hour`` (wrap-aware) and integrates
    forward under the habit light to the exact target hour, so a start that
    falls between breakpoints reads the converged cycle state at its own local
    clock, not the nearest stored sample.
    """
    from .melatonin import integrate
    candidates = [sample for sample in orbit if sample[0] <= hour]
    if candidates:
        sample = candidates[-1]
        delta = hour - sample[0]
    else:
        sample = orbit[-1]
        delta = hour + 24.0 - sample[0]
    state = [sample[1], sample[2], sample[3], sample[4], sample[5]]
    if delta <= 0.0:
        return state
    # Breakpoints of (sample_hour, hour] on the habit day (wrap-aware); the
    # target hour itself closes the grid.
    grid_hours = [0.0]
    for mark in _melatonin_habit_day_grid(bed, wake, factor):
        relative = mark % 24.0 - sample[0]
        if sample[0] < mark % 24.0 <= hour and relative > grid_hours[-1]:
            grid_hours.append(relative)
    if delta > grid_hours[-1]:
        grid_hours.append(delta)
    luxes = [_melatonin_habit_lux((sample[0] + left) % 24.0, bed, wake, factor)
             for left in grid_hours[:-1]]
    states = integrate(grid_hours, luxes, state, config)
    return [float(value) for value in states[-1]]


def melatonin_aligned_initial_state(profile, at, config=None, melatonin_config=None):
    """Breslow13 initial state aligned to the user's habitual steady state.

    Reads the converged habitual Breslow13 orbit (cached per bed/wake/light
    factor/melatonin configuration) at ``at``'s home-local clock hour, refined
    to the exact instant, so the exogenous channel's oscillator phase matches
    the user's real circadian phase at the prediction start (23:00-07:00
    habits give CBTmin ~ 03:40-04:00 and DLMO ~ 20:40-21:00 home-local).
    ``profile`` needs the habitual hours (``_bed``/``_wake`` or the
    ``habit_bed_local``/``habit_wake_local`` fields) and ``home_timezone``.
    ``config`` is the physiological configuration (only its light factor
    participates); ``melatonin_config`` the optional melatonin parameter
    override. Explicit ``initial_state``/``checkpoint`` callers keep their
    override capability untouched.
    """
    bed, wake = _habit_profile(profile)
    factor = physiological_configuration(config)['light_factor']
    resolved = melatonin_configuration(melatonin_config)
    orbit, _converged, _days = _melatonin_habit_orbit(bed, wake, factor,
                                                      _melatonin_config_json(resolved))
    local = at.astimezone(ZoneInfo(profile.get('home_timezone', 'UTC')))
    hour = local.hour + local.minute / 60 + local.second / 3600 + local.microsecond / 3.6e9
    state = _melatonin_orbit_state_at(orbit, hour, bed, wake, factor, resolved)
    return {'x': state[0], 'xc': state[1], 'n': state[2], 'H1': state[3], 'H2': state[4]}


def melatonin_aligned_clock_hours(profile, config=None, melatonin_config=None):
    """Aligned Breslow13 circadian anchors of the habitual steady state.

    Returns ``{'cbtmin_local_hour': ..., 'dlmo_local_hour': ...}`` for the
    converged habitual Breslow13 orbit: CBTmin = the ``x`` minimum's hour plus
    the St. Hilaire 2007 angle-event delay (0.97 h), DLMO = CBTmin - 7 h (the
    published convention this channel's phase axis is labeled in). Diagnostic
    provenance only -- modeled phase markers, never a measured DLMO.
    """
    from .melatonin import integrate
    bed, wake = _habit_profile(profile)
    factor = physiological_configuration(config)['light_factor']
    resolved = melatonin_configuration(melatonin_config)
    orbit, _converged, _days = _melatonin_habit_orbit(bed, wake, factor,
                                                      _melatonin_config_json(resolved))
    # Scan one habit day on a 15-minute grid from the orbit's hour-0 state and
    # locate the x minimum (parabolic refinement between bracketing samples;
    # far finer than the 0.97 h angle-event convention itself).
    opening = min(orbit, key=lambda sample: sample[0])
    marks = [step / 4.0 for step in range(97)]  # 15-minute grid over 24 h
    luxes = [_melatonin_habit_lux(left, bed, wake, factor) for left in marks[:-1]]
    trace = integrate(marks, luxes, [opening[1], opening[2], opening[3], opening[4],
                                     opening[5]], resolved)
    xs = [float(point[0]) for point in trace]
    minimum_index = min(range(1, len(xs)), key=lambda i: xs[i])
    left_i, right_i = max(minimum_index - 1, 0), min(minimum_index + 1, len(xs) - 1)
    spacing = marks[1] - marks[0]
    denom = xs[right_i] - 2.0 * xs[minimum_index] + xs[left_i]
    offset = 0.0 if denom == 0 else 0.5 * (xs[left_i] - xs[right_i]) / denom * spacing
    xmin_hour = (marks[minimum_index] + offset) % 24.0
    cbtmin = (xmin_hour + 0.97) % 24.0
    return {'cbtmin_local_hour': cbtmin, 'dlmo_local_hour': (cbtmin - 7.0) % 24.0}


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
                            initial_state=None, profile=None):
    """Exogenous-melatonin phase shift ``delta_phi_mel(t)`` per grid instant.

    Runs the Breslow13 component twice over the same grid, light series and
    initial state -- once with the supplied oral doses and once without -- and
    returns ``(shifts, meta)``: the per-instant shift in hours (wrapped to
    ``(-12, +12]``, positive = advance) and a metadata dict whose ``summary``
    carries the model identity, the phase-shift definition, the experimental
    coupling provenance (gains and their units), the initialization source,
    and the exogenous provenance (population defaults, dose handling summary,
    the no-acute-hypnotic boundary). The full dosed and zero-dose results ride
    in ``meta['dosed_result']`` / ``meta['baseline_result']`` for callers that
    need them.

    ``doses`` must be a non-empty dose list; empty input is an explicit error
    (the zero-dose path needs no phase channel). All validation of individual
    doses happens in the component (:func:`app.sleep_model.melatonin.compute_melatonin`)
    and its errors propagate unchanged. Raises ``ValueError`` when either
    oscillator trajectory has phase-unavailable amplitude (< 1e-3).

    Initialization: an explicit ``initial_state`` overrides everything. With
    ``initial_state=None`` and a ``profile``, the oscillator starts from the
    habitual steady-state warm-up alignment
    (:func:`melatonin_aligned_initial_state`) at the first grid instant's
    home-local clock, so the dose hits the user's real circadian phase
    regardless of the prediction start. With neither, the pinned numerical
    default initial state is used (documented unaligned fallback).
    """
    if not doses:
        raise ValueError('melatonin_phase_offsets requires a non-empty dose list')
    instants = [dt(value) for value in grid_utc]
    for previous, current in zip(instants, instants[1:]):
        if current <= previous:
            raise ValueError('melatonin phase grid must be strictly increasing')
    resolved = melatonin_configuration(config)
    if initial_state is None and profile is not None:
        initial_state = melatonin_aligned_initial_state(profile, instants[0],
                                                        melatonin_config=config)
        initialization = MELATONIN_ALIGNMENT_LABEL
    elif initial_state is None:
        initialization = 'model default (pinned numerical initial state, unaligned)'
    else:
        initialization = 'caller supplied initial state'
    common = dict(start_utc=grid_utc[0], end_utc=grid_utc[-1], grid_utc=list(grid_utc),
                  light_lux=list(light_lux), light_provenance=light_provenance,
                  config=config, initial_state=initial_state,
                  initialization_label=initialization)
    dosed = compute_melatonin(dose_events=list(doses), **common)
    baseline = compute_melatonin(dose_events=None, **common)
    amplitude_dosed = [math.hypot(row['x'], row['xc']) for row in dosed['trace']]
    amplitude_baseline = [math.hypot(row['x'], row['xc']) for row in baseline['trace']]
    if min(amplitude_dosed) < 1e-3 or min(amplitude_baseline) < 1e-3:
        raise ValueError('circadian phase is unavailable for the melatonin phase channel')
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
        'initialization': initialization,
        'coupling': exogenous['coupling'],
        'boundary': exogenous['boundary'],
        'exogenous': exogenous,
    }
    meta = {'summary': summary, 'dosed_result': dosed, 'baseline_result': baseline}
    return shifts, meta
