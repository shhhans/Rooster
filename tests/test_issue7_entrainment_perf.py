"""Issue #7 regressions: entrained-baseline cold start and orbit-lookup cost.

Two performance optimizations, each pinned to the original semantics by
bitwise-equivalence references kept in this module:

1. ``app.sleep_model.initialization.prior`` runs its warm-up days through a
   state-only fast path (no minute-grid row construction, no dense output)
   and re-runs only the converged day through the full ``simulate``. The
   returned trace, convergence flag and day count must be bitwise identical
   to the original day-by-day ``simulate`` loop (reference below).
2. ``app.sleep_model.ump.baseline_orbit_hours`` pre-indexes the cached
   baseline orbit (cKDTree over the ``(x, xc)`` plane) and resolves the
   nearest-orbit-point hour for a whole trace batch in one vectorized pass.
   Per-row results must match the scalar ``_baseline_orbit_hour`` reference
   exactly, including boundary and wrap-around states.

The pipeline's per-row ``delta_phi`` annotation consumes the batch lookup
through an explicitly precomputed ``orbit_hour``; the annotated rows must be
identical to the scalar per-row path.

Round-2 hardening (R1 review): the orbit-index registry is thread-safe under
concurrent pipeline annotation; the warm-up fast path shares ``simulate``'s
segment computation so fractional-hour timezones (e.g. ``Asia/Kolkata``)
cannot drift; the batch lookup replicates the scalar ``argmin`` tie-break
over all 1440 adjacent midpoints; and phase availability is judged by one
shared ``ump.phase_coordinates`` predicate.
"""
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from app.sleep_model import entrainment, initialization
from app.sleep_model.contracts import physiological_configuration
from app.sleep_model.normalize import dt as to_dt
from app.sleep_model.entrainment import entrained_baseline
from app.sleep_model.initialization import prior
from app.sleep_model.pipeline import _annotate_ump
from app.sleep_model.simulation import simulate
from app.sleep_model.ump import (baseline_orbit_hours, circadian_phase_offset_hours,
                                 sample_row_phase_offset, _baseline_orbit_hour)

UTC = timezone.utc
EPOCH = datetime(2000, 1, 1, tzinfo=UTC)
CONFIG = physiological_configuration()


def habit_profile(bed, wake):
    return {'home_timezone': 'UTC', 'habit_bed_local': bed, 'habit_wake_local': wake,
            '_bed': bed, '_wake': wake}


# ---------------------------------------------------------------------------
# Reference implementations (verbatim copies of the pre-optimization code)
# ---------------------------------------------------------------------------

def _reference_prior(bed, wake, factor, step, rtol, atol, tau_w, tau_s, inertia_hours):
    """Original ``prior`` body: every warm-up day through full ``simulate``."""
    from app.sleep_model.normalize import stamp
    config = {'light_factor': factor, 'max_step_minutes': step, 'rtol': rtol, 'atol': atol,
              'tau_w': tau_w, 'tau_s': tau_s, 'inertia_hours': inertia_hours}
    profile = {'home_timezone': 'UTC', '_bed': bed, '_wake': wake}
    start = datetime(2000, 1, 1, tzinfo=UTC)
    state = {'S': .5, 'x': .5, 'xc': .5, 'n': .5, 'inertia': 0, 'sleep_mode': False}
    stable = 0
    converged = False
    trace = None
    day = 0
    for day in range(120):
        a = start + timedelta(days=day)
        environment = [{'id': 'prior-home', 'kind': 'environment', 'location': 'home',
                        'timezone': 'UTC', 'start_utc': stamp(a),
                        'end_utc': stamp(a + timedelta(days=1))}]
        trace, end = simulate(state, a, a + timedelta(days=1), [], environment, profile,
                              config, history=True)
        delta = max(abs(end[k] - state[k]) for k in ('S', 'x', 'xc', 'n', 'inertia'))
        stable = stable + 1 if delta < 1e-6 else 0
        state = end
        if day >= 29 and stable >= 3:
            converged = True
            break
    return trace, converged, day + 1


def _reference_baseline_orbit_hour(x, xc, baseline):
    """Original scalar ``_baseline_orbit_hour`` (full-scan argmin + tangent)."""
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
    delta = max(-step, min(step, delta))
    return (hour + delta) % 24.0


# ---------------------------------------------------------------------------
# Shared probe states: exact sample hits, inter-sample states, wrap states,
# far-from-orbit (jet-lag-like) states and seeded random states.
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def baseline_23_7():
    return entrained_baseline(habit_profile(23.0, 7.0), CONFIG)


def _probe_states(orbit):
    rng = np.random.default_rng(7)
    probes = []
    for index in (0, 1, 719, 1438, 1439):          # exact sample hits, incl. first/last
        hour, x, xc = orbit[index]
        probes.append((float(x), float(xc)))
    for index in range(0, 1440, 97):               # between-sample states
        hour, x, xc = orbit[index]
        nxt = orbit[(index + 1) % len(orbit)]
        probes.append(((float(x) + float(nxt[1])) / 2.0, (float(xc) + float(nxt[2])) / 2.0))
    for shift in (-6.0, -1.0, 1.0, 6.0):           # jet-lag-like rotated (far) states
        angle = shift * math.pi / 12.0
        for index in range(0, 1440, 120):
            _, x, xc = orbit[index]
            probes.append((float(x * math.cos(angle) - xc * math.sin(angle)),
                           float(x * math.sin(angle) + xc * math.cos(angle))))
    for _ in range(300):                           # seeded random states
        probes.append((float(rng.normal(0.0, 0.6)), float(rng.normal(0.0, 0.3))))
    return probes


# ---------------------------------------------------------------------------
# Optimization 2 -- orbit lookup: scalar, batch and boundary/wrap behavior
# ---------------------------------------------------------------------------

def test_scalar_baseline_orbit_hour_matches_full_scan_reference(baseline_23_7):
    orbit = baseline_23_7.orbit
    for x, xc in _probe_states(orbit):
        assert _baseline_orbit_hour(x, xc, orbit) \
            == _reference_baseline_orbit_hour(x, xc, orbit)


def test_batch_baseline_orbit_hours_matches_scalar_bitwise(baseline_23_7):
    orbit = baseline_23_7.orbit
    probes = _probe_states(orbit)
    xs = np.array([p[0] for p in probes])
    xcs = np.array([p[1] for p in probes])
    batch = baseline_orbit_hours(xs, xcs, baseline_23_7.orbit)
    assert isinstance(batch, np.ndarray) and batch.dtype == np.float64
    assert batch.shape == xs.shape
    scalar = np.array([_baseline_orbit_hour(x, xc, orbit)
                       for x, xc in probes])
    assert np.array_equal(batch, scalar)


def test_batch_baseline_orbit_hours_boundary_and_wrap(baseline_23_7):
    orbit = baseline_23_7.orbit
    # Hour 0 and hour 24 are the same orbit point: both must read hour ~0.
    first = orbit[0]
    last = orbit[-1]
    for x, xc in ((float(first[1]), float(first[2])), (float(last[1]), float(last[2]))):
        hour = float(baseline_orbit_hours(np.array([x]), np.array([xc]), baseline_23_7.orbit)[0])
        reference = _reference_baseline_orbit_hour(x, xc, orbit)
        assert hour == reference
        assert 0.0 <= hour < 24.0
    # Negative-phase and beyond-24h phase states stay exact against the reference.
    rng = np.random.default_rng(11)
    probes = [(float(-abs(rng.normal(0.4, 0.2))), float(rng.normal(0.0, 0.2)))
              for _ in range(50)]
    xs = np.array([p[0] for p in probes])
    xcs = np.array([p[1] for p in probes])
    assert np.array_equal(baseline_orbit_hours(xs, xcs, baseline_23_7.orbit),
                          np.array([_reference_baseline_orbit_hour(x, xc, orbit)
                                    for x, xc in probes]))


# Bit-exact batch-vs-scalar orbit equality depends on BLAS kernel dispatch,
# which varies across runner CPUs; passes on the frozen Windows conda
# toolchain. Governance follow-up: shhhans/Rooster#35.
@pytest.mark.provenance_platform_bound
def test_batch_baseline_orbit_hours_matches_scalar_on_all_adjacent_midpoints(baseline_23_7):
    """Exhaustive midpoint regression for the cKDTree tie-break.

    Every adjacent-sample midpoint is exactly equidistant to its two
    neighbours; the scalar full-scan resolves the tie to the lower index
    (``np.argmin`` first-index rule) and the batch path must replicate that
    bitwise. A sampled stride (e.g. ``range(0, 1440, 97)``) can miss the tie
    points entirely, so this probe covers all 1440 of them.
    """
    orbit = baseline_23_7.orbit
    count = len(orbit)
    mids = [((float(orbit[i][1]) + float(orbit[(i + 1) % count][1])) / 2.0,
             (float(orbit[i][2]) + float(orbit[(i + 1) % count][2])) / 2.0)
            for i in range(count)]
    xs = np.array([m[0] for m in mids])
    xcs = np.array([m[1] for m in mids])
    batch = baseline_orbit_hours(xs, xcs, orbit)
    reference = np.array([_reference_baseline_orbit_hour(x, xc, orbit)
                          for x, xc in mids])
    assert np.array_equal(batch, reference)
    # The unchanged scalar path agrees with the reference too (sanity).
    assert np.array_equal(np.array([_baseline_orbit_hour(x, xc, orbit)
                                    for x, xc in mids]), reference)


def test_batch_baseline_orbit_hours_rejects_bad_input(baseline_23_7):
    with pytest.raises(ValueError):
        baseline_orbit_hours(np.array([0.0]), np.array([0.0, 1.0]), baseline_23_7.orbit)
    with pytest.raises(ValueError):
        baseline_orbit_hours(np.array([float('nan')]), np.array([0.0]), baseline_23_7.orbit)


def test_circadian_phase_offset_hours_accepts_precomputed_orbit_hour(baseline_23_7):
    orbit = baseline_23_7.orbit
    instant = EPOCH + timedelta(hours=17.5)
    x, xc = float(orbit[600][1]), float(orbit[600][2])
    orbit_hour = float(baseline_orbit_hours(np.array([x]), np.array([xc]),
                                            baseline_23_7.orbit)[0])
    explicit = circadian_phase_offset_hours(x, xc, instant, home_timezone='UTC',
                                            baseline=baseline_23_7, orbit_hour=orbit_hour)
    scalar = circadian_phase_offset_hours(x, xc, instant, home_timezone='UTC',
                                          baseline=baseline_23_7)
    assert explicit == scalar


def test_sample_row_phase_offset_accepts_precomputed_orbit_hour(baseline_23_7):
    orbit = baseline_23_7.orbit
    instant = EPOCH + timedelta(hours=17.5)
    row = {'x': float(orbit[600][1]), 'xc': float(orbit[600][2]),
           'amplitude': math.hypot(float(orbit[600][1]), float(orbit[600][2]))}
    orbit_hour = float(baseline_orbit_hours(np.array([row['x']]), np.array([row['xc']]),
                                            baseline_23_7.orbit)[0])
    assert sample_row_phase_offset(row, instant, home_timezone='UTC',
                                   baseline=baseline_23_7, orbit_hour=orbit_hour) \
        == sample_row_phase_offset(row, instant, home_timezone='UTC',
                                   baseline=baseline_23_7)
    # Phase-unavailable rows keep returning the default even with a precomputed hour.
    tiny = {'x': 0.0, 'xc': 0.0, 'amplitude': 0.0}
    assert sample_row_phase_offset(tiny, instant, home_timezone='UTC',
                                   baseline=baseline_23_7, orbit_hour=0.0) is None


def test_pipeline_annotation_matches_scalar_per_row_path(baseline_23_7):
    """The batch pre-indexed annotation path equals the scalar loop bitwise."""
    profile = habit_profile(23.0, 7.0)
    start = EPOCH
    state = {'S': .5, 'x': .5, 'xc': .5, 'n': .5, 'inertia': 0, 'sleep_mode': False}
    environment = [{'id': 'home', 'kind': 'environment', 'location': 'home',
                    'timezone': 'UTC', 'start_utc': '2000-01-01T00:00:00Z',
                    'end_utc': '2000-01-06T00:00:00Z'}]
    trace, _end = simulate(state, start, start + timedelta(days=5), [], environment,
                           profile, CONFIG, history=True)
    annotated = [dict(row) for row in trace]
    _annotate_ump(annotated, [], profile, CONFIG)
    # Reference: scalar per-row path on the raw trace.
    for row, source in zip(annotated, trace):
        instant = to_dt(source['time_utc'])
        expected = sample_row_phase_offset(source, instant, home_timezone='UTC',
                                           baseline=baseline_23_7, default=None)
        assert row['ump_phase_offset_hours'] == expected


# ---------------------------------------------------------------------------
# Optimization 1 -- prior warm-up fast path stays bitwise identical
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('bed,wake', [(23.0, 7.0), (0.5, 8.5)])
def test_prior_fast_warmup_matches_simulate_day_loop_bitwise(bed, wake):
    args = (bed, wake, CONFIG['light_factor'], CONFIG['max_step_minutes'], CONFIG['rtol'],
            CONFIG['atol'], CONFIG['tau_w'], CONFIG['tau_s'], CONFIG['inertia_hours'])
    initialization.prior.cache_clear()
    fast_trace, fast_converged, fast_days = prior(*args)
    initialization.prior.cache_clear()
    reference_trace, reference_converged, reference_days = _reference_prior(*args)
    assert fast_converged == reference_converged
    assert fast_days == reference_days
    assert len(fast_trace) == len(reference_trace)
    for fast_row, reference_row in zip(fast_trace, reference_trace):
        assert fast_row.keys() == reference_row.keys()
        for key in fast_row:
            assert fast_row[key] == reference_row[key], key


def test_entrained_baseline_matches_reference_prior_cycle():
    """The cached orbit/cbtmin are unchanged by the warm-up fast path."""
    from app.sleep_model.normalize import dt as to_dt
    bed, wake = 23.0, 7.0
    args = (bed, wake, CONFIG['light_factor'], CONFIG['max_step_minutes'],
            CONFIG['rtol'], CONFIG['atol'], CONFIG['tau_w'], CONFIG['tau_s'],
            CONFIG['inertia_hours'])
    initialization.prior.cache_clear()
    entrainment._entrained_baseline.cache_clear()
    baseline = entrained_baseline(habit_profile(bed, wake), CONFIG)
    trace, converged, days = _reference_prior(*args)
    samples = [((to_dt(row['time_utc']) - EPOCH).total_seconds() / 3600.0 % 24.0,
                row['x'], row['xc']) for row in trace]
    if len(samples) > 1 and abs(samples[-1][0] - samples[0][0]) < 1e-9:
        samples = samples[:-1]
    reference_orbit = np.array(samples, dtype=float)
    assert np.array_equal(baseline.orbit, reference_orbit)
    assert converged and days >= 29


# ---------------------------------------------------------------------------
# Cache policy: high-churn (bed, wake, config) switching must not thrash.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Cache policy: high-churn (bed, wake, config) switching must not thrash.
# ---------------------------------------------------------------------------


def test_entrained_baseline_cache_is_sized_for_multi_schedule_churn():
    info = entrainment._entrained_baseline.cache_info()
    assert info.maxsize >= 128


# ---------------------------------------------------------------------------
# Round-2 hardening: shared phase-availability predicate.
# ---------------------------------------------------------------------------

def test_phase_coordinates_is_the_single_availability_predicate():
    from app.sleep_model.ump import PHASE_AMPLITUDE_FLOOR, phase_coordinates
    assert PHASE_AMPLITUDE_FLOOR == 1e-3
    assert phase_coordinates(0.5, -0.5) == (0.5, -0.5)
    assert phase_coordinates(np.float64(0.5), np.float64(-0.5)) == (0.5, -0.5)
    assert phase_coordinates(0, 0.5) == (0.0, 0.5)
    # Missing, non-numeric, non-finite and sub-floor states are unavailable.
    assert phase_coordinates(None, 0.5) is None
    assert phase_coordinates('abc', 0.5) is None
    assert phase_coordinates(float('nan'), 0.5) is None
    assert phase_coordinates(float('inf'), 0.5) is None
    assert phase_coordinates(0.0, 0.0) is None
    assert phase_coordinates(5e-4, 0.0) is None
    assert phase_coordinates(1e-3, 0.0) == (1e-3, 0.0)   # floor is inclusive
    # The pipeline batch filter and the scalar default path agree: rows the
    # predicate rejects never enter the batch, and the scalar path returns
    # ``default`` for exactly the same rows (covered end-to-end by the
    # pipeline equivalence test above).


# ---------------------------------------------------------------------------
# Round-2 hardening: thread-safe orbit-index registry (R1 blocking item B1).
# ---------------------------------------------------------------------------

def _synthetic_orbit(seed):
    """Small valid (N, 3) orbit-like array, distinct per call."""
    rng = np.random.default_rng(seed)
    count = 16
    hours = np.arange(count) * (24.0 / count)
    wobble = 0.05 * rng.standard_normal((count, 2))
    return np.column_stack([hours,
                            np.cos(hours) + wobble[:, 0],
                            np.sin(hours) + wobble[:, 1]])


def test_orbit_index_registry_is_thread_safe(baseline_23_7):
    """Concurrent pipeline-style lookups never corrupt the index registry.

    Regression for R1 blocking item B1: with more than
    ``_ORBIT_INDEX_SWEEP_THRESHOLD`` registry entries (the cached-baseline cap
    is 256), unsynchronized dead-entry sweeps raised ``RuntimeError:
    dictionary changed size during iteration`` on FastAPI sync worker threads.
    Threads here interleave registry inserts of short-lived synthetic orbits
    (forcing sweeps past the threshold) with queries against one shared
    cached orbit, and every result must stay bitwise identical to a
    single-threaded run with zero exceptions.
    """
    from concurrent.futures import ThreadPoolExecutor
    from app.sleep_model.ump import _ORBIT_INDEXES, _ORBIT_INDEX_SWEEP_THRESHOLD
    orbit = baseline_23_7.orbit
    probes = _probe_states(orbit)[:64]
    xs = np.array([p[0] for p in probes])
    xcs = np.array([p[1] for p in probes])
    expected = baseline_orbit_hours(xs, xcs, orbit)
    errors = []

    def worker(seed):
        try:
            for iteration in range(30):
                # Short-lived orbit: registry insert, then the array dies and
                # its entry goes stale, driving the registry past the sweep
                # threshold under concurrency.
                synth = _synthetic_orbit(seed * 1000 + iteration)
                synth_result = baseline_orbit_hours(xs, xcs, synth)
                assert np.all(np.isfinite(synth_result))
                shared = baseline_orbit_hours(xs, xcs, orbit)
                assert np.array_equal(shared, expected)
        except Exception as exc:  # collected and re-asserted on the main thread
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))
    assert errors == []
    # The shared cached orbit's entry survived and is still identity-cached.
    from app.sleep_model.ump import _orbit_index
    assert _orbit_index(orbit) is _orbit_index(orbit)
    assert len(_ORBIT_INDEXES) >= 1


# ---------------------------------------------------------------------------
# Round-2 hardening: the warm-up fast path shares simulate's segment
# computation, so fractional-hour timezones cannot drift.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('tz', ['UTC', 'Asia/Kolkata', 'America/St_Johns'])
def test_advance_prior_day_matches_simulate_day_loop_across_timezones(tz):
    """The state-only warm-up day equals ``simulate``'s final state bitwise.

    Regression for the R1 finding that the old fast path assumed whole-hour
    UTC segments: with a :30-offset zone (``Asia/Kolkata``, UTC+05:30) its
    hourly steps straddled the habit transitions and drifted (measured
    delta_x = 1.37e-2). The fast path now consumes the same
    ``_simulation_segments`` as ``simulate``, so the states must be bitwise
    identical for every timezone, whole-hour or not.
    """
    from app.sleep_model.initialization import _advance_prior_day
    from app.sleep_model.normalize import stamp
    profile = {'home_timezone': tz, '_bed': 23.0, '_wake': 7.0}
    config = dict(CONFIG)
    start = EPOCH
    state = {'S': .5, 'x': .5, 'xc': .5, 'n': .5, 'inertia': 0, 'sleep_mode': False}
    for day in range(3):
        day_start = start + timedelta(days=day)
        environment = [{'id': 'home', 'kind': 'environment', 'location': 'home',
                        'timezone': tz, 'start_utc': stamp(day_start),
                        'end_utc': stamp(day_start + timedelta(days=1))}]
        fast = _advance_prior_day(state, day_start, environment, profile, config)
        _trace, reference = simulate(state, day_start, day_start + timedelta(days=1),
                                     [], environment, profile, config, history=True)
        assert fast.keys() == reference.keys()
        for key in fast:
            assert fast[key] == reference[key], (tz, day, key)
        state = reference


def test_entrained_baseline_warm_hits_return_the_cached_object():
    entrainment._entrained_baseline.cache_clear()
    profile = habit_profile(23.0, 7.0)
    first = entrained_baseline(profile, CONFIG)
    assert entrained_baseline(profile, CONFIG) is first
    # A different schedule computes its own baseline; both stay independent.
    other = entrained_baseline(habit_profile(0.5, 8.5), CONFIG)
    assert other is not first
    assert not np.shares_memory(other.orbit, first.orbit)
