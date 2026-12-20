"""Reproducible micro-benchmark for the Issue #7 entrainment hotspots.

Run from the repository root with the 205agent interpreter:
    python -m benchmarks.issue7_entrainment_perf

Read-only: everything runs on synthetic habitual profiles entirely in
memory; no database files are read or written. Measures the optimizations
shipped for Issue #7 (PR #20):

1. ``entrained_baseline`` cold start per (bed, wake) schedule -- dominated by
   the cached ``initialization.prior`` warm-up, which runs its warm-up days
   through the state-only fast path (shared ``simulate`` segments, no
   minute-grid row construction) and re-runs only the converged day fully;
2. warm cache hits, plus a 40-schedule churn sweep followed by re-hits of
   the first five schedules (cache-thrash guard; ``maxsize=256``);
3. nearest baseline-orbit-hour lookup over a 30-day minute trace: the
   original scalar full-scan per row vs the pre-indexed cKDTree batch path,
   including the maximum absolute error between the two (must be exactly 0)
   and the end-to-end ``_annotate_ump`` annotation time.
"""
from time import perf_counter
from datetime import datetime, timedelta, timezone
import json

import numpy as np

from app.sleep_model.contracts import physiological_configuration
from app.sleep_model import entrainment, initialization
from app.sleep_model.entrainment import entrained_baseline
from app.sleep_model.pipeline import _annotate_ump
from app.sleep_model.simulation import simulate
from app.sleep_model.ump import _baseline_orbit_hour, baseline_orbit_hours

UTC = timezone.utc
EPOCH = datetime(2000, 1, 1, tzinfo=UTC)
CONFIG = physiological_configuration()

#: Schedules spanning the plausible bed/wake space (including a split wrap
#: case and quarter-hour offsets) -- the same set the PR benchmarks report.
SCHEDULES = [('23:00', '07:00'), ('00:30', '08:30'), ('22:00', '06:00'),
             ('01:00', '09:00'), ('23:45', '07:15')]


def _profile(bed, wake):
    return {'home_timezone': 'UTC', '_bed': bed, '_wake': wake}


def _clear_caches():
    entrainment._entrained_baseline.cache_clear()
    initialization.prior.cache_clear()


def _hours(bed_wake):
    bed, wake = bed_wake
    return (float(bed[:2]) + float(bed[3:]) / 60.0,
            float(wake[:2]) + float(wake[3:]) / 60.0)


def cold_starts():
    """Cold ``entrained_baseline`` per schedule, then warm hits."""
    results = {}
    for bed_wake in SCHEDULES:
        bed, wake = _hours(bed_wake)
        _clear_caches()
        start = perf_counter()
        baseline = entrained_baseline(_profile(bed, wake), CONFIG)
        cold = perf_counter() - start
        start = perf_counter()
        for _ in range(100):
            entrained_baseline(_profile(bed, wake), CONFIG)
        results['/'.join(bed_wake)] = {
            'cold_start_seconds': cold,
            'warm_hit_seconds': (perf_counter() - start) / 100,
            'cbtmin_local_hour': baseline.cbtmin_local_hour,
        }
    return results


def cache_churn():
    """40 distinct schedules, then re-hit the first five (thrash guard)."""
    _clear_caches()
    schedules = [(20.0 + 0.25 * i, (20.0 + 0.25 * i + 8.0) % 24.0) for i in range(40)]
    start = perf_counter()
    first = [entrained_baseline(_profile(bed, wake), CONFIG) for bed, wake in schedules]
    cold_sweep = perf_counter() - start
    start = perf_counter()
    rehit = [entrained_baseline(_profile(bed, wake), CONFIG) for bed, wake in schedules[:5]]
    rehit_seconds = perf_counter() - start
    return {'churn_40_cold_seconds': cold_sweep,
            'rehit_first_5_seconds': rehit_seconds,
            'first_5_served_from_cache': all(a is b for a, b in zip(first[:5], rehit))}


def _thirty_day_trace(profile):
    state = {'S': .5, 'x': .5, 'xc': .5, 'n': .5, 'inertia': 0, 'sleep_mode': False}
    environment = [{'id': 'home', 'kind': 'environment', 'location': 'home',
                    'timezone': 'UTC', 'start_utc': '2000-01-01T00:00:00Z',
                    'end_utc': '2000-02-01T00:00:00Z'}]
    trace, _end = simulate(state, EPOCH, EPOCH + timedelta(days=30), [], environment,
                           profile, CONFIG, history=True)
    return trace


def orbit_lookup():
    """Scalar full-scan vs pre-indexed cKDTree batch over a 30-day trace."""
    bed, wake = _hours(('23:00', '07:00'))
    profile = _profile(bed, wake)
    _clear_caches()
    baseline = entrained_baseline(profile, CONFIG)
    trace = _thirty_day_trace(profile)
    xs = np.array([row['x'] for row in trace])
    xcs = np.array([row['xc'] for row in trace])
    start = perf_counter()
    scalar = np.array([_baseline_orbit_hour(x, xc, baseline.orbit) for x, xc in zip(xs, xcs)])
    scalar_seconds = perf_counter() - start
    start = perf_counter()
    batch = baseline_orbit_hours(xs, xcs, baseline.orbit)
    batch_seconds = perf_counter() - start
    # End-to-end annotation with the batch precompute (warm baseline cache).
    annotated = [dict(row) for row in trace]
    start = perf_counter()
    _annotate_ump(annotated, [], profile, CONFIG)
    annotate_seconds = perf_counter() - start
    return {'trace_rows': len(trace),
            'scalar_full_scan_seconds': scalar_seconds,
            'batch_indexed_seconds': batch_seconds,
            'batch_speedup': scalar_seconds / batch_seconds,
            'max_abs_err_scalar_vs_batch': float(np.max(np.abs(scalar - batch))),
            'annotate_30d_seconds': annotate_seconds}


def run():
    return {'cold_starts': cold_starts(),
            'cache_churn': cache_churn(),
            'orbit_lookup': orbit_lookup()}


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
