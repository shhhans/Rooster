"""Mechanism tests for the McCauley et al. (2024) dynamic sleep-inertia overlay.

The overlay is a default-off Layer 1 feature flag (``enable_sleep_inertia``).
Tests target the canonical ``app.sleep_model.api`` seam only: flag-off
backwards compatibility, exponential awake decay, duration-dependent sleep
build-up (peak after ~1.2-1.3 h vs a short nap), and the exposed
``RT_eff = P + xi_h * h`` output when enabled. No scientific effectiveness or
Layer 2 metric assertions live here.
"""
from datetime import datetime, timedelta, timezone
import math

import pytest

from app.sleep_model import api

UTC = timezone.utc
NOW = datetime(2027, 1, 5, 12, tzinfo=UTC)


def _iso(value):
    return value.astimezone(UTC).isoformat().replace('+00:00', 'Z')


def _snapshot():
    return {
        'snapshot_id': 'sleep-inertia-mechanism',
        'revision': 1,
        'now_utc': _iso(NOW),
        'horizon_end_utc': _iso(NOW + timedelta(days=1)),
        'profile': {'home_timezone': 'UTC', 'habit_bed_local': '23:00',
                    'habit_wake_local': '07:00', 'sleep_need_hours': 8},
        'initial_state': {},
        'events': [],
    }


def _block(start_hours, end_hours):
    return {
        'id': 'sleep-block',
        'start_utc': _iso(NOW + timedelta(hours=start_hours)),
        'end_utc': _iso(NOW + timedelta(hours=end_hours)),
        'timezone': 'UTC',
        'role': 'main',
    }


def _instant(row):
    return datetime.fromisoformat(row['time_utc'].replace('Z', '+00:00'))


def _rows_between(result, start_hours, end_hours):
    start = NOW + timedelta(hours=start_hours)
    end = NOW + timedelta(hours=end_hours)
    return [row for row in result['trace'] if start <= _instant(row) <= end]


@pytest.fixture(scope='module')
def short_sleep_run():
    """A 6 h forecast window with a 4 h sleep block starting 1 h after now."""
    snapshot = _snapshot()
    blocks = [_block(1.0, 5.0)]
    end = _iso(NOW + timedelta(hours=6))
    default = api.compute(snapshot, blocks, end_utc=end)
    enabled = api.compute(snapshot, blocks, end_utc=end, enable_sleep_inertia=True)
    return snapshot, blocks, end, default, enabled


def test_flag_off_is_byte_identical_to_default(short_sleep_run):
    snapshot, blocks, end, default, _ = short_sleep_run
    explicit = api.compute(snapshot, blocks, end_utc=end, enable_sleep_inertia=False)
    configured = api.compute(snapshot, blocks, end_utc=end,
                             config={'enable_sleep_inertia': False})
    assert explicit == default
    assert configured == default
    assert 'sleep_inertia' not in default
    assert 'ump_RT_eff_ms' not in default['units']
    assert 'ump_sleep_inertia_h' not in default['units']
    assert all('ump_sleep_inertia_h' not in row and 'ump_RT_eff_ms' not in row
               for row in default['trace'])
    with pytest.raises(ValueError, match='enable_sleep_inertia must be boolean'):
        api.compute(snapshot, blocks, end_utc=end, enable_sleep_inertia='yes')


def test_awake_h_decays_exponentially_with_literature_half_life():
    parameters = api.MCCAULEY2024_SLEEP_INERTIA_PARAMETERS
    assert parameters['nu'] == pytest.approx(1.37)
    assert parameters['gamma'] == pytest.approx(0.71)
    assert parameters['xi_h'] == pytest.approx(1.09)
    half_life = math.log(2.0) / parameters['nu']
    assert half_life == pytest.approx(0.51, abs=0.01)
    assert api.advance_sleep_inertia(1.0, half_life, asleep=False) == pytest.approx(0.5, abs=1e-12)
    # 4.5 half-lives (~2.5 h) leave under 5% of the initial inertia effect.
    assert api.advance_sleep_inertia(1.0, 2.5, asleep=False) < 0.05
    assert api.advance_sleep_inertia(1.0, 0.0, asleep=False) == 1.0
    with pytest.raises(ValueError):
        api.advance_sleep_inertia(1.0, -1.0, asleep=False)
    with pytest.raises(ValueError, match='alertness_ms'):
        api.advance_sleep_inertia(1.0, 1.0, asleep=True)


def test_sleep_h_accumulates_and_peaks_near_1_3_hours():
    snapshot = _snapshot()
    end = _iso(NOW + timedelta(hours=6))
    long_sleep = api.compute(snapshot, [_block(1.0, 5.0)], end_utc=end,
                             enable_sleep_inertia=True)
    short_nap = api.compute(snapshot, [_block(1.0, 1.4)], end_utc=end,
                            enable_sleep_inertia=True)
    sleep_rows = [row for row in _rows_between(long_sleep, 1.0, 5.0) if row['asleep']]
    by_elapsed = {round((_instant(row) - (NOW + timedelta(hours=1))).total_seconds() / 3600.0,
                        6): row for row in sleep_rows}
    early = by_elapsed[0.25]
    peak_row = max(sleep_rows, key=lambda row: row['ump_sleep_inertia_h'])
    peak_elapsed = (_instant(peak_row) - (NOW + timedelta(hours=1))).total_seconds() / 3600.0
    assert 1.0 <= peak_elapsed <= 1.6
    assert peak_row['ump_sleep_inertia_h'] > 1.5 * early['ump_sleep_inertia_h']
    assert peak_row['ump_sleep_inertia_h'] > sleep_rows[-1]['ump_sleep_inertia_h']
    assert by_elapsed[1.25]['ump_sleep_inertia_h'] > 1.5 * by_elapsed[0.25]['ump_sleep_inertia_h']
    nap_h = max(row['ump_sleep_inertia_h'] for row in _rows_between(short_nap, 1.0, 1.4))
    assert peak_row['ump_sleep_inertia_h'] > 1.3 * nap_h


def test_enabled_flag_exposes_rt_eff_at_api_seam(short_sleep_run):
    snapshot, blocks, end, _, enabled = short_sleep_run
    configured = api.compute(snapshot, blocks, end_utc=end,
                             config={'enable_sleep_inertia': True})
    assert configured == enabled
    assert enabled['sleep_inertia']['enabled'] is True
    assert enabled['sleep_inertia']['parameters'] == api.MCCAULEY2024_SLEEP_INERTIA_PARAMETERS
    assert 'ump_RT_eff_ms' in enabled['units']
    assert 'ms' in enabled['units']['ump_sleep_inertia_h']
    assert 'PVT millisecond scale' in enabled['units']['ump_sleep_inertia_h']
    assert enabled['sleep_inertia']['initial_h'] == 0.0
    assert enabled['sleep_inertia']['initialization'] == 'zero_at_first_trace_row'
    assert 'not replayed into h(t)' in enabled['sleep_inertia']['limitation']
    assert any('seeded at 0.0 at the first trace row' in assumption
               for assumption in enabled['assumptions'])
    # The first trace row starts from h = 0, so its RT_eff equals alertness.
    assert enabled['trace'][0]['ump_sleep_inertia_h'] == 0.0
    assert enabled['trace'][0]['ump_RT_eff_ms'] == enabled['trace'][0]['ump_alertness_ms']
    for row in enabled['trace']:
        expected = row['ump_alertness_ms'] + 1.09 * row['ump_sleep_inertia_h']
        assert row['ump_RT_eff_ms'] == pytest.approx(expected, abs=1e-9)
        assert row['ump_RT_eff_ms'] >= row['ump_alertness_ms']
    assert api.sleep_inertia_rt_eff(300.0, 10.0) == pytest.approx(310.9, abs=1e-12)
    # Post-wake rows retain the accumulated h and decay it exponentially.
    wake_time = NOW + timedelta(hours=5)
    at_wake = min(enabled['trace'], key=lambda row: abs((_instant(row) - wake_time).total_seconds()))
    after = min(enabled['trace'], key=lambda row: abs(
        (_instant(row) - (wake_time + timedelta(hours=1))).total_seconds()))
    assert at_wake['asleep'] is False
    assert at_wake['ump_sleep_inertia_h'] > 0.0
    assert after['ump_sleep_inertia_h'] / at_wake['ump_sleep_inertia_h'] == pytest.approx(
        math.exp(-1.37), rel=0.02, abs=0.0)
