"""UMP/Vital-Lopez continuous sleep expectation outputs."""
from datetime import datetime, timedelta, timezone

import pytest

from app.sleep_model.api import sleep_expectation
from app.sleep_model.literature import advance_ump, initial_ump_state

UTC = timezone.utc
ANCHOR = datetime(2027, 1, 5, 12, 0, tzinfo=UTC)


def iso(value):
    return value.isoformat().replace('+00:00', 'Z')


def observed_nights(anchor, *, nights=3, sleep_hours=7.0):
    rows = []
    for days_ago in range(1, nights + 1):
        wake = anchor - timedelta(days=days_ago) + timedelta(hours=19)
        rows.append({'id': f'sleep-{days_ago}', 'kind': 'sleep_actual',
                     'start_utc': iso(wake - timedelta(hours=sleep_hours)),
                     'end_utc': iso(wake)})
    return rows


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
