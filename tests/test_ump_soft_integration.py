"""Soft-feasibility integration: UMP/Vital-Lopez outputs across the planning
contracts (sleep_forecast, sleep_feasibility, reactive_review).

The legacy hard-threshold fields keep their semantics; the soft layer adds
continuous, serializable physiological metrics as new fields.
"""
from datetime import datetime, timedelta, timezone

import pytest

from app.contracts.time import dt
from app.planning.sleep_feasibility import assess_soft_feasibility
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


def test_assess_soft_feasibility_covers_ordered_proposals():
    nap = {'id': 'nap', 'start_utc': iso(ANCHOR + timedelta(hours=3)),
           'end_utc': iso(ANCHOR + timedelta(hours=7))}
    main = {'id': 'main', 'start_utc': iso(datetime(2027, 1, 5, 23, 0, tzinfo=UTC)),
            'end_utc': iso(datetime(2027, 1, 6, 7, 0, tzinfo=UTC))}
    report = assess_soft_feasibility([nap, main], anchor_utc=ANCHOR,
                                     observed_sleep=observed_nights(ANCHOR))
    assert report['kernel'] == 'ump-vl2021-bprime'
    assert [row['proposal_id'] for row in report['proposals']] == ['nap', 'main']
    for row in report['proposals']:
        assert row['sleep_latency_minutes'] > 0
        assert row['soft_score'] == pytest.approx(
            1.0 / (1.0 + row['sleep_latency_minutes'] / 10.0))
        assert row['planned_hours'] > 0
        assert row['truncation_deficit_hours'] >= 0
        assert row['unfilled_plan_hours'] >= 0
        assert row['cliff_side'] in ('short_nap', 'long_sleep', None)
    nap_row, main_row = report['proposals']
    # The 4 h afternoon nap over-allocates against the short natural duration:
    # the plan cannot be filled, and no natural sleep is truncated.
    assert nap_row['unfilled_plan_hours'] > 0
    assert nap_row['truncation_deficit_hours'] == pytest.approx(0.0, abs=1e-9)
    # After a full afternoon nap the night block starts from the planned-nap
    # state: under the Issue #13 calibrated kernel the sleep-deprived 23:00
    # onset spontaneously extends to ~8.17 h, slightly past the 8 h window --
    # the report quantifies that truncation instead of a binary pass/fail.
    assert main_row['unfilled_plan_hours'] == pytest.approx(0.0, abs=1e-9)
    assert main_row['truncation_deficit_hours'] == pytest.approx(0.17, abs=0.02)
    # The nap onset sits on the short-nap side of the bifurcation (critical
    # onset ~18:30 local for this state under the calibrated origin).
    assert nap_row['cliff_side'] == 'short_nap'
    assert report['soft_status'] in ('ok', 'risk')
    assert report['soft_issues'] == [dict(item) for item in report['soft_issues']]
    assert 'assumptions' in report and report['assumptions']


def test_assess_soft_feasibility_validates_proposal_ordering():
    good = {'id': 'a', 'start_utc': iso(ANCHOR + timedelta(hours=1)),
            'end_utc': iso(ANCHOR + timedelta(hours=2))}
    with pytest.raises(ValueError):
        assess_soft_feasibility([good, dict(good, id='a')], anchor_utc=ANCHOR)  # duplicate id
    with pytest.raises(ValueError):
        assess_soft_feasibility([good, dict(good, id='b', start_utc=iso(ANCHOR + timedelta(minutes=30)),
                                            end_utc=iso(ANCHOR + timedelta(hours=3)))],
                                anchor_utc=ANCHOR)  # out of order
    with pytest.raises(ValueError):
        assess_soft_feasibility([dict(good, start_utc=iso(ANCHOR), end_utc=iso(ANCHOR))],
                                anchor_utc=ANCHOR)  # empty interval


def test_assess_soft_feasibility_uses_explicit_phase_offset():
    nap = {'id': 'nap', 'start_utc': iso(datetime(2027, 1, 5, 20, 0, tzinfo=UTC)),
           'end_utc': iso(datetime(2027, 1, 5, 23, 0, tzinfo=UTC))}
    plain = assess_soft_feasibility([nap], anchor_utc=ANCHOR)['proposals'][0]
    shifted = assess_soft_feasibility([nap], anchor_utc=ANCHOR,
                                      phase_offset_hours=6.0)['proposals'][0]
    assert shifted['sleep_latency_minutes'] != plain['sleep_latency_minutes']
    # +6 h internal offset: local 20:00 feels like body 02:00 -> short SOL.
    assert shifted['sleep_latency_minutes'] < plain['sleep_latency_minutes']


def test_review_attaches_soft_feasibility_without_touching_legacy_fields():
    from tests.test_sleep_model_v2 import NOW, opportunity, synthetic_snapshot
    from app.planning import reactive_review

    snapshot = synthetic_snapshot(duty=False)
    blocks = [opportunity(NOW + timedelta(hours=3), NOW + timedelta(hours=11))]
    window = (iso(NOW), iso(NOW + timedelta(days=1)))
    result = reactive_review.review(snapshot, blocks, window)
    assert 'soft_feasibility' in result
    soft = result['soft_feasibility']
    assert soft['kernel'] == 'ump-vl2021-bprime'
    assert len(soft['proposals']) == 1
    assert {'sleep_latency_minutes', 'spontaneous_sleep_duration_hours',
            'truncation_deficit_hours', 'cliff_margin_hours'} <= set(soft['proposals'][0])
    # Legacy contract fields keep their semantics.
    for key in ('issues', 'feasible', 'start_utc', 'end_utc', 'physiological_loss'):
        assert key in result
    assert 'sleep_pressure' in result


def test_review_soft_block_absent_when_model_unavailable():
    from tests.test_sleep_model_v2 import NOW, opportunity, synthetic_snapshot
    from app.planning import reactive_review

    snapshot = synthetic_snapshot(duty=False)
    overlapping = [opportunity(NOW, NOW + timedelta(hours=4), identifier='one'),
                   opportunity(NOW + timedelta(hours=2), NOW + timedelta(hours=6), identifier='two')]
    window = (iso(NOW), iso(NOW + timedelta(days=1)))
    result = reactive_review.review(snapshot, overlapping, window)
    assert result.get('model_unavailable') == 'overlapping sleep opportunities'
    assert 'soft_feasibility' not in result
