"""Dynamic corrections, model continuity and numerical convergence."""
from copy import deepcopy
from datetime import timedelta
import pytest
from app.sleep_model.api import compute, phase_markers
from app.sleep_model.contracts import configuration
from app.sleep_model.initialization import build_state
from app.sleep_model.normalize import dt,normalize
from tests.test_sleep_model_v2 import synthetic_snapshot,iso,opportunity,NOW


def test_a25_early_waking_revises_state_without_reset():
    before = synthetic_snapshot(duty=False)
    revised = deepcopy(before)
    revised['events'][2] = dict(revised['events'][2], end_utc=iso(NOW-timedelta(hours=7)), revision=2)
    a = compute(before, end_utc=iso(NOW+timedelta(hours=2)))
    b = compute(revised, end_utc=iso(NOW+timedelta(hours=2)))
    assert b['initial_state']['S'] > a['initial_state']['S']
    assert b['initial_state']['input_prefix_hash'] != a['initial_state']['input_prefix_hash']


def test_a38_short_opportunity_is_not_predicted_sleep():
    snap = synthetic_snapshot(duty=False)
    short = opportunity(NOW+timedelta(hours=1), NOW+timedelta(hours=1, minutes=10))
    result = compute(snap, [short], end_utc=iso(NOW+timedelta(hours=2)), config={'latency_minutes': 15.0})
    assert result['predicted_sleep'] == []


def test_a46_preferences_do_not_change_physiological_trajectory():
    snap = synthetic_snapshot(duty=False)
    block = opportunity(NOW+timedelta(hours=7), NOW+timedelta(hours=15))
    original = compute(snap, [block], end_utc=iso(NOW+timedelta(hours=24)))
    snap['preferences'] = [{'id': 'bed', 'kind': 'bedtime', 'target': '23:00', 'timezone': 'UTC',
                            'tolerance': 0, 'scope_start_utc': iso(NOW), 'scope_end_utc': iso(NOW+timedelta(hours=24))}]
    revised = compute(snap, [block], end_utc=iso(NOW+timedelta(hours=24)))
    assert original['provenance']['trace_hash'] == revised['provenance']['trace_hash']


def test_a25_current_sleep_observation_has_no_second_latency_or_future_actual_tail():
    snap=synthetic_snapshot(duty=False)
    snap['sessions']={'ongoing':{'id':'ongoing','actual_start_utc':iso(NOW-timedelta(hours=2)),
        'actual_end_utc':None,'expected_end_utc':iso(NOW+timedelta(hours=2)),'planned_block_id':'main'}}
    result=compute(snap,end_utc=iso(NOW+timedelta(hours=4)))
    assert result['predicted_sleep'][0]['start_utc']==iso(NOW)
    assert result['trace'][0]['asleep'] is True
    assert all(dt(p['start_utc'])>=NOW for p in result['predicted_sleep'])


def test_a63_checkpoint_rejects_changed_prefix_and_rebuild_matches_uncached():
    snap=synthetic_snapshot(duty=False)
    normalized,_,_=normalize(snap,[],NOW)
    state,info=build_state(normalized,NOW,configuration())
    cached,_=build_state(normalized,NOW,configuration(),checkpoint=state)
    assert cached==state
    other=deepcopy(normalized)
    other['events'][0]['source']='revised-source'
    with pytest.raises(ValueError,match='checkpoint'):
        build_state(other,NOW,configuration(),checkpoint=state)


def test_a2_display_timezone_does_not_teleport_biological_state():
    snap=synthetic_snapshot(duty=False)
    a=compute(snap,end_utc=iso(NOW+timedelta(hours=2)))
    snap['display_timezone']='Pacific/Auckland'
    b=compute(snap,end_utc=iso(NOW+timedelta(hours=2)))
    assert a['provenance']['trace_hash']==b['provenance']['trace_hash']


@pytest.mark.slow
@pytest.mark.scientific
def test_a63_seven_day_state_and_phase_markers_converge_when_step_halves():
    snap=synthetic_snapshot(duty=False)
    snap['horizon_end_utc']=iso(NOW+timedelta(days=7))
    snap['events'][-1]['end_utc']=snap['horizon_end_utc']
    plans=[opportunity(NOW+timedelta(days=i,hours=11),NOW+timedelta(days=i,hours=19),identifier=f'night-{i}') for i in range(7)]
    a=compute(snap,plans)
    b=compute(snap,plans,config={'max_step_minutes':.5})
    for name in ('S','x','xc','n'):
        assert abs(a['final_state'][name]-b['final_state'][name])<1e-5
    am=phase_markers(a['trace']);bm=phase_markers(b['trace'])
    assert len(am)==len(bm)>0
    assert all(abs((dt(x['cbtmin_utc'])-dt(y['cbtmin_utc'])).total_seconds())<60 for x,y in zip(am,bm))


def test_checkpoint_invalidated_when_late_report_becomes_visible():
    snap=synthetic_snapshot(duty=False)
    record={'id':'late','kind':'sleep_actual','start_utc':iso(NOW-timedelta(hours=2)),
            'end_utc':iso(NOW-timedelta(hours=1)),'observed_at_utc':iso(NOW+timedelta(hours=1))}
    original=compute(snap,end_utc=iso(NOW+timedelta(hours=2)))
    snap['events'].append(record)
    unseen=compute(snap,end_utc=iso(NOW+timedelta(hours=2)))
    assert unseen['initial_state']==original['initial_state']
    snap['now_utc']=iso(NOW+timedelta(hours=1))
    seen=compute(snap,end_utc=iso(NOW+timedelta(hours=2)))
    assert seen['initial_state']['input_prefix_hash']!=unseen['initial_state']['input_prefix_hash']
