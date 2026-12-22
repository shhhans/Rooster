from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from app.domain.timeline.baseline import generate_baseline
from app.main import create_app


def test_actual_sleep_and_personal_changes_are_persisted(tmp_path):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    before, after = now - timedelta(hours=10), now - timedelta(hours=3)
    profile = {'home_timezone': 'UTC', 'preferred_sleep_start_hour': 23, 'sleep_need_hours': 8}
    with TestClient(create_app(str(tmp_path / 'timeline.db'))) as client:
        store = client.app.state.timeline_service.store
        generate_baseline(store, 'Eva', now.date(), now.date(), profile)
        body = {'user_id': 'Eva', 'dedupe_key': 'actual', 'sleep_start': before.replace(tzinfo=None).isoformat(),
                'sleep_end': after.replace(tzinfo=None).isoformat(), 'timezone': 'UTC', 'source': 'manual'}
        result = client.post('/timeline/sleep/events', json=body)
        assert result.status_code == 200
        assert result.json()['source'] == 'user' and result.json()['realization'] == 'actual'
        assert client.post('/timeline/sleep/events', json=body).json()['event_id'] == result.json()['event_id']
        result = client.post(f"/timeline/sleep/events/{result.json()['event_id']}/correct", json={
            'sleep_start': (before + timedelta(minutes=30)).replace(tzinfo=None).isoformat(),
            'sleep_end': after.replace(tzinfo=None).isoformat(), 'timezone': 'UTC'})
        assert result.status_code == 200
        assert client.post(f"/timeline/sleep/events/{result.json()['event_id']}/retract", json={'reason': 'correction'}).status_code == 200
        personal = {'user_id': 'Eva', 'dedupe_key': 'meeting', 'occurred_at': now.replace(tzinfo=None).isoformat(),
                    'timezone': 'UTC', 'source': 'user', 'status': 'planned', 'title': 'meeting',
                    'payload': {'end_utc': (now + timedelta(hours=1)).isoformat()}}
        result = client.post('/timeline/schedule/events', json=personal)
        assert result.status_code == 200
        result = client.post(f"/timeline/schedule/events/{result.json()['event_id']}/correct", json={
            'occurred_at': (now + timedelta(hours=2)).replace(tzinfo=None).isoformat(), 'timezone': 'UTC',
            'status': 'planned', 'title': 'meeting', 'payload': {'end_utc': (now + timedelta(hours=4)).isoformat()}})
        assert result.status_code == 200
        assert client.post(f"/timeline/schedule/events/{result.json()['event_id']}/retract", json={'reason': 'cancelled'}).status_code == 200
        assert store.connection.execute('SELECT COUNT(*) FROM reactive_jobs').fetchone()[0] == 0


def test_actual_sleep_cannot_be_future_or_overwrite_planned_baseline(tmp_path):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    with TestClient(create_app(str(tmp_path / 'timeline.db'))) as client:
        future = {'user_id': 'Eva', 'dedupe_key': 'future', 'sleep_start': now.replace(tzinfo=None).isoformat(),
                  'sleep_end': (now + timedelta(hours=2)).replace(tzinfo=None).isoformat(), 'timezone': 'UTC'}
        assert client.post('/timeline/sleep/events', json=future).status_code == 400
        store = client.app.state.timeline_service.store
        generate_baseline(store, 'Eva', now.date(), now.date(), {'home_timezone': 'UTC', 'preferred_sleep_start_hour': 23, 'sleep_need_hours': 8})
        baseline = store.get_by_dedupe_key('Eva', 'sleep', 'baseline:' + now.date().isoformat())
        result = client.post(f'/timeline/sleep/events/{baseline.event_id}/correct', json={
            'sleep_start': (now - timedelta(hours=8)).replace(tzinfo=None).isoformat(),
            'sleep_end': (now - timedelta(hours=1)).replace(tzinfo=None).isoformat(), 'timezone': 'UTC'})
        assert result.status_code == 400
        assert store.get_by_id(baseline.event_id).realization == 'planned'
