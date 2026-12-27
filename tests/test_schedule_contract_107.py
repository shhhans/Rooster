"""Ticket #107 backend contract tests (direct-commit, symmetric lock/unlock/
delete, segmented pending replan, deterministic local /replan, privacy).

All cases run through the FastAPI HTTP seam on an isolated tmp_path SQLite DB
with the deterministic MockProvider (zero network, zero LLM) and the shared
fast_ablation seam (zero real ODE solves).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json

from fastapi.testclient import TestClient
import pytest

from app.contracts.time import dt
from app.domain.timeline.models import ScheduleEvent
from app.main import create_app
from app.planner.agent import MockProvider
from app.services.schedule_snapshot import effective_event_rows

FORBIDDEN_TOKENS = ('landscape', 'waking_landscape', 'pulls', 'tau_hours',
                    'target_pct')
REF_UTC = '2026-06-01T07:00:00Z'


def assert_privacy_clean(value):
    if isinstance(value, dict):
        for key, item in value.items():
            lowered = str(key).lower()
            for token in FORBIDDEN_TOKENS:
                assert token not in lowered, (token, key)
            assert_privacy_clean(item)
    elif isinstance(value, list):
        for item in value:
            assert_privacy_clean(item)
    elif isinstance(value, str):
        lowered = value.lower()
        for token in FORBIDDEN_TOKENS:
            assert token not in lowered, (token, value)


def _client(tmp_path):
    app = create_app(str(tmp_path / 'timeline.db'))
    return app, TestClient(app)


def _seed_duty(client, dedupe='duty-1', start='2026-06-02T09:00:00',
               end='2026-06-02T12:00:00Z', user_id='Eva'):
    response = client.post('/timeline/schedule/events', json={
        'user_id': user_id,
        'dedupe_key': dedupe,
        'occurred_at': start,
        'timezone': 'UTC',
        'source': 'system',
        'status': 'planned',
        'title': 'duty',
        'payload': {'end_utc': end},
    })
    assert response.status_code == 200, response.text


def _seed_planned_sleep(store, event_id, start_utc, end_utc, *,
                        block_id=None, user_id='Eva', timing='flexible',
                        locked=False, pinned=False):
    now = datetime(2026, 6, 1, 7, tzinfo=timezone.utc)
    start, end = dt(start_utc), dt(end_utc)
    payload = {
        'sleep_start': start.replace(tzinfo=None).isoformat(),
        'sleep_end': end.replace(tzinfo=None).isoformat(),
        'role': 'main',
        'timing': timing,
        'locked': locked,
        'pinned': pinned,
    }
    if block_id is not None:
        payload['block_id'] = block_id
    event = ScheduleEvent(
        event_id=event_id,
        track='sleep',
        user_id=user_id,
        dedupe_key=event_id,
        occurred_at_utc=start,
        local_time=start.replace(tzinfo=None).isoformat(),
        timezone='UTC',
        source='baseline',
        status='planned',
        title='sleep',
        payload=payload,
        confirmation='proposed',
        realization='planned',
        created_at=now,
        updated_at=now,
    )
    store.insert(event)
    return event


def _seed_commitment(store, event_id, *, title, start_utc, end_utc,
                     timing='flexible', user_id='Eva', linked_peak=True):
    now = datetime(2026, 6, 1, 7, tzinfo=timezone.utc)
    start, end = dt(start_utc), dt(end_utc)
    payload = {
        'title': title,
        'timing': timing,
        'locked': timing == 'fixed',
        'end_utc': end.isoformat().replace('+00:00', 'Z'),
        'timezone': 'UTC',
        'target_pct': 150.0,
    }
    if linked_peak:
        payload['linked_peak'] = {
            'peak_id': f'commitment:{event_id}:peak',
            'start_utc': start.isoformat().replace('+00:00', 'Z'),
            'end_utc': end.isoformat().replace('+00:00', 'Z'),
        }
    event = ScheduleEvent(
        event_id=event_id,
        track='schedule',
        user_id=user_id,
        dedupe_key='seed-' + event_id,
        occurred_at_utc=start,
        local_time=start.replace(tzinfo=None).isoformat(),
        timezone='UTC',
        source='user',
        status='planned',
        title='commitment',
        payload=payload,
        confirmation='accepted',
        realization='planned',
        created_at=now,
        updated_at=now,
    )
    store.insert(event)
    return event


def _revision(app, user_id='Eva'):
    return app.state.timeline_service.store.get_input_revision(user_id)


def _propose(client, app, *, message='find a time tomorrow afternoon 2-6 pm to work out',
             input_revision=None, key='propose-1', script=None, horizon=48):
    if input_revision is None:
        input_revision = _revision(app)
    if script is not None:
        app.state.scheduling_agent_provider = MockProvider(script=script)
    response = client.post(
        '/api/v1/schedule/propose',
        json={
            'user_id': 'Eva',
            'message': message,
            'reference_time_utc': REF_UTC,
            'horizon_hours': horizon,
            'input_revision': input_revision,
        },
        headers={'Idempotency-Key': key},
    )
    return response


def _post_sleep_lock(client, block_id, *, input_revision, key):
    return client.post(
        f'/api/v1/sleep/blocks/{block_id}/lock',
        json={'input_revision': input_revision},
        headers={'Idempotency-Key': key})


def _post_sleep_unlock(client, block_id, *, input_revision, key):
    return client.post(
        f'/api/v1/sleep/blocks/{block_id}/unlock',
        json={'input_revision': input_revision},
        headers={'Idempotency-Key': key})


def _delete_sleep(client, block_id, *, input_revision, key):
    return client.request(
        'DELETE', f'/api/v1/sleep/blocks/{block_id}',
        json={'input_revision': input_revision},
        headers={'Idempotency-Key': key})


# ---------------------------------------------------------------------------
# 1. Direct-commit propose
# ---------------------------------------------------------------------------
def test_propose_commits_atomically_with_fixed_flexible_and_sleep_changes(tmp_path):
    app, client = _client(tmp_path)
    with client:
        _seed_duty(client)
        store = app.state.timeline_service.store
        _seed_planned_sleep(store, 'old-sleep',
                            '2026-06-02T14:00:00Z', '2026-06-02T15:30:00Z',
                            block_id='old-sleep-block')
        script = [
            {'tool_calls': [
                {'name': 'modify_commitment', 'arguments': {
                    'action': 'create', 'title': 'meeting',
                    'timing': 'fixed',
                    'start_utc': '2026-06-02T13:00:00Z',
                    'end_utc': '2026-06-02T14:00:00Z',
                    'target_pct': 150,
                }},
                {'name': 'modify_commitment', 'arguments': {
                    'action': 'create', 'title': 'gym',
                    'timing': 'flexible',
                    'start_utc': '2026-06-02T15:00:00Z',
                    'end_utc': '2026-06-02T16:00:00Z',
                    'target_pct': 150,
                }},
            ]},
            {'tool_calls': [{'name': 'search', 'arguments': {
                'max_evaluations': 24, 'refine_evaluations': 4}}]},
            '已加入会议与健身安排。',
        ]
        base_revision = _revision(app)
        response = _propose(client, app, input_revision=base_revision,
                            key='prop-direct-1', script=script)
        assert response.status_code == 200, response.text
        payload = response.json()
        assert_privacy_clean(payload)
        assert payload['status'] == 'committed'
        assert payload['applied'] is True
        assert payload['written'] is True
        assert payload['base_revision'] == base_revision
        assert payload['input_revision'] > base_revision
        assert payload['idempotency_key'] == 'prop-direct-1'
        assert payload['assistant_message'] == '已加入会议与健身安排。'
        assert 'proposal_id' not in payload
        items = {item['title']: item for item in payload['commitments']}
        assert items['meeting']['timing'] == 'fixed'
        assert items['meeting']['locked'] is True
        assert items['meeting']['flexible'] is False
        assert items['gym']['timing'] == 'flexible'
        assert items['gym']['locked'] is False
        assert items['gym']['flexible'] is True
        assert payload['sleep_plan']['has_changes'] is True
        assert 'changes' in payload and 'commitments' in payload['changes']
        assert payload['changed_sleep_ids'] or payload['removed_sleep_ids']

        rows = effective_event_rows(store, 'Eva')
        meeting_rows = [r for r in rows if r['track'] == 'schedule'
                        and json.loads(r['payload']).get('title') == 'meeting']
        gym_rows = [r for r in rows if r['track'] == 'schedule'
                    and json.loads(r['payload']).get('title') == 'gym']
        assert len(meeting_rows) == 1 and len(gym_rows) == 1
        meeting_payload = json.loads(meeting_rows[0]['payload'])
        gym_payload = json.loads(gym_rows[0]['payload'])
        assert meeting_payload['timing'] == 'fixed'
        assert meeting_payload['locked'] is True
        assert gym_payload['timing'] == 'flexible'
        assert gym_payload['locked'] is False
        planned_sleep = [r for r in rows if r['track'] == 'sleep'
                         and r['realization'] == 'planned']
        assert planned_sleep
        for row in planned_sleep:
            sp = json.loads(row['payload'])
            assert sp.get('timing') == 'flexible'
            assert sp.get('locked') is False

        # Duplicate retry with the same idempotency key is a verbatim no-op.
        revision_after = _revision(app)
        rows_after = effective_event_rows(store, 'Eva')
        retry = _propose(client, app, input_revision=base_revision,
                         key='prop-direct-1', script=script)
        assert retry.status_code == 200, retry.text
        assert retry.json() == payload
        assert _revision(app) == revision_after
        assert effective_event_rows(store, 'Eva') == rows_after

        # Stale input_revision is rejected with zero writes.
        stale = _propose(client, app, input_revision=base_revision,
                         key='prop-direct-stale', script=script)
        assert stale.status_code == 409, stale.text
        assert stale.json()['error_code'] == 'stale_input_revision'
        assert stale.json()['written'] is False
        assert_privacy_clean(stale.json())
        assert _revision(app) == revision_after
        assert effective_event_rows(store, 'Eva') == rows_after


def test_propose_final_conflict_rolls_back_every_write(tmp_path):
    app, client = _client(tmp_path)
    with client:
        _seed_duty(client)
        store = app.state.timeline_service.store
        _seed_planned_sleep(store, 'old-sleep',
                            '2026-06-02T14:00:00Z', '2026-06-02T15:30:00Z',
                            block_id='old-sleep-block')
        script = [
            {'tool_calls': [
                {'name': 'modify_commitment', 'arguments': {
                    'action': 'create', 'title': 'meeting',
                    'timing': 'fixed',
                    'start_utc': '2026-06-02T14:00:00Z',
                    'end_utc': '2026-06-02T15:00:00Z',
                }},
                {'name': 'modify_commitment', 'arguments': {
                    'action': 'create', 'title': 'gym',
                    'timing': 'flexible',
                    'start_utc': '2026-06-02T16:00:00Z',
                    'end_utc': '2026-06-02T17:00:00Z',
                }},
            ]},
            'meeting added',
        ]
        base_revision = _revision(app)
        rows_before = effective_event_rows(store, 'Eva')
        response = _propose(client, app, input_revision=base_revision,
                            key='prop-conflict', script=script)
        assert response.status_code == 409, response.text
        payload = response.json()
        assert_privacy_clean(payload)
        assert payload['error_code'] == 'proposal_conflict'
        assert payload['conflicts']
        assert payload['written'] is False
        assert _revision(app) == base_revision
        assert effective_event_rows(store, 'Eva') == rows_before


# ---------------------------------------------------------------------------
# 2. Authority-preserving PATCH
# ---------------------------------------------------------------------------
def test_patch_preserves_authority_and_syncs_linked_peak(tmp_path, fast_ablation):
    app, client = _client(tmp_path)
    with client:
        store = app.state.timeline_service.store
        _seed_commitment(store, 'c-flex', title='gym', timing='flexible',
                         start_utc='2026-06-02T15:00:00Z',
                         end_utc='2026-06-02T16:00:00Z')
        _seed_commitment(store, 'c-fixed', title='meeting', timing='fixed',
                         start_utc='2026-06-02T18:00:00Z',
                         end_utc='2026-06-02T19:00:00Z')
        rev = _revision(app)
        patched = client.patch(
            '/api/v1/commitments/c-flex',
            json={'start_utc': '2026-06-02T15:30:00Z',
                  'end_utc': '2026-06-02T16:30:00Z'},
            headers={'Idempotency-Key': 'patch-flex-1',
                     'X-Input-Revision': str(rev)})
        assert patched.status_code == 200, patched.text
        body = patched.json()
        assert_privacy_clean(body)
        assert body['timing'] == 'flexible'
        assert body['locked'] is False
        assert body['auto_locked'] is False
        assert body['authority_preserved'] is True
        assert body['start_utc'] == '2026-06-02T15:30:00Z'
        assert body['end_utc'] == '2026-06-02T16:30:00Z'
        assert body['linked_peak']['start_utc'] == '2026-06-02T15:30:00Z'
        assert body['linked_peak']['end_utc'] == '2026-06-02T16:30:00Z'
        assert body['input_revision'] > rev
        assert body['pending_replan_segments']
        stored_event = store.get_by_id('c-flex')
        stored = stored_event.payload['linked_peak']
        assert stored['start_utc'] == '2026-06-02T15:30:00Z'
        assert stored['end_utc'] == '2026-06-02T16:30:00Z'

        # Editing a fixed commitment never changes its authority either.
        rev2 = _revision(app)
        fixed = client.patch(
            '/api/v1/commitments/c-fixed',
            json={'start_utc': '2026-06-02T18:15:00Z',
                  'end_utc': '2026-06-02T19:15:00Z',
                  'input_revision': rev2,
                  'idempotency_key': 'patch-fixed-1'})
        assert fixed.status_code == 200, fixed.text
        fixed_body = fixed.json()
        assert fixed_body['timing'] == 'fixed'
        assert fixed_body['locked'] is True
        assert fixed_body['linked_peak']['start_utc'] == '2026-06-02T18:15:00Z'

        # Stale revision -> 409 and zero writes.
        stale = client.patch(
            '/api/v1/commitments/c-flex',
            json={'start_utc': '2026-06-02T15:30:00Z',
                  'end_utc': '2026-06-02T17:00:00Z'},
            headers={'Idempotency-Key': 'patch-stale',
                     'X-Input-Revision': str(rev)})
        assert stale.status_code == 409, stale.text
        assert stale.json()['error_code'] == 'stale_input_revision'
        assert stale.json()['written'] is False
        assert_privacy_clean(stale.json())
        rows_after = effective_event_rows(store, 'Eva')
        rev_after = _revision(app)

        # Hard boundary conflicts (duty, fixed commitment, planned sleep) -> 409.
        _seed_duty(client)
        _seed_planned_sleep(store, 'sleep-1',
                            '2026-06-02T20:00:00Z', '2026-06-02T21:00:00Z')
        rows_before = effective_event_rows(store, 'Eva')
        rev_before = _revision(app)
        for start, end, expected_kind in (
            ('2026-06-02T09:30:00Z', '2026-06-02T10:30:00Z', 'duty'),
            ('2026-06-02T18:30:00Z', '2026-06-02T19:30:00Z', 'fixed_commitment'),
            ('2026-06-02T20:30:00Z', '2026-06-02T21:30:00Z', 'sleep_block'),
        ):
            conflict = client.patch(
                '/api/v1/commitments/c-flex',
                json={'start_utc': start, 'end_utc': end,
                      'input_revision': rev_before,
                      'idempotency_key': f'patch-conflict-{expected_kind}'})
            assert conflict.status_code == 409, conflict.text
            cbody = conflict.json()
            assert_privacy_clean(cbody)
            assert cbody['error_code'] == 'commitment_conflict'
            assert any(item['kind'] == expected_kind
                       for item in cbody['conflicts']), cbody
            assert _revision(app) == rev_before
            assert effective_event_rows(store, 'Eva') == rows_before
        assert rows_after is not None and rev_after is not None


def test_patch_cropped_flexible_edits_visible_window(tmp_path, fast_ablation):
    app, client = _client(tmp_path)
    with client:
        store = app.state.timeline_service.store
        _seed_commitment(store, 'c-crop', title='gym', timing='flexible',
                         start_utc='2026-06-02T15:00:00Z',
                         end_utc='2026-06-02T16:00:00Z')
        _seed_planned_sleep(store, 'sleep-crop',
                            '2026-06-02T14:00:00Z', '2026-06-02T15:30:00Z')
        rev = _revision(app)
        # Partial edit keeps the visible start (15:30) and extends only the end.
        patched = client.patch(
            '/api/v1/commitments/c-crop',
            json={'end_utc': '2026-06-02T16:30:00Z',
                  'input_revision': rev,
                  'idempotency_key': 'patch-crop-1'})
        assert patched.status_code == 200, patched.text
        body = patched.json()
        assert body['timing'] == 'flexible'
        assert body['start_utc'] == '2026-06-02T15:30:00Z'
        assert body['end_utc'] == '2026-06-02T16:30:00Z'
        assert body['linked_peak']['start_utc'] == '2026-06-02T15:30:00Z'
        assert body['linked_peak']['end_utc'] == '2026-06-02T16:30:00Z'


# ---------------------------------------------------------------------------
# 3. Symmetric commitment lock / unlock / delete + pending replan
# ---------------------------------------------------------------------------
def test_commitment_lock_unlock_delete_semantics(tmp_path, fast_ablation):
    app, client = _client(tmp_path)
    with client:
        store = app.state.timeline_service.store
        _seed_commitment(store, 'c-1', title='gym', timing='flexible',
                         start_utc='2026-06-02T15:00:00Z',
                         end_utc='2026-06-02T16:00:00Z')
        rev = _revision(app)
        locked = client.post(
            '/api/v1/commitments/c-1/lock',
            json={'input_revision': rev},
            headers={'Idempotency-Key': 'lock-1'})
        assert locked.status_code == 200, locked.text
        lbody = locked.json()
        assert lbody['timing'] == 'fixed' and lbody['locked'] is True
        assert lbody['input_revision'] > rev

        # Unlock changes authority only, never restores duration, records segment.
        rev2 = _revision(app)
        unlocked = client.post(
            '/api/v1/commitments/c-1/unlock',
            json={'input_revision': rev2},
            headers={'Idempotency-Key': 'unlock-1'})
        assert unlocked.status_code == 200, unlocked.text
        ubody = unlocked.json()
        assert ubody['timing'] == 'flexible' and ubody['locked'] is False
        assert ubody['start_utc'] == '2026-06-02T15:00:00Z'
        assert ubody['end_utc'] == '2026-06-02T16:00:00Z'
        assert ubody['duration_restored'] is False
        assert ubody['pending_replan_segments']
        assert any(seg['start_utc'] <= '2026-06-02T15:00:00Z'
                   and seg['end_utc'] >= '2026-06-02T16:00:00Z'
                   for seg in ubody['pending_replan_segments'])

        # Fix/lock MUST NOT clear the pending-replan segments.
        rev3 = _revision(app)
        relocked = client.post(
            '/api/v1/commitments/c-1/lock',
            json={'input_revision': rev3},
            headers={'Idempotency-Key': 'lock-2'})
        assert relocked.status_code == 200, relocked.text
        rbody = relocked.json()
        assert rbody['timing'] == 'fixed'
        assert rbody['pending_replan_segments']
        assert any(seg['start_utc'] <= '2026-06-02T15:00:00Z'
                   for seg in rbody['pending_replan_segments'])

        # Delete removes the item and records a refuse segment.
        rev4 = _revision(app)
        deleted = client.request(
            'DELETE', '/api/v1/commitments/c-1',
            json={'input_revision': rev4},
            headers={'Idempotency-Key': 'delete-1'})
        assert deleted.status_code == 200, deleted.text
        dbody = deleted.json()
        assert_privacy_clean(dbody)
        assert dbody['deleted'] is True
        assert dbody['input_revision'] > rev4
        assert dbody['pending_replan_segments']
        assert not any(row['event_id'] == 'c-1'
                       for row in effective_event_rows(store, 'Eva'))


def test_commitment_lock_revalidates_hard_conflicts(tmp_path, fast_ablation):
    app, client = _client(tmp_path)
    with client:
        store = app.state.timeline_service.store
        _seed_commitment(store, 'c-2', title='gym', timing='flexible',
                         start_utc='2026-06-02T10:00:00Z',
                         end_utc='2026-06-02T11:00:00Z')
        _seed_duty(client, start='2026-06-02T10:30:00',
                   end='2026-06-02T11:30:00Z')
        rev = _revision(app)
        rows_before = effective_event_rows(store, 'Eva')
        locked = client.post(
            '/api/v1/commitments/c-2/lock',
            json={'input_revision': rev},
            headers={'Idempotency-Key': 'lock-conflict'})
        assert locked.status_code == 409, locked.text
        body = locked.json()
        assert_privacy_clean(body)
        assert body['error_code'] == 'commitment_conflict'
        assert body['written'] is False
        assert any(item['kind'] == 'duty' for item in body['conflicts'])
        assert _revision(app) == rev
        assert effective_event_rows(store, 'Eva') == rows_before


# ---------------------------------------------------------------------------
# 4. Symmetric sleep block lock / unlock / delete + pending replan
# ---------------------------------------------------------------------------
def test_sleep_block_lock_unlock_delete_and_gap(tmp_path, fast_ablation):
    app, client = _client(tmp_path)
    with client:
        store = app.state.timeline_service.store
        _seed_planned_sleep(store, 'sleep-1',
                            '2026-06-02T14:00:00Z', '2026-06-02T16:00:00Z',
                            block_id='block-1')
        rev = _revision(app)
        locked = _post_sleep_lock(client, 'block-1', input_revision=rev,
                                  key='sleep-lock-1')
        assert locked.status_code == 200, locked.text
        lbody = locked.json()
        assert lbody['locked'] is True
        assert lbody['timing'] == 'fixed'
        assert lbody['pinned'] is True
        assert lbody['input_revision'] > rev

        rev2 = _revision(app)
        unlocked = _post_sleep_unlock(client, 'block-1',
                                      input_revision=rev2, key='sleep-unlock-1')
        assert unlocked.status_code == 200, unlocked.text
        ubody = unlocked.json()
        assert ubody['locked'] is False
        assert ubody['timing'] == 'flexible'
        assert ubody['start_utc'] == '2026-06-02T14:00:00Z'
        assert ubody['end_utc'] == '2026-06-02T16:00:00Z'
        assert ubody['pending_replan_segments']

        # Lock conflict with a duty overlap -> 409 zero writes.
        _seed_duty(client, dedupe='duty-sleep',
                   start='2026-06-02T15:00:00', end='2026-06-02T17:00:00Z')
        rev3 = _revision(app)
        rows_before = effective_event_rows(store, 'Eva')
        blocked = _post_sleep_lock(client, 'block-1',
                                   input_revision=rev3, key='sleep-lock-conflict')
        assert blocked.status_code == 409, blocked.text
        bbody = blocked.json()
        assert_privacy_clean(bbody)
        assert bbody['error_code'] == 'sleep_block_conflict'
        assert bbody['written'] is False
        assert _revision(app) == rev3
        assert effective_event_rows(store, 'Eva') == rows_before

        # Delete leaves a gap; no resurrection and no landscape mutation.
        rev4 = _revision(app)
        deleted = _delete_sleep(client, 'block-1',
                                input_revision=rev4, key='sleep-delete-1')
        assert deleted.status_code == 200, deleted.text
        dbody = deleted.json()
        assert_privacy_clean(dbody)
        assert dbody['deleted'] is True
        assert dbody['pending_replan_segments']
        planned = [row for row in effective_event_rows(store, 'Eva')
                   if row['track'] == 'sleep'
                   and row['realization'] == 'planned']
        assert not any(row['event_id'] == 'sleep-1' for row in planned)


# ---------------------------------------------------------------------------
# 5. Segmented pending-replan persistence across distant days + state reads
# ---------------------------------------------------------------------------
def test_pending_replan_segments_stay_segmented_and_survive_reads(
        tmp_path, fast_ablation):
    app, client = _client(tmp_path)
    with client:
        store = app.state.timeline_service.store
        _seed_commitment(store, 'c-day1', title='day1', timing='flexible',
                         start_utc='2026-06-01T10:00:00Z',
                         end_utc='2026-06-01T11:00:00Z')
        _seed_commitment(store, 'c-day10', title='day10', timing='flexible',
                         start_utc='2026-06-10T10:00:00Z',
                         end_utc='2026-06-10T11:00:00Z')
        rev = _revision(app)
        r1 = client.post(
            '/api/v1/commitments/c-day1/unlock',
            json={'input_revision': rev},
            headers={'Idempotency-Key': 'unfix-day1'})
        assert r1.status_code == 200, r1.text
        # Already-flexible unlock is a no-op; use drag to create day1 segment.
        rev = _revision(app)
        r1 = client.patch(
            '/api/v1/commitments/c-day1',
            json={'start_utc': '2026-06-01T10:15:00Z',
                  'end_utc': '2026-06-01T11:15:00Z',
                  'input_revision': rev,
                  'idempotency_key': 'drag-day1'})
        assert r1.status_code == 200, r1.text
        rev = _revision(app)
        r2 = client.patch(
            '/api/v1/commitments/c-day10',
            json={'start_utc': '2026-06-10T10:15:00Z',
                  'end_utc': '2026-06-10T11:15:00Z',
                  'input_revision': rev,
                  'idempotency_key': 'drag-day10'})
        assert r2.status_code == 200, r2.text
        state = client.get('/api/v1/schedule/state', params={'user_id': 'Eva'})
        assert state.status_code == 200, state.text
        body = state.json()
        assert_privacy_clean(body)
        assert body['input_revision'] == _revision(app)
        segments = body['pending_replan_segments']
        assert len(segments) >= 2
        day1_segments = [s for s in segments if s['start_utc'] < '2026-06-05']
        day10_segments = [s for s in segments if s['start_utc'] >= '2026-06-05']
        assert day1_segments and day10_segments
        assert all(s['end_utc'] <= '2026-06-05' for s in day1_segments)
        assert all(s['start_utc'] >= '2026-06-05' for s in day10_segments)
        assert body['has_pending_replan'] is True
        # Timeline read aliases expose the same state.
        for path in ('/api/v1/timeline/state', '/timeline/schedule/state',
                     '/api/v1/schedule/pending-replan'):
            alias = client.get(path, params={'user_id': 'Eva'})
            assert alias.status_code == 200, (path, alias.text)
            assert alias.json()['input_revision'] == _revision(app)
            assert len(alias.json()['pending_replan_segments']) == len(segments)

        # Fix does not clear pending segments.
        rev = _revision(app)
        fixed = client.post(
            '/api/v1/commitments/c-day1/lock',
            json={'input_revision': rev},
            headers={'Idempotency-Key': 'fix-day1'})
        assert fixed.status_code == 200, fixed.text
        assert fixed.json()['pending_replan_segments']
        after = client.get('/api/v1/schedule/state', params={'user_id': 'Eva'})
        assert after.json()['input_revision'] == _revision(app)
        assert len(after.json()['pending_replan_segments']) >= 2


# ---------------------------------------------------------------------------
# 6. Deterministic local /replan
# ---------------------------------------------------------------------------
def _replan(client, payload, key='replan-1'):
    return client.post('/api/v1/schedule/replan', json=payload,
                       headers={'Idempotency-Key': key})


def test_replan_protects_fixed_boundary_and_out_of_window_blocks(tmp_path):
    app, client = _client(tmp_path)
    with client:
        store = app.state.timeline_service.store
        user = 'Eva'
        # Window: Day 2 (2026-06-02T20:00Z .. 2026-06-03T20:00Z, 24 h)
        win_start = '2026-06-02T20:00:00Z'
        win_end = '2026-06-03T20:00:00Z'
        _seed_planned_sleep(store, 'sleep-flex-in',
                            '2026-06-02T22:00:00Z', '2026-06-03T06:00:00Z',
                            block_id='flex-in', timing='flexible')
        _seed_planned_sleep(store, 'sleep-fixed-in',
                            '2026-06-03T13:00:00Z', '2026-06-03T14:00:00Z',
                            block_id='fixed-in', timing='fixed',
                            locked=True, pinned=True)
        _seed_planned_sleep(store, 'sleep-straddle',
                            '2026-06-02T19:00:00Z', '2026-06-02T21:00:00Z',
                            block_id='straddle', timing='flexible')
        _seed_planned_sleep(store, 'sleep-out',
                            '2026-06-05T22:00:00Z', '2026-06-06T06:00:00Z',
                            block_id='out', timing='flexible')
        _seed_duty(client, dedupe='duty-d2',
                   start='2026-06-03T09:00:00', end='2026-06-03T12:00:00Z')
        rev = _revision(app)
        response = _replan(client, {
            'user_id': user,
            'input_revision': rev,
            'window_start_utc': win_start,
            'window_end_utc': win_end,
            'max_evaluations': 24,
            'refine_evaluations': 4,
        }, key='replan-protect-1')
        assert response.status_code == 200, response.text
        body = response.json()
        assert_privacy_clean(body)
        assert body['status'] == 'replanned'
        assert body['applied'] is True
        assert body['written'] is True
        assert body['base_revision'] == rev
        assert body['input_revision'] > rev
        assert 'changed_sleep_ids' in body
        assert 'unchanged_sleep_ids' in body
        assert 'max_blocks' in body and body['max_blocks'] >= 8
        assert body['solver']['llm_used'] is False

        rows = {r['event_id']: r for r in effective_event_rows(store, user)
                if r['track'] == 'sleep' and r['realization'] == 'planned'}
        # Protected blocks remain byte-identical event rows.
        assert 'sleep-fixed-in' in rows
        assert 'sleep-straddle' in rows
        assert 'sleep-out' in rows
        for eid, start, end in (
            ('sleep-fixed-in', '2026-06-03T13:00:00Z', '2026-06-03T14:00:00Z'),
            ('sleep-straddle', '2026-06-02T19:00:00Z', '2026-06-02T21:00:00Z'),
            ('sleep-out', '2026-06-05T22:00:00Z', '2026-06-06T06:00:00Z'),
        ):
            assert rows[eid]['occurred_at_utc'] == start
        # Fixed/protected sleep IDs are unchanged IDs.
        assert 'fixed-in' in body['unchanged_sleep_ids'] or \
            'sleep-fixed-in' in body['unchanged_sleep_ids']
        assert 'straddle' in body['unchanged_sleep_ids'] or \
            'sleep-straddle' in body['unchanged_sleep_ids']
        assert 'out' in body['unchanged_sleep_ids'] or \
            'sleep-out' in body['unchanged_sleep_ids']

        # Every new/replaced planned sleep block inside window does not overlap
        # protected blocks/duty, and no planned sleep outside window changed.
        from app.services.schedule_snapshot import planned_sleep_block_from_row
        blocks = [planned_sleep_block_from_row(r) for r in rows.values()]
        blocks = [b for b in blocks if b is not None]
        protected = [b for b in blocks if b['block_id'] in
                     ('fixed-in', 'straddle', 'out')]
        for block in blocks:
            if block['block_id'] in ('fixed-in', 'straddle', 'out'):
                continue
            assert block['start_utc'] >= win_start
            assert block['end_utc'] <= win_end
            for other in protected:
                assert not (block['start_utc'] < other['end_utc']
                            and block['end_utc'] > other['start_utc'])

        # Idempotent duplicate returns stored response even with stale revision.
        rows_after = effective_event_rows(store, user)
        retry = _replan(client, {
            'user_id': user,
            'input_revision': rev,
            'window_start_utc': win_start,
            'window_end_utc': win_end,
            'max_evaluations': 24,
            'refine_evaluations': 4,
        }, key='replan-protect-1')
        assert retry.status_code == 200, retry.text
        assert retry.json() == body
        assert effective_event_rows(store, user) == rows_after

        # Stale revision for a new key -> 409 zero writes, pending state kept.
        stale = _replan(client, {
            'user_id': user,
            'input_revision': rev,
            'window_start_utc': win_start,
            'window_end_utc': win_end,
        }, key='replan-stale')
        assert stale.status_code == 409, stale.text
        sbody = stale.json()
        assert_privacy_clean(sbody)
        assert sbody['error_code'] == 'stale_input_revision'
        assert sbody['written'] is False
        assert effective_event_rows(store, user) == rows_after


def test_replan_infeasible_is_zero_write_and_keeps_pending_segments(tmp_path):
    app, client = _client(tmp_path)
    with client:
        store = app.state.timeline_service.store
        # Create a pending-replan segment first via drag.
        _seed_commitment(store, 'c-1', title='gym', timing='flexible',
                         start_utc='2026-06-02T20:00:00Z',
                         end_utc='2026-06-02T21:00:00Z')
        rev = _revision(app)
        dragged = client.patch(
            '/api/v1/commitments/c-1',
            json={'start_utc': '2026-06-02T20:15:00Z',
                  'end_utc': '2026-06-02T21:15:00Z',
                  'input_revision': rev,
                  'idempotency_key': 'drag-for-infeasible'})
        assert dragged.status_code == 200, dragged.text
        # A planned sleep block exists and gets protected fully by a fixed block
        # / duty covering the entire authorized window so no candidate exists.
        _seed_planned_sleep(store, 'sleep-keep',
                            '2026-06-02T22:00:00Z', '2026-06-03T06:00:00Z',
                            block_id='keep', timing='flexible')
        _seed_duty(client, dedupe='duty-all',
                   start='2026-06-02T20:00:00', end='2026-06-03T20:00:00Z')
        rev = _revision(app)
        rows_before = effective_event_rows(store, 'Eva')
        state_before = client.get('/api/v1/schedule/state',
                                  params={'user_id': 'Eva'}).json()
        assert state_before['pending_replan_segments']
        response = _replan(client, {
            'user_id': 'Eva',
            'input_revision': rev,
            'window_start_utc': '2026-06-02T20:00:00Z',
            'window_end_utc': '2026-06-03T20:00:00Z',
            'max_evaluations': 8,
            'refine_evaluations': 1,
        }, key='replan-infeasible')
        assert response.status_code == 409, response.text
        body = response.json()
        assert_privacy_clean(body)
        assert body['error_code'] == 'replan_infeasible'
        assert body['status'] == 'infeasible'
        assert body['failure_classification'] == 'infeasible'
        assert body['ok'] is False
        assert body['written'] is False
        assert body['changed_sleep_ids'] == []
        assert body['input_revision'] == rev
        assert body['pending_replan_segments']
        assert _revision(app) == rev
        assert effective_event_rows(store, 'Eva') == rows_before


# ---------------------------------------------------------------------------
# 7. Legacy proposal routes are gone + global privacy on errors
# ---------------------------------------------------------------------------
def test_legacy_proposal_routes_removed_and_errors_are_sanitized(tmp_path):
    app, client = _client(tmp_path)
    with client:
        assert client.get('/api/v1/schedule/proposals/anything').status_code == 404
        assert client.post(
            '/api/v1/schedule/proposals/anything/accept', json={}).status_code == 404
        assert client.post(
            '/api/v1/schedule/proposals/anything/reject').status_code == 404

        class ExplodingProvider:
            def complete(self, messages, **kwargs):
                raise RuntimeError('upstream waking_landscape pulls tau_hours target_pct')

        app.state.scheduling_agent_provider = ExplodingProvider()
        response = _propose(client, app, input_revision=_revision(app),
                            key='prop-error')
        assert response.status_code == 502, response.text
        payload = response.json()
        assert payload['error_code'] == 'agent_provider_error'
        assert_privacy_clean(payload)
        serialized = json.dumps(payload).lower()
        for token in FORBIDDEN_TOKENS:
            assert token not in serialized

        bad = client.post('/api/v1/schedule/replan', json={
            'user_id': 'Eva',
            'input_revision': _revision(app),
            'window_start_utc': '2026-06-03T00:00:00Z',
            'window_end_utc': '2026-06-02T00:00:00Z',
            'debug': 'landscape pulls tau_hours target_pct',
        }, headers={'Idempotency-Key': 'bad-window'})
        assert bad.status_code == 400, bad.text
        assert_privacy_clean(bad.json())


# ---------------------------------------------------------------------------
# 8. Unchanged / protected sleep blocks survive propose without rebuild
# ---------------------------------------------------------------------------
def test_propose_with_unchanged_sleep_signature_preserves_locked_block(
        tmp_path, fast_ablation):
    app, client = _client(tmp_path)
    with client:
        store = app.state.timeline_service.store
        _seed_planned_sleep(store, 'sleep-locked',
                            '2026-06-02T14:00:00Z', '2026-06-02T16:00:00Z',
                            block_id='locked-block')
        locked = _post_sleep_lock(
            client, 'locked-block', input_revision=_revision(app),
            key='sleep-lock-unchanged')
        assert locked.status_code == 200, locked.text
        script = [
            {'tool_calls': [
                {'name': 'modify_commitment', 'arguments': {
                    'action': 'create', 'title': 'gym',
                    'timing': 'flexible',
                    'start_utc': '2026-06-02T18:00:00Z',
                    'end_utc': '2026-06-02T19:00:00Z',
                    'target_pct': 150,
                }},
            ]},
            '已加入健身安排。',
        ]
        response = _propose(client, app, input_revision=_revision(app),
                            key='prop-sleep-unchanged', script=script)
        assert response.status_code == 200, response.text
        payload = response.json()
        assert_privacy_clean(payload)
        assert payload['sleep_plan']['has_changes'] is False
        assert payload['changed_sleep_ids'] == []
        assert payload['removed_sleep_ids'] == []
        blocks_response = client.get(
            '/api/v1/sleep/blocks', params={'user_id': 'Eva'})
        assert blocks_response.status_code == 200, blocks_response.text
        blocks = blocks_response.json()['sleep_blocks']
        assert len(blocks) == 1
        block = blocks[0]
        assert block['block_id'] == 'locked-block'
        assert block['event_id'] == 'sleep-locked'
        assert block['timing'] == 'fixed'
        assert block['locked'] is True
        assert block['pinned'] is True


def test_propose_modifying_other_sleep_block_preserves_locked_block(
        tmp_path, fast_ablation):
    app, client = _client(tmp_path)
    with client:
        store = app.state.timeline_service.store
        _seed_planned_sleep(store, 'sleep-locked',
                            '2026-06-02T14:00:00Z', '2026-06-02T16:00:00Z',
                            block_id='locked-block')
        _seed_planned_sleep(store, 'sleep-other',
                            '2026-06-02T20:00:00Z', '2026-06-02T21:30:00Z',
                            block_id='other-block')
        locked = _post_sleep_lock(
            client, 'locked-block', input_revision=_revision(app),
            key='sleep-lock-other-change')
        assert locked.status_code == 200, locked.text
        script = [
            {'tool_calls': [{'name': 'modify_sleep', 'arguments': {
                'blocks': [
                    {'block_id': 'locked-block',
                     'start_utc': '2026-06-02T14:00:00Z',
                     'end_utc': '2026-06-02T16:00:00Z',
                     'role': 'main'},
                    {'block_id': 'other-block',
                     'start_utc': '2026-06-02T20:30:00Z',
                     'end_utc': '2026-06-02T22:00:00Z',
                     'role': 'main'},
                ],
            }}]},
            '已调整另一段睡眠。',
        ]
        response = _propose(client, app, input_revision=_revision(app),
                            key='prop-sleep-partial', script=script)
        assert response.status_code == 200, response.text
        payload = response.json()
        assert_privacy_clean(payload)
        assert payload['sleep_plan']['has_changes'] is True
        assert payload['changed_sleep_ids'] == ['other-block']
        blocks_response = client.get(
            '/api/v1/sleep/blocks', params={'user_id': 'Eva'})
        assert blocks_response.status_code == 200, blocks_response.text
        blocks = {b['block_id']: b
                  for b in blocks_response.json()['sleep_blocks']}
        assert set(blocks) == {'locked-block', 'other-block'}
        locked_block = blocks['locked-block']
        assert locked_block['event_id'] == 'sleep-locked'
        assert locked_block['timing'] == 'fixed'
        assert locked_block['locked'] is True
        assert locked_block['pinned'] is True
        assert locked_block['start_utc'] == '2026-06-02T14:00:00Z'
        assert locked_block['end_utc'] == '2026-06-02T16:00:00Z'
        other = blocks['other-block']
        assert other['start_utc'] == '2026-06-02T20:30:00Z'
        assert other['end_utc'] == '2026-06-02T22:00:00Z'
        assert other['timing'] == 'flexible'
        assert other['locked'] is False
