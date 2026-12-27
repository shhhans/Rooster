"""M3/#107 tests: 6-tool Scheduling Agent, direct-commit propose, and
authority-preserving edit/lock/unlock/delete APIs through the FastAPI HTTP
seam with an injected deterministic mock provider (zero network, isolated
temp SQLite DB).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json

from fastapi.testclient import TestClient
import pytest

from app.contracts.time import dt
from app.domain.timeline.models import ScheduleEvent
from app.main import create_app
from app.planner.agent import MockProvider, PRODUCTION_SYSTEM_PROMPT, SchedulingAgent
from app.planner.tools import PlannerToolSession
from app.services.schedule_snapshot import effective_event_rows
from tests.helpers.scenario_fixtures import (
    STEADY_DAY,
    load_scenario_fixture,
    planner_view,
)

FORBIDDEN_TOKENS = ('landscape', 'waking_landscape', 'pulls', 'tau_hours')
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


def _seed_duty(client):
    for dedupe_key, start, end in (
        ('duty-1', '2026-06-01T09:00:00', '2026-06-01T12:00:00Z'),
        ('duty-2', '2026-06-02T09:00:00', '2026-06-02T12:00:00Z'),
    ):
        response = client.post('/timeline/schedule/events', json={
            'user_id': 'Eva',
            'dedupe_key': dedupe_key,
            'occurred_at': start,
            'timezone': 'UTC',
            'source': 'system',
            'status': 'planned',
            'title': 'duty',
            'payload': {'end_utc': end},
        })
        assert response.status_code == 200


def _seed_planned_sleep(store, event_id='old-sleep',
                        start_utc='2026-06-02T14:00:00Z',
                        end_utc='2026-06-02T15:30:00Z'):
    now = datetime(2026, 6, 1, 7, tzinfo=timezone.utc)
    start = dt(start_utc)
    end = dt(end_utc)
    event = ScheduleEvent(
        event_id=event_id,
        track='sleep',
        user_id='Eva',
        dedupe_key=event_id,
        occurred_at_utc=start,
        local_time=start.replace(tzinfo=None).isoformat(),
        timezone='UTC',
        source='baseline',
        status='planned',
        title='sleep',
        payload={
            'sleep_start': start.replace(tzinfo=None).isoformat(),
            'sleep_end': end.replace(tzinfo=None).isoformat(),
            'role': 'main',
            'block_id': event_id,
            'timing': 'flexible',
            'locked': False,
        },
        confirmation='proposed',
        realization='planned',
        created_at=now,
        updated_at=now,
    )
    store.insert(event)
    return event


def _propose(client, app, message='find a time tomorrow afternoon 2-6 pm to work out',
             horizon_hours=48, input_revision=None, key='propose-test'):
    if input_revision is None:
        input_revision = app.state.timeline_service.store.get_input_revision('Eva')
    response = client.post(
        '/api/v1/schedule/propose',
        json={
            'user_id': 'Eva',
            'message': message,
            'reference_time_utc': REF_UTC,
            'horizon_hours': horizon_hours,
            'input_revision': input_revision,
        },
        headers={'Idempotency-Key': key},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert_privacy_clean(payload)
    return payload


def _overlaps_atom(a_start, a_end, b_start, b_end):
    return dt(a_start) < dt(b_end) and dt(a_end) > dt(b_start)


# ---------------------------------------------------------------------------
# 1. MVP Gym Loop (#107 direct-commit contract)
# ---------------------------------------------------------------------------
def test_mvp_gym_loop_direct_propose_patch_unlock_and_conflict(tmp_path):
    app, client = _client(tmp_path)
    with client:
        app.state.scheduling_agent_provider = MockProvider()
        _seed_duty(client)
        store = app.state.timeline_service.store
        revision_before = store.get_input_revision('Eva')

        committed = _propose(client, app, input_revision=revision_before,
                             key='gym-turn-1')
        assert committed['status'] == 'committed'
        assert committed['base_revision'] == revision_before
        assert committed['input_revision'] > revision_before
        assert len(committed['commitments']) == 1
        change = committed['commitments'][0]
        assert change['action'] == 'create'
        assert change['title'] == 'gym'
        assert change['timing'] == 'flexible'
        assert change['locked'] is False
        assert change['start_utc'] == '2026-06-02T15:30:00Z'
        assert change['end_utc'] == '2026-06-02T16:00:00Z'
        assert change['requested_start_utc'] == '2026-06-02T15:00:00Z'
        assert change['intrusion_status'] == 'cropped_left'
        sleep_blocks = committed['sleep_plan']['blocks']
        assert any(
            block['start_utc'] == '2026-06-02T14:00:00Z'
            and block['end_utc'] == '2026-06-02T15:30:00Z'
            for block in sleep_blocks)
        assert store.get_input_revision('Eva') > revision_before
        cid = change['id']
        rows = effective_event_rows(store, 'Eva')
        gym_rows = [row for row in rows if row['title'] == 'commitment']
        assert len(gym_rows) == 1
        assert json.loads(gym_rows[0]['payload'])['timing'] == 'flexible'

        # Direct drag/resize preserves authority (no auto-lock) and syncs peak.
        rev = store.get_input_revision('Eva')
        dragged = client.patch(f'/api/v1/commitments/{cid}', json={
            'start_utc': '2026-06-02T15:30:00Z',
            'end_utc': '2026-06-02T16:30:00Z',
            'input_revision': rev,
            'idempotency_key': 'drag-gym-1',
        })
        assert dragged.status_code == 200, dragged.text
        dragged_payload = dragged.json()
        assert_privacy_clean(dragged_payload)
        assert dragged_payload['start_utc'] == '2026-06-02T15:30:00Z'
        assert dragged_payload['end_utc'] == '2026-06-02T16:30:00Z'
        assert dragged_payload['timing'] == 'flexible'
        assert dragged_payload['locked'] is False
        assert dragged_payload['auto_locked'] is False
        assert dragged_payload['linked_peak']['start_utc'] == '2026-06-02T15:30:00Z'
        assert dragged_payload['linked_peak']['end_utc'] == '2026-06-02T16:30:00Z'
        assert store.get_input_revision('Eva') > rev

        # Lock after fixing authority; unlock changes authority only and never
        # restores previously cropped duration.
        rev = store.get_input_revision('Eva')
        relocked = client.post(
            f'/api/v1/commitments/{cid}/lock',
            json={'input_revision': rev, 'idempotency_key': 'lock-gym-1'})
        assert relocked.status_code == 200, relocked.text
        assert relocked.json()['timing'] == 'fixed'
        assert relocked.json()['locked'] is True
        rev = store.get_input_revision('Eva')
        unlocked = client.post(
            f'/api/v1/commitments/{cid}/unlock',
            json={'input_revision': rev, 'idempotency_key': 'unlock-gym-1'})
        assert unlocked.status_code == 200, unlocked.text
        unlocked_payload = unlocked.json()
        assert_privacy_clean(unlocked_payload)
        assert unlocked_payload['start_utc'] == '2026-06-02T15:30:00Z'
        assert unlocked_payload['end_utc'] == '2026-06-02T16:30:00Z'
        assert unlocked_payload['timing'] == 'flexible'
        assert unlocked_payload['locked'] is False
        assert unlocked_payload['duration_restored'] is False

        # Conflicting drop onto sleep returns 409 with zero DB mutation.
        rev_before_conflict = store.get_input_revision('Eva')
        rows_before_conflict = effective_event_rows(store, 'Eva')
        sleep_conflict = client.patch(f'/api/v1/commitments/{cid}', json={
            'start_utc': '2026-06-02T14:30:00Z',
            'end_utc': '2026-06-02T16:00:00Z',
            'input_revision': rev_before_conflict,
            'idempotency_key': 'conflict-sleep-1',
        })
        assert sleep_conflict.status_code == 409, sleep_conflict.text
        sleep_payload = sleep_conflict.json()
        assert_privacy_clean(sleep_payload)
        assert sleep_payload['error_code'] == 'commitment_conflict'
        assert any(item['kind'] == 'sleep_block'
                   for item in sleep_payload['conflicts'])
        assert store.get_input_revision('Eva') == rev_before_conflict
        assert effective_event_rows(store, 'Eva') == rows_before_conflict

        # Conflicting drop onto duty also rejects with zero DB write.
        duty_conflict = client.patch(f'/api/v1/commitments/{cid}', json={
            'start_utc': '2026-06-02T09:30:00Z',
            'end_utc': '2026-06-02T10:30:00Z',
            'input_revision': rev_before_conflict,
            'idempotency_key': 'conflict-duty-1',
        })
        assert duty_conflict.status_code == 409, duty_conflict.text
        duty_payload = duty_conflict.json()
        assert_privacy_clean(duty_payload)
        assert any(item['kind'] == 'duty'
                   for item in duty_payload['conflicts'])
        assert store.get_input_revision('Eva') == rev_before_conflict
        assert effective_event_rows(store, 'Eva') == rows_before_conflict


# ---------------------------------------------------------------------------
# 2. Idempotency, stale revision, repair, privacy
# ---------------------------------------------------------------------------
def test_idempotency_stale_revision_and_legacy_routes_removed(tmp_path):
    app, client = _client(tmp_path)
    with client:
        app.state.scheduling_agent_provider = MockProvider()
        _seed_duty(client)
        store = app.state.timeline_service.store
        baseline_rev = store.get_input_revision('Eva')
        first = _propose(client, app, input_revision=baseline_rev,
                         key='prop-dupe')
        rows_after = effective_event_rows(store, 'Eva')
        rev_after = store.get_input_revision('Eva')
        retry = _propose(client, app, input_revision=baseline_rev,
                         key='prop-dupe')
        assert retry == first
        assert store.get_input_revision('Eva') == rev_after
        assert effective_event_rows(store, 'Eva') == rows_after

        # Stale revision rejected with zero writes.
        stale = client.post('/api/v1/schedule/propose', json={
            'user_id': 'Eva',
            'message': 'tomorrow afternoon gym',
            'reference_time_utc': REF_UTC,
            'horizon_hours': 48,
            'input_revision': baseline_rev,
        }, headers={'Idempotency-Key': 'prop-stale'})
        assert stale.status_code == 409, stale.text
        assert stale.json()['error_code'] == 'stale_input_revision'
        assert stale.json()['written'] is False
        assert_privacy_clean(stale.json())
        assert store.get_input_revision('Eva') == rev_after
        assert effective_event_rows(store, 'Eva') == rows_after

        # Legacy whole-proposal routes are removed.
        assert client.post('/api/v1/schedule/proposals/x/accept',
                           json={}).status_code == 404
        assert client.post('/api/v1/schedule/proposals/x/reject').status_code == 404


def test_fixed_meeting_conflicting_with_old_sleep_is_repaired_and_committed(
        tmp_path):
    app, client = _client(tmp_path)
    with client:
        store = app.state.timeline_service.store
        _seed_planned_sleep(store)
        _seed_duty(client)
        app.state.scheduling_agent_provider = MockProvider(script=[
            {'tool_calls': [{'name': 'modify_commitment', 'arguments': {
                'action': 'create', 'title': 'meeting', 'timing': 'fixed',
                'start_utc': '2026-06-02T14:00:00Z',
                'end_utc': '2026-06-02T15:00:00Z',
                'target_pct': 150,
            }}]},
            {'tool_calls': [{'name': 'search', 'arguments': {
                'max_evaluations': 60, 'refine_evaluations': 8}}]},
            '??????????????',
        ])
        committed = _propose(client, app, message='tomorrow 2-3 pm meeting',
                             key='meeting-repair')
        meeting = committed['commitments'][0]
        assert meeting['action'] == 'create'
        assert meeting['timing'] == 'fixed' and meeting['locked'] is True
        for block in committed['sleep_plan']['blocks']:
            assert not _overlaps_atom(
                block['start_utc'], block['end_utc'],
                '2026-06-02T14:00:00Z', '2026-06-02T15:00:00Z')
        rows = effective_event_rows(store, 'Eva')
        meeting_rows = [row for row in rows if row['title'] == 'commitment']
        assert len(meeting_rows) == 1
        assert json.loads(meeting_rows[0]['payload'])['timing'] == 'fixed'
        planned_sleep = [row for row in rows
                         if row['track'] == 'sleep'
                         and row['realization'] == 'planned']
        assert planned_sleep
        from app.services.schedule_snapshot import planned_sleep_block_from_row
        for row in planned_sleep:
            block = planned_sleep_block_from_row(row)
            assert block is not None
            assert not _overlaps_atom(
                block['start_utc'], block['end_utc'],
                meeting['start_utc'], meeting['end_utc'])


def test_propose_rejects_unrepaired_final_conflict_with_zero_db_writes(
        tmp_path):
    app, client = _client(tmp_path)
    with client:
        store = app.state.timeline_service.store
        _seed_planned_sleep(store)
        _seed_duty(client)
        app.state.scheduling_agent_provider = MockProvider(script=[
            {'tool_calls': [{'name': 'modify_commitment', 'arguments': {
                'action': 'create', 'title': 'meeting', 'timing': 'fixed',
                'start_utc': '2026-06-02T14:00:00Z',
                'end_utc': '2026-06-02T15:00:00Z',
            }}]},
            '??????',
        ])
        rev_before = store.get_input_revision('Eva')
        rows_before = effective_event_rows(store, 'Eva')
        response = client.post('/api/v1/schedule/propose', json={
            'user_id': 'Eva',
            'message': 'tomorrow 2-3 pm meeting',
            'reference_time_utc': REF_UTC,
            'horizon_hours': 48,
            'input_revision': rev_before,
        }, headers={'Idempotency-Key': 'meeting-conflict'})
        assert response.status_code == 409, response.text
        payload = response.json()
        assert_privacy_clean(payload)
        assert payload['error_code'] == 'proposal_conflict'
        assert payload['conflicts']
        assert payload['written'] is False
        assert store.get_input_revision('Eva') == rev_before
        assert effective_event_rows(store, 'Eva') == rows_before


# ---------------------------------------------------------------------------
# 3. Strict landscape privacy across direct-edit/lock responses
# ---------------------------------------------------------------------------
def test_privacy_boundary_on_direct_edit_and_authority_endpoints(tmp_path):
    app, client = _client(tmp_path)
    with client:
        app.state.scheduling_agent_provider = MockProvider()
        _seed_duty(client)
        store = app.state.timeline_service.store
        committed = _propose(client, app, key='privacy-turn')
        cid = committed['commitments'][0]['id']
        for call in (
            lambda rev, key: client.post(
                f'/api/v1/commitments/{cid}/lock',
                json={'input_revision': rev, 'idempotency_key': key}),
            lambda rev, key: client.post(
                f'/api/v1/commitments/{cid}/unlock',
                json={'input_revision': rev, 'idempotency_key': key}),
            lambda rev, key: client.patch(
                f'/api/v1/commitments/{cid}/authority',
                json={'timing': 'fixed', 'input_revision': rev,
                      'idempotency_key': key}),
            lambda rev, key: client.patch(
                f'/api/v1/commitments/{cid}',
                json={'start_utc': '2026-06-02T15:30:00Z',
                      'end_utc': '2026-06-02T16:15:00Z',
                      'input_revision': rev, 'idempotency_key': key}),
            lambda rev, key: client.patch(
                f'/api/v1/commitments/{cid}',
                json={'start_utc': '2026-06-02T14:00:00Z',
                      'end_utc': '2026-06-02T15:45:00Z',
                      'input_revision': rev, 'idempotency_key': key}),
        ):
            rev = store.get_input_revision('Eva')
            response = call(rev, f'privacy-{rev}')
            assert response.status_code in (200, 409), response.text
            assert_privacy_clean(response.json())


def test_provider_error_response_never_leaks_forbidden_privacy_tokens(tmp_path):
    app, client = _client(tmp_path)

    class ExplodingProvider:
        def complete(self, messages, **kwargs):
            raise RuntimeError('upstream waking_landscape pulls tau_hours payload')

    with client:
        app.state.scheduling_agent_provider = ExplodingProvider()
        response = client.post('/api/v1/schedule/propose', json={
            'user_id': 'Eva',
            'message': 'find a time tomorrow afternoon for gym',
            'reference_time_utc': REF_UTC,
            'horizon_hours': 48,
            'input_revision': app.state.timeline_service.store.get_input_revision('Eva'),
        }, headers={'Idempotency-Key': 'explode-1'})
        assert response.status_code == 502, response.text
        payload = response.json()
        assert payload['error_code'] == 'agent_provider_error'
        assert_privacy_clean(payload)
        serialized = json.dumps(payload).lower()
        for token in FORBIDDEN_TOKENS:
            assert token not in serialized, (token, serialized)


# ---------------------------------------------------------------------------
# 4. Agent bounds, production prompt rules, context/memory hooks
# ---------------------------------------------------------------------------
def test_agent_bounded_loop_and_context_memory_hooks():
    loaded = load_scenario_fixture(STEADY_DAY)
    snapshot = planner_view(loaded)
    session = PlannerToolSession(
        snapshot,
        reference_time_utc=snapshot['now_utc'],
        horizon_hours=float(loaded['horizon_hours']),
    )
    captured = []
    assert 'clarification' in PRODUCTION_SYSTEM_PROMPT.lower()
    assert 'modify_commitment' in PRODUCTION_SYSTEM_PROMPT
    assert 'modify_landscape' in PRODUCTION_SYSTEM_PROMPT
    assert 'modify_sleep' in PRODUCTION_SYSTEM_PROMPT
    assert 'search' in PRODUCTION_SYSTEM_PROMPT
    assert 'tau' in PRODUCTION_SYSTEM_PROMPT.lower()

    def handler(messages, tools, index):
        captured.append(list(messages))
        return {'tool_calls': [{'name': 'observe', 'arguments': {}}]}

    provider = MockProvider(handler=handler)
    agent = SchedulingAgent(provider, max_steps=2)
    result = agent.run(
        session,
        'tomorrow afternoon gym',
        context={'source': 'unit-test-context'},
        memory={'note': 'unit-test-memory'},
    )
    assert result.steps == 2
    assert result.stop_reason == 'max_steps'
    assert result.tool_trace and all(t['tool'] == 'observe'
                                     for t in result.tool_trace)
    joined = ' '.join(
        str(message.get('content'))
        for message in captured[0]
        if message.get('role') == 'system')
    assert 'unit-test-context' in joined
    assert 'unit-test-memory' in joined


def _steady_agent_session():
    loaded = load_scenario_fixture(STEADY_DAY)
    snapshot = planner_view(loaded)
    return PlannerToolSession(
        snapshot,
        reference_time_utc=snapshot['now_utc'],
        horizon_hours=float(loaded['horizon_hours']),
    )


def test_production_prompt_states_general_behavioral_rules():
    prompt = PRODUCTION_SYSTEM_PROMPT.lower()
    # Default wall-clock timezone follows Home Port from observe.
    assert 'profile.home_timezone' in prompt
    assert 'home port' in prompt
    assert 'wall-clock' in prompt
    # Pure preferences vs Commitments vs Sleep Draft routing.
    assert 'fake activity' in prompt
    assert 'below 100' in prompt and 'above 100' in prompt
    assert 'never call modify_sleep' in prompt
    # Honest stop on hard-conflict rejection.
    for word in ('duty', 'flight', 'commute', 'fixed'):
        assert word in prompt
    assert 'stop immediately' in prompt
    assert 'fallback' in prompt
    # Linked peak vs independent pull ownership.
    assert 'linked peak' in prompt
    assert 'independent modify_landscape pulls' in prompt
    # Single-search completion discipline.
    assert 'run search once' in prompt
    assert 'unchanged state' in prompt
    assert 'finish immediately' in prompt


def test_agent_reuses_search_on_unchanged_state_and_finishes_cleanly():
    session = _steady_agent_session()
    fast = {'max_evaluations': 6, 'refine_evaluations': 1}
    provider = MockProvider(script=[
        {'tool_calls': [{'name': 'observe', 'arguments': {}}]},
        {'tool_calls': [{'name': 'search', 'arguments': dict(fast)}]},
        {'tool_calls': [{'name': 'search', 'arguments': dict(fast)}]},
        {'tool_calls': [{'name': 'search', 'arguments': {
            'max_evaluations': 700, 'refine_evaluations': 20}}]},
        'This final turn must not be reached.',
    ])
    result = SchedulingAgent(provider, max_steps=6).run(
        session, 'plan my day')
    assert result.stop_reason == 'final'
    assert result.steps == 3
    assert result.content
    assert 'have applied' not in result.content.lower()
    assert 'no schedule changes were applied' in result.content.lower()
    assert 'landscape' not in result.content.lower()
    assert 'target_pct' not in result.content.lower()
    searches = [item['result'] for item in result.tool_results
                if item['tool'] == 'search']
    assert len(searches) == 2
    assert searches[0]['ok'] is True
    assert searches[0].get('main') is not None
    assert searches[1].get('redundant_search') is True
    assert searches[1].get('reused_previous_search') is True
    assert searches[1]['main'] == searches[0]['main']
    assert searches[1].get('evaluations') == searches[0].get('evaluations')


def test_agent_runs_search_again_after_state_changes():
    session = _steady_agent_session()
    fast = {'max_evaluations': 6, 'refine_evaluations': 1}
    provider = MockProvider(script=[
        {'tool_calls': [{'name': 'observe', 'arguments': {}}]},
        {'tool_calls': [{'name': 'search', 'arguments': dict(fast)}]},
        {'tool_calls': [{'name': 'modify_sleep', 'arguments': {
            'blocks': [{
                'start_utc': '2026-06-01T23:00:00Z',
                'end_utc': '2026-06-02T07:00:00Z',
                'role': 'main',
            }],
        }}]},
        {'tool_calls': [{'name': 'search', 'arguments': dict(fast)}]},
        'Updated the sleep draft and refreshed the plan.',
    ])
    result = SchedulingAgent(provider, max_steps=6).run(
        session, 'set my sleep block and plan')
    assert result.stop_reason == 'final'
    assert result.steps == 5
    assert result.content == 'Updated the sleep draft and refreshed the plan.'
    searches = [item['result'] for item in result.tool_results
                if item['tool'] == 'search']
    assert len(searches) == 2
    assert searches[1].get('redundant_search') is not True
    assert searches[1]['ok'] is True
    assert searches[1].get('main') is not None


def test_agent_final_step_after_valid_search_returns_clean_summary():
    session = _steady_agent_session()
    provider = MockProvider(script=[
        {'tool_calls': [{'name': 'search', 'arguments': {
            'max_evaluations': 6, 'refine_evaluations': 1}}]},
    ])
    result = SchedulingAgent(provider, max_steps=1).run(
        session, 'plan my sleep')
    assert result.steps == 1
    assert result.stop_reason == 'final'
    assert result.content
    assert 'landscape' not in result.content.lower()
    assert 'target_pct' not in result.content.lower()
    assert result.tool_trace and result.tool_trace[0]['tool'] == 'search'
    assert result.tool_trace[0]['ok'] is True


def test_agent_redundant_search_after_rejected_conflict_reports_honest_summary():
    session = _steady_agent_session()
    fast = {'max_evaluations': 6, 'refine_evaluations': 1}
    provider = MockProvider(script=[
        {'tool_calls': [{'name': 'search', 'arguments': dict(fast)}]},
        {'tool_calls': [{'name': 'modify_commitment', 'arguments': {
            'action': 'create',
            'title': 'exam',
            'timing': 'fixed',
            'start_utc': '2026-06-01T10:00:00Z',
            'end_utc': '2026-06-01T11:00:00Z',
            'target_pct': 150.0,
        }}]},
        {'tool_calls': [{'name': 'search', 'arguments': dict(fast)}]},
        'This final turn must not be reached.',
    ])
    result = SchedulingAgent(provider, max_steps=6).run(
        session, 'schedule a mandatory exam during duty')
    assert result.steps == 3
    assert result.stop_reason == 'final'
    content = result.content.lower()
    assert 'could not apply' in content
    assert 'conflict' in content
    assert any(word in content
               for word in ('duty', 'flight', 'commute', 'fixed'))
    assert 'nothing was changed' in content
    assert 'have applied' not in content
    assert 'applied the requested' not in content
    rejected = [item['result'] for item in result.tool_results
                if item['tool'] == 'modify_commitment']
    assert len(rejected) == 1
    assert rejected[0]['ok'] is False
    assert rejected[0]['status'] == 'conflict'
    assert rejected[0]['code'] == 'schedule_overlap'
    searches = [item['result'] for item in result.tool_results
                if item['tool'] == 'search']
    assert len(searches) == 2
    assert searches[1].get('redundant_search') is True
    assert session.observe()['schedule']['commitments'] == []


def test_agent_final_step_trailing_failure_is_not_masked_as_final():
    session = _steady_agent_session()
    fast = {'max_evaluations': 6, 'refine_evaluations': 1}
    provider = MockProvider(script=[
        {'tool_calls': [{'name': 'search', 'arguments': dict(fast)}]},
        {'tool_calls': [{'name': 'inspect_landscape', 'arguments': {
            'start_us': -1, 'end_us': 100}}]},
    ])
    result = SchedulingAgent(provider, max_steps=2).run(
        session, 'plan my sleep')
    assert result.steps == 2
    assert result.stop_reason == 'max_steps'
    assert result.content == (
        'The schedule proposal is ready for your review. '
        'No further changes were requested.')
    assert result.tool_trace[-1]['tool'] == 'inspect_landscape'
    assert result.tool_trace[-1]['ok'] is False
