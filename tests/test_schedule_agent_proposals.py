"""M3 tests: 6-tool Scheduling Agent, cross-track proposal lifecycle and
direct-edit/lock APIs through the FastAPI HTTP seam with an injected
deterministic mock provider (zero network, isolated temp SQLite DB).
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
        },
        confirmation='proposed',
        realization='planned',
        created_at=now,
        updated_at=now,
    )
    store.insert(event)
    return event


def _propose(client, message='find a time tomorrow afternoon 2-6 pm to work out',
             horizon_hours=48):
    response = client.post('/api/v1/schedule/propose', json={
        'user_id': 'Eva',
        'message': message,
        'reference_time_utc': REF_UTC,
        'horizon_hours': horizon_hours,
    })
    assert response.status_code == 200, response.text
    payload = response.json()
    assert_privacy_clean(payload)
    return payload


def _overlaps_atom(a_start, a_end, b_start, b_end):
    return dt(a_start) < dt(b_end) and dt(a_end) > dt(b_start)


# ---------------------------------------------------------------------------
# 1. MVP Gym Loop (Acceptance 3)
# ---------------------------------------------------------------------------
def test_mvp_gym_loop_crop_accept_drag_unlock_and_conflict(tmp_path):
    app, client = _client(tmp_path)
    with client:
        app.state.scheduling_agent_provider = MockProvider()
        _seed_duty(client)
        store = app.state.timeline_service.store
        revision_before = store.get_input_revision('Eva')
        row_count_before = len(effective_event_rows(store, 'Eva'))

        proposal = _propose(client)
        assert proposal['status'] == 'pending'
        assert proposal['base_revision'] == revision_before
        assert len(proposal['commitments']) == 1
        change = proposal['commitments'][0]
        assert change['action'] == 'create'
        assert change['title'] == 'gym'
        assert change['timing'] == 'flexible'
        assert change['locked'] is False
        assert change['start_utc'] == '2026-06-02T15:30:00Z'
        assert change['end_utc'] == '2026-06-02T16:00:00Z'
        assert change['requested_start_utc'] == '2026-06-02T15:00:00Z'
        assert change['intrusion_status'] == 'cropped_left'
        sleep_blocks = proposal['sleep_plan']['blocks']
        assert any(
            block['start_utc'] == '2026-06-02T14:00:00Z'
            and block['end_utc'] == '2026-06-02T15:30:00Z'
            for block in sleep_blocks)

        # Zero DB writes before acceptance.
        assert store.get_input_revision('Eva') == revision_before
        assert len(effective_event_rows(store, 'Eva')) == row_count_before
        assert not any(row['title'] == 'commitment'
                       for row in effective_event_rows(store, 'Eva'))

        accepted = client.post(
            f"/api/v1/schedule/proposals/{proposal['proposal_id']}/accept",
            json={})
        assert accepted.status_code == 200, accepted.text
        accepted_payload = accepted.json()
        assert_privacy_clean(accepted_payload)
        assert accepted_payload['status'] == 'accepted'
        assert accepted_payload['lock_flexible_on_accept'] is False
        gym = accepted_payload['commitments'][0]
        assert gym['timing'] == 'flexible' and gym['locked'] is False
        assert gym['start_utc'] == '2026-06-02T15:30:00Z'
        assert gym['end_utc'] == '2026-06-02T16:00:00Z'
        assert store.get_input_revision('Eva') > revision_before
        cid = gym['id']

        # Direct drag/resize succeeds and auto-locks to fixed.
        rev_after_accept = store.get_input_revision('Eva')
        dragged = client.patch(f'/api/v1/commitments/{cid}', json={
            'start_utc': '2026-06-02T15:30:00Z',
            'end_utc': '2026-06-02T16:30:00Z',
        })
        assert dragged.status_code == 200, dragged.text
        dragged_payload = dragged.json()
        assert_privacy_clean(dragged_payload)
        assert dragged_payload['start_utc'] == '2026-06-02T15:30:00Z'
        assert dragged_payload['end_utc'] == '2026-06-02T16:30:00Z'
        assert dragged_payload['timing'] == 'fixed'
        assert dragged_payload['locked'] is True
        assert store.get_input_revision('Eva') > rev_after_accept

        # Subsequent propose/search protects the entire 15:30-16:30 fixed span.
        app.state.scheduling_agent_provider = MockProvider(script=[
            {'tool_calls': [{'name': 'search', 'arguments': {
                'max_evaluations': 40, 'refine_evaluations': 6}}]},
            '已按固定日程重新搜索睡眠计划。',
        ])
        protected = _propose(client, message='recheck my sleep plan')
        for block in protected['sleep_plan']['blocks']:
            assert not _overlaps_atom(
                block['start_utc'], block['end_utc'],
                '2026-06-02T15:30:00Z', '2026-06-02T16:30:00Z')
        rejected = client.post(
            f"/api/v1/schedule/proposals/{protected['proposal_id']}/reject")
        assert rejected.status_code == 200
        assert_privacy_clean(rejected.json())

        # Manual unlock changes authority only and never restores cropped time.
        unlocked = client.post(f'/api/v1/commitments/{cid}/unlock')
        assert unlocked.status_code == 200, unlocked.text
        unlocked_payload = unlocked.json()
        assert_privacy_clean(unlocked_payload)
        assert unlocked_payload['start_utc'] == '2026-06-02T15:30:00Z'
        assert unlocked_payload['end_utc'] == '2026-06-02T16:30:00Z'
        assert unlocked_payload['timing'] == 'flexible'
        assert unlocked_payload['locked'] is False

        # Conflicting drop onto sleep returns 409 with structured details and
        # zero DB mutation.
        rev_before_conflict = store.get_input_revision('Eva')
        rows_before_conflict = effective_event_rows(store, 'Eva')
        sleep_conflict = client.patch(f'/api/v1/commitments/{cid}', json={
            'start_utc': '2026-06-02T14:30:00Z',
            'end_utc': '2026-06-02T16:00:00Z',
        })
        assert sleep_conflict.status_code == 409, sleep_conflict.text
        sleep_payload = sleep_conflict.json()
        assert_privacy_clean(sleep_payload)
        assert sleep_payload['error_code'] == 'commitment_conflict'
        assert sleep_payload['conflicts']
        assert any(item['kind'] == 'sleep_block'
                   for item in sleep_payload['conflicts'])
        assert store.get_input_revision('Eva') == rev_before_conflict
        assert effective_event_rows(store, 'Eva') == rows_before_conflict

        # Conflicting drop onto duty/commute also rejects with zero DB write.
        duty_conflict = client.patch(f'/api/v1/commitments/{cid}', json={
            'start_utc': '2026-06-02T09:30:00Z',
            'end_utc': '2026-06-02T10:30:00Z',
        })
        assert duty_conflict.status_code == 409, duty_conflict.text
        duty_payload = duty_conflict.json()
        assert_privacy_clean(duty_payload)
        assert any(item['kind'] == 'duty'
                   for item in duty_payload['conflicts'])
        assert store.get_input_revision('Eva') == rev_before_conflict
        assert effective_event_rows(store, 'Eva') == rows_before_conflict


# ---------------------------------------------------------------------------
# 2. Accept/Reject, stale revision, lock_flexible_on_accept, repair
# ---------------------------------------------------------------------------
def test_reject_and_stale_revision_leave_database_untouched(tmp_path):
    app, client = _client(tmp_path)
    with client:
        app.state.scheduling_agent_provider = MockProvider()
        _seed_duty(client)
        store = app.state.timeline_service.store
        baseline_rev = store.get_input_revision('Eva')
        baseline_rows = effective_event_rows(store, 'Eva')

        rejected_proposal = _propose(client)
        rejected = client.post(
            f"/api/v1/schedule/proposals/{rejected_proposal['proposal_id']}/reject")
        assert rejected.status_code == 200
        assert rejected.json()['status'] == 'rejected'
        assert rejected.json()['db_modified'] is False
        assert store.get_input_revision('Eva') == baseline_rev
        assert effective_event_rows(store, 'Eva') == baseline_rows
        late_accept = client.post(
            f"/api/v1/schedule/proposals/{rejected_proposal['proposal_id']}/accept",
            json={})
        assert late_accept.status_code == 409

        stale_proposal = _propose(client)
        # Mutate the timeline after staging the proposal.
        assert client.post('/timeline/schedule/events', json={
            'user_id': 'Eva',
            'dedupe_key': 'new-commitment-input',
            'occurred_at': '2026-06-02T18:00:00',
            'timezone': 'UTC',
            'source': 'user',
            'status': 'planned',
            'title': 'duty',
            'payload': {'end_utc': '2026-06-02T19:00:00Z'},
        }).status_code == 200
        mutated_rev = store.get_input_revision('Eva')
        mutated_rows = effective_event_rows(store, 'Eva')
        stale_accept = client.post(
            f"/api/v1/schedule/proposals/{stale_proposal['proposal_id']}/accept",
            json={})
        assert stale_accept.status_code == 409, stale_accept.text
        stale_payload = stale_accept.json()
        assert_privacy_clean(stale_payload)
        assert stale_payload['error_code'] == 'stale_proposal'
        assert store.get_input_revision('Eva') == mutated_rev
        assert effective_event_rows(store, 'Eva') == mutated_rows
        assert not any(row['title'] == 'commitment'
                       for row in mutated_rows)


def test_lock_flexible_on_accept_preference_locks_accepted_items(tmp_path):
    app, client = _client(tmp_path)
    with client:
        app.state.scheduling_agent_provider = MockProvider()
        _seed_duty(client)
        proposal = _propose(client)
        assert proposal['commitments'][0]['timing'] == 'flexible'
        accepted = client.post(
            f"/api/v1/schedule/proposals/{proposal['proposal_id']}/accept",
            json={'lock_flexible_on_accept': True})
        assert accepted.status_code == 200, accepted.text
        payload = accepted.json()
        assert_privacy_clean(payload)
        gym = payload['commitments'][0]
        assert gym['timing'] == 'fixed'
        assert gym['locked'] is True
        assert gym['start_utc'] == '2026-06-02T15:30:00Z'
        assert gym['end_utc'] == '2026-06-02T16:00:00Z'
        rows = effective_event_rows(
            client.app.state.timeline_service.store, 'Eva')
        commitment_rows = [row for row in rows if row['title'] == 'commitment']
        assert len(commitment_rows) == 1
        stored = json.loads(commitment_rows[0]['payload'])
        assert stored['timing'] == 'fixed' and stored['locked'] is True


def test_fixed_meeting_conflicting_with_old_sleep_is_repaired_and_committed(
        tmp_path):
    app, client = _client(tmp_path)
    with client:
        store = app.state.timeline_service.store
        _seed_planned_sleep(store)
        _seed_duty(client)
        old_sleep_rows = effective_event_rows(store, 'Eva')
        assert any(row['event_id'] == 'old-sleep' for row in old_sleep_rows)
        app.state.scheduling_agent_provider = MockProvider(script=[
            {'tool_calls': [{'name': 'modify_commitment', 'arguments': {
                'action': 'create', 'title': 'meeting', 'timing': 'fixed',
                'start_utc': '2026-06-02T14:00:00Z',
                'end_utc': '2026-06-02T15:00:00Z',
                'target_pct': 150,
            }}]},
            {'tool_calls': [{'name': 'search', 'arguments': {
                'max_evaluations': 60, 'refine_evaluations': 8}}]},
            '会议已加入，睡眠计划已调整。',
        ])
        proposal = _propose(client, message='tomorrow 2-3 pm meeting')
        meeting = proposal['commitments'][0]
        assert meeting['action'] == 'create'
        assert meeting['timing'] == 'fixed' and meeting['locked'] is True
        assert proposal['sleep_plan']['blocks']
        for block in proposal['sleep_plan']['blocks']:
            assert not _overlaps_atom(
                block['start_utc'], block['end_utc'],
                '2026-06-02T14:00:00Z', '2026-06-02T15:00:00Z')

        accepted = client.post(
            f"/api/v1/schedule/proposals/{proposal['proposal_id']}/accept",
            json={})
        assert accepted.status_code == 200, accepted.text
        assert_privacy_clean(accepted.json())
        rows = effective_event_rows(store, 'Eva')
        meeting_rows = [row for row in rows if row['title'] == 'commitment']
        assert len(meeting_rows) == 1
        assert meeting_rows[0]['event_id'] == meeting['id']
        planned_sleep = [row for row in rows
                         if row['track'] == 'sleep'
                         and row['realization'] == 'planned']
        assert planned_sleep
        assert all(row['event_id'] != 'old-sleep' for row in planned_sleep)
        # Verify no effective planned sleep overlaps the fixed meeting.
        from app.services.schedule_snapshot import planned_sleep_block_from_row
        for row in planned_sleep:
            block = planned_sleep_block_from_row(row)
            assert block is not None
            assert not _overlaps_atom(
                block['start_utc'], block['end_utc'],
                meeting['start_utc'], meeting['end_utc'])


def test_accept_rejects_unrepaired_final_conflict_with_zero_db_writes(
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
            '会议已加入。',
        ])
        proposal = _propose(client, message='tomorrow 2-3 pm meeting')
        rev_before = store.get_input_revision('Eva')
        rows_before = effective_event_rows(store, 'Eva')
        rejected = client.post(
            f"/api/v1/schedule/proposals/{proposal['proposal_id']}/accept",
            json={})
        assert rejected.status_code == 409, rejected.text
        payload = rejected.json()
        assert_privacy_clean(payload)
        assert payload['error_code'] == 'proposal_conflict'
        assert payload['conflicts']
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
        proposal = _propose(client)
        accepted = client.post(
            f"/api/v1/schedule/proposals/{proposal['proposal_id']}/accept",
            json={})
        assert_accepted_privacy = accepted.json()
        assert_privacy_clean(assert_accepted_privacy)
        cid = assert_accepted_privacy['commitments'][0]['id']
        for response in (
            client.post(f'/api/v1/commitments/{cid}/lock'),
            client.patch(f'/api/v1/commitments/{cid}/authority',
                         json={'timing': 'flexible'}),
            client.post(f'/api/v1/commitments/{cid}/unlock'),
            client.patch(f'/api/v1/commitments/{cid}', json={
                'start_utc': '2026-06-02T15:30:00Z',
                'end_utc': '2026-06-02T16:15:00Z',
            }),
            client.patch(f'/api/v1/commitments/{cid}', json={
                'start_utc': '2026-06-02T14:00:00Z',
                'end_utc': '2026-06-02T15:45:00Z',
            }),
        ):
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
        })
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
