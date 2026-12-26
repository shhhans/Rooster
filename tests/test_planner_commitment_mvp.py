"""MVP Issue #93 tests through the high-level 6-tool PlannerToolSession seam.

Every assertion exercises observable behavior through ``PlannerToolSession``
public tool methods (``observe`` / ``inspect_landscape`` /
``modify_commitment`` / ``modify_landscape`` / ``modify_sleep`` / ``search``)
and ``execute_tool`` on the real deterministic physiology/search stack.
"""
from copy import deepcopy

import pytest

from app.planner.tools import (
    DEFAULT_COMMITMENT_TAU_HOURS,
    TOOL_NAMES,
    PlannerToolSession,
    execute_tool,
)
from tests.helpers.scenario_fixtures import (
    STEADY_DAY,
    load_scenario_fixture,
    planner_view,
)

HOUR_US = 3_600_000_000
MINUTE_US = 60_000_000


def _h(hours):
    return int(round(hours * HOUR_US))


@pytest.fixture(scope='module')
def base_fixture():
    loaded = load_scenario_fixture(STEADY_DAY)
    return {
        'fixture': loaded,
        'snapshot': planner_view(loaded),
        'horizon': float(loaded['horizon_hours']),
    }


def _session(base_fixture, *, extra_events=()):
    snapshot = deepcopy(base_fixture['snapshot'])
    if extra_events:
        snapshot['events'] = list(snapshot.get('events') or []) + [
            deepcopy(event) for event in extra_events
        ]
    return PlannerToolSession(
        snapshot,
        reference_time_utc=snapshot['now_utc'],
        horizon_hours=base_fixture['horizon'],
    )


def _linked_pulls(session):
    return [pull for pull in session.landscape.pulls
            if pull.linked_commitment_id is not None]


def _independent_pulls(session):
    return [pull for pull in session.landscape.pulls
            if pull.linked_commitment_id is None]


def _commitment_by_id(observed, commitment_id):
    return next(item for item in observed['schedule']['commitments']
                if item['id'] == commitment_id)


def _overlaps(block, start_utc, end_utc):
    return (block['start_utc'] < end_utc
            and block['end_utc'] > start_utc)


# ---------------------------------------------------------------------------
# MVP Acceptance 1: linked peak lifecycle, tau=0.5h, zero residue
# ---------------------------------------------------------------------------
def test_acceptance1_linked_peak_lifecycle_tau_and_independent_pull(base_fixture):
    session = _session(base_fixture)
    created = execute_tool(session, 'modify_commitment', {
        'action': 'create', 'title': 'gym',
        'start_utc': '2026-06-02T01:00:00Z',
        'end_utc': '2026-06-02T02:00:00Z',
        'timing': 'flexible', 'target_pct': 160,
    })
    assert created['ok'] is True
    assert created['status'] == 'created'
    assert created['draft_revision'] == 1
    cid = created['commitment_id']
    assert created['commitment']['timing'] == 'flexible'
    assert created['commitment']['target_pct'] == pytest.approx(160.0)
    assert created['linked_pull_id'] == f'commitment:{cid}:peak'
    assert created['snapshot_id'].endswith('-draft-r1')

    pulls = _linked_pulls(session)
    assert len(pulls) == 1
    linked = pulls[0]
    assert linked.pull_id == created['linked_pull_id']
    assert linked.linked_commitment_id == cid
    assert linked.tau_us == int(round(DEFAULT_COMMITMENT_TAU_HOURS * HOUR_US))
    assert DEFAULT_COMMITMENT_TAU_HOURS == 0.5
    assert linked.start_us == _h(18) and linked.end_us == _h(19)
    assert linked.target_pct == pytest.approx(160.0)

    observed = session.observe()
    assert _commitment_by_id(observed, cid)['timing'] == 'flexible'
    assert observed['landscape_pulls']['pulls'][0][
        'linked_commitment_id'] == cid
    # Peak raises waking weight near its midpoint.
    peak_sample = session.inspect_landscape({
        'start_utc': '2026-06-02T01:30:00Z',
        'end_utc': '2026-06-02T01:45:00Z',
        'step_minutes': 15,
    })
    assert peak_sample['samples'][0]['delta_pct'] > 100.0

    # Updating time and height moves and reshapes the same linked peak with
    # zero old-peak residue.
    updated = session.modify_commitment({
        'action': 'update', 'commitment_id': cid,
        'start_utc': '2026-06-02T03:00:00Z',
        'end_utc': '2026-06-02T04:00:00Z',
        'target_pct': 120,
    })
    assert updated['ok'] is True
    assert updated['status'] == 'updated'
    assert updated['draft_revision'] == 2
    assert len(session.landscape.pulls) == 1
    moved = _linked_pulls(session)[0]
    assert (moved.start_us, moved.end_us) == (_h(20), _h(21))
    assert moved.target_pct == pytest.approx(120.0)
    assert moved.tau_us == int(round(0.5 * HOUR_US))
    old_midpoint = session.inspect_landscape({
        'start_utc': '2026-06-02T01:30:00Z',
        'end_utc': '2026-06-02T01:45:00Z',
        'step_minutes': 15,
    })
    # The old 100% peak midpoint is gone; only a tiny smooth tail from the
    # moved peak remains at its new 2 h distance.
    assert old_midpoint['samples'][0]['delta_pct'] < 25.0
    assert old_midpoint['samples'][0]['delta_pct'] < (
        peak_sample['samples'][0]['delta_pct'] / 4.0)

    # Independent preference in the same current window survives deletion.
    independent = session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'independent-same-window',
        'start_utc': '2026-06-02T03:00:00Z',
        'end_utc': '2026-06-02T04:00:00Z',
        'target_pct': 40,
    })
    assert independent['ok'] is True
    deleted = session.modify_commitment({
        'action': 'delete', 'commitment_id': cid,
    })
    assert deleted['ok'] is True
    assert deleted['status'] == 'deleted'
    assert deleted['draft_revision'] == 3
    assert _linked_pulls(session) == []
    remaining = _independent_pulls(session)
    assert [pull.pull_id for pull in remaining] == ['independent-same-window']
    assert (remaining[0].start_us, remaining[0].end_us) == (_h(20), _h(21))
    assert remaining[0].target_pct == pytest.approx(40.0)
    assert session.observe()['schedule']['commitments'] == []


# ---------------------------------------------------------------------------
# MVP Acceptance 2: flexible <-> fixed toggle retains peak; Gate authority
# ---------------------------------------------------------------------------
def test_acceptance2_toggle_retains_linked_peak_and_gate_protects_fixed(
        base_fixture):
    session = _session(base_fixture)
    created = session.modify_commitment({
        'action': 'create', 'title': 'evening class',
        'start_utc': '2026-06-01T23:00:00Z',
        'end_utc': '2026-06-02T01:00:00Z',
        'timing': 'flexible', 'target_pct': 180,
    })
    assert created['ok'] is True
    cid = created['commitment_id']
    before_pull = _linked_pulls(session)[0]

    draft = session.modify_sleep({
        'blocks': [{
            'start_utc': '2026-06-01T23:00:00Z',
            'end_utc': '2026-06-02T07:00:00Z',
            'role': 'main',
        }],
    })
    assert draft['ok'] is True
    # Flexible overlap is negotiable: the sleep draft passes the gate.
    assert session.observe()['sleep_and_gate']['gate_passed'] is True
    assert session.observe()['sleep_and_gate']['failure_codes'] == []

    locked = session.modify_commitment({
        'action': 'update', 'commitment_id': cid, 'timing': 'fixed',
    })
    assert locked['ok'] is True
    assert locked['commitment']['timing'] == 'fixed'
    assert locked['linked_pull_id'] == before_pull.pull_id
    after_pull = _linked_pulls(session)[0]
    assert after_pull == before_pull
    assert locked['sleep_status'] == 'needs_repair'
    assert locked['needs_repair'] is True
    gate = session.observe()['sleep_and_gate']
    assert gate['gate_passed'] is False
    assert 'fixed_commitment_overlap' in gate['failure_codes']

    searched = session.search({'max_evaluations': 80,
                               'refine_evaluations': 8})
    assert searched['ok'] is True
    assert searched['main'] is not None
    for block in searched['main']['blocks']:
        assert not _overlaps(
            block, '2026-06-01T23:00:00Z', '2026-06-02T01:00:00Z')
    assert searched['sleep_status'] == 'ok'
    assert searched['conflict_count'] == 0
    assert session.observe()['sleep_and_gate']['gate_passed'] is True

    unlocked = session.modify_commitment({
        'action': 'update', 'commitment_id': cid, 'timing': 'flexible',
    })
    assert unlocked['ok'] is True
    assert unlocked['commitment']['timing'] == 'flexible'
    # Unlock changes authority only; linked peak remains identical.
    assert _linked_pulls(session)[0] == before_pull
    # The solver may once again place sleep in that window.
    draft_again = session.modify_sleep({
        'blocks': [{
            'start_utc': '2026-06-01T23:00:00Z',
            'end_utc': '2026-06-02T07:00:00Z',
            'role': 'main',
        }],
    })
    assert draft_again['ok'] is True
    gate_unlocked = session.observe()['sleep_and_gate']
    assert gate_unlocked['gate_passed'] is True
    assert 'fixed_commitment_overlap' not in gate_unlocked['failure_codes']
    assert _linked_pulls(session)[0] == before_pull


# ---------------------------------------------------------------------------
# Deterministic conflict matrix and atomic rollback
# ---------------------------------------------------------------------------
def test_conflict_matrix_fixed_duty_commute_flight_touching_and_rollback(
        base_fixture):
    commute = {
        'id': 'evening-commute', 'kind': 'commute',
        'start_utc': '2026-06-01T17:00:00Z',
        'end_utc': '2026-06-01T18:00:00Z', 'timezone': 'UTC',
    }
    flight = {
        'id': 'next-day-flight', 'kind': 'flight',
        'start_utc': '2026-06-02T21:00:00Z',
        'end_utc': '2026-06-02T22:00:00Z', 'timezone': 'UTC',
    }
    session = _session(base_fixture, extra_events=[commute, flight])
    before_observe = session.observe()
    before_revision = session.draft_revision

    duty_reject = session.modify_commitment({
        'action': 'create', 'title': 'inside duty',
        'start_utc': '2026-06-01T10:00:00Z',
        'end_utc': '2026-06-01T11:00:00Z',
        'timing': 'fixed', 'target_pct': 150,
    })
    assert duty_reject['ok'] is False
    assert duty_reject['code'] == 'schedule_overlap'
    assert duty_reject['written'] is False
    conflict = duty_reject['conflicts'][0]
    assert conflict['kind'] == 'duty'
    assert conflict['id'] == 'steady-duty-day-1'
    assert conflict['overlap_start_utc'] == '2026-06-01T10:00:00Z'
    assert conflict['overlap_end_utc'] == '2026-06-01T11:00:00Z'
    assert conflict['overlap_minutes'] == pytest.approx(60.0)
    assert session.observe() == before_observe
    assert session.landscape.pulls == ()
    assert session.draft_revision == before_revision

    commute_reject = session.modify_commitment({
        'action': 'create', 'title': 'inside commute',
        'start_utc': '2026-06-01T17:30:00Z',
        'end_utc': '2026-06-01T18:30:00Z',
        'timing': 'fixed',
    })
    assert commute_reject['ok'] is False
    assert commute_reject['code'] == 'schedule_overlap'
    assert any(item['kind'] == 'commute'
               and item['id'] == 'evening-commute'
               for item in commute_reject['conflicts'])

    flight_reject = session.modify_commitment({
        'action': 'create', 'title': 'inside flight',
        'start_utc': '2026-06-02T21:30:00Z',
        'end_utc': '2026-06-02T22:30:00Z',
        'timing': 'fixed',
    })
    assert flight_reject['ok'] is False
    assert flight_reject['code'] == 'schedule_overlap'
    assert any(item['kind'] == 'flight'
               and item['id'] == 'next-day-flight'
               for item in flight_reject['conflicts'])

    # Touching endpoints are legal (half-open [start, end)).
    touch = session.modify_commitment({
        'action': 'create', 'title': 'duty edge',
        'start_utc': '2026-06-02T17:00:00Z',
        'end_utc': '2026-06-02T18:00:00Z',
        'timing': 'fixed', 'target_pct': 140,
    })
    assert touch['ok'] is True
    touch_id = touch['commitment_id']
    touch2 = session.modify_commitment({
        'action': 'create', 'title': 'touching fixed',
        'start_utc': '2026-06-02T18:00:00Z',
        'end_utc': '2026-06-02T20:00:00Z',
        'timing': 'fixed', 'target_pct': 140,
    })
    assert touch2['ok'] is True
    assert touch2['commitment_id'] != touch_id

    before_update = session.observe()
    fixed_clash = session.modify_commitment({
        'action': 'create', 'title': 'double booked',
        'start_utc': '2026-06-02T19:00:00Z',
        'end_utc': '2026-06-02T21:00:00Z',
        'timing': 'fixed',
    })
    assert fixed_clash['ok'] is False
    assert fixed_clash['code'] == 'schedule_overlap'
    assert any(item['kind'] == 'fixed_commitment'
               and item['id'] == touch2['commitment_id']
               for item in fixed_clash['conflicts'])

    # Failed update rolls back atomically: original commitment, linked peak,
    # revision and landscape stay intact.
    failed_update = session.modify_commitment({
        'action': 'update', 'commitment_id': touch2['commitment_id'],
        'start_utc': '2026-06-01T10:00:00Z',
        'end_utc': '2026-06-01T11:00:00Z',
        'target_pct': 30,
    })
    assert failed_update['ok'] is False
    assert failed_update['code'] == 'schedule_overlap'
    assert session.observe() == before_update
    linked = next(pull for pull in _linked_pulls(session)
                  if pull.linked_commitment_id == touch2['commitment_id'])
    assert (linked.start_us, linked.end_us) == (_h(35), _h(37))
    assert linked.target_pct == pytest.approx(140.0)
    assert session.draft_revision == before_update['draft_revision']

    # Unknown fields such as alertness and out-of-range target_pct are rejected
    # without mutation.
    for bad_args in (
        {
            'action': 'create', 'title': 'bad',
            'start_utc': '2026-06-02T21:00:00Z',
            'end_utc': '2026-06-02T22:00:00Z',
            'timing': 'flexible', 'alertness': 'high',
        },
        {
            'action': 'create', 'title': 'bad target',
            'start_utc': '2026-06-02T21:00:00Z',
            'end_utc': '2026-06-02T22:00:00Z',
            'timing': 'flexible', 'target_pct': 200.1,
        },
    ):
        snapshot_before = session.observe()
        rejected = session.modify_commitment(bad_args)
        assert rejected['ok'] is False
        assert session.observe() == snapshot_before


def test_conflict_matrix_flexible_coverage_overlap_rules(base_fixture):
    commute = {
        'id': 'evening-commute', 'kind': 'commute',
        'start_utc': '2026-06-01T17:00:00Z',
        'end_utc': '2026-06-01T18:00:00Z', 'timezone': 'UTC',
    }
    session = _session(base_fixture, extra_events=[commute])
    before = session.observe()

    # Duty [09,17) + Commute [17,18) cover the flexible window 100%.
    covered = session.modify_commitment({
        'action': 'create', 'title': 'covered flexible',
        'start_utc': '2026-06-01T16:00:00Z',
        'end_utc': '2026-06-01T18:00:00Z',
        'timing': 'flexible', 'target_pct': 150,
    })
    assert covered['ok'] is False
    assert covered['code'] == 'fully_covered_by_hard_spans'
    assert covered['coverage_diagnostic']['coverage_fraction'] == 1.0
    assert covered['coverage_diagnostic']['remaining_open_us'] == 0
    assert session.observe() == before

    # Fixed Commitment participates in the flexible union coverage.
    fixed = session.modify_commitment({
        'action': 'create', 'title': 'fixed bridge',
        'start_utc': '2026-06-01T18:00:00Z',
        'end_utc': '2026-06-01T19:00:00Z',
        'timing': 'fixed', 'target_pct': 150,
    })
    assert fixed['ok'] is True
    covered_by_fixed = session.modify_commitment({
        'action': 'create', 'title': 'covered by fixed',
        'start_utc': '2026-06-01T18:00:00Z',
        'end_utc': '2026-06-01T19:00:00Z',
        'timing': 'flexible',
    })
    assert covered_by_fixed['ok'] is False
    assert covered_by_fixed['code'] == 'fully_covered_by_hard_spans'

    # Partial overlap is accepted with remaining-open diagnostic.
    partial = session.modify_commitment({
        'action': 'create', 'title': 'partial flexible',
        'start_utc': '2026-06-01T16:00:00Z',
        'end_utc': '2026-06-01T22:00:00Z',
        'timing': 'flexible', 'target_pct': 130,
    })
    assert partial['ok'] is True
    diag = partial['partial_coverage']
    assert diag['code'] == 'partial_hard_span_overlap'
    assert diag['coverage_fraction'] == pytest.approx(0.5)
    assert diag['covered_us'] == _h(3)
    assert diag['uncovered_us'] == _h(3)
    assert diag['remaining_open_spans'] == [{
        'start_us': _h(12),
        'end_us': _h(15),
        'start_utc': '2026-06-01T19:00:00Z',
        'end_utc': '2026-06-01T22:00:00Z',
        'duration_minutes': 180.0,
    }]
    assert partial['remaining_open_spans'] == diag['remaining_open_spans']

    # flexible + flexible overlap is allowed.
    second = session.modify_commitment({
        'action': 'create', 'title': 'second flexible',
        'start_utc': '2026-06-01T20:00:00Z',
        'end_utc': '2026-06-01T22:00:00Z',
        'timing': 'flexible', 'target_pct': 110,
    })
    assert second['ok'] is True

    # New fixed overlapping an existing flexible is accepted and flags the
    # affected flexible window without moving/deleting it.
    fixed_over_flex = session.modify_commitment({
        'action': 'create', 'title': 'fixed over flexible',
        'start_utc': '2026-06-01T19:30:00Z',
        'end_utc': '2026-06-01T20:30:00Z',
        'timing': 'fixed', 'target_pct': 170,
    })
    assert fixed_over_flex['ok'] is True
    affected_ids = {
        item['id'] for item in fixed_over_flex['affected_flexible_commitments']
    }
    assert second['commitment_id'] in affected_ids
    assert partial['commitment_id'] in affected_ids
    for item in fixed_over_flex['affected_flexible_commitments']:
        assert item['overlap_start_us'] < item['overlap_end_us']
    observed = session.observe()
    observed_partial = _commitment_by_id(observed, partial['commitment_id'])
    assert observed_partial['start_utc'] == '2026-06-01T16:00:00Z'
    assert observed_partial['end_utc'] == '2026-06-01T22:00:00Z'
    assert observed_partial['timing'] == 'flexible'


# ---------------------------------------------------------------------------
# MVP Acceptance 4: sleep repair and pinned sleep blocks
# ---------------------------------------------------------------------------
def test_acceptance4_unpinned_sleep_conflict_needs_repair_then_search_repairs(
        base_fixture):
    session = _session(base_fixture)
    draft = session.modify_sleep({
        'blocks': [{
            'start_utc': '2026-06-01T23:00:00Z',
            'end_utc': '2026-06-02T07:00:00Z',
            'role': 'main',
        }],
    })
    assert draft['ok'] is True
    assert draft['pinned_block_ids'] == []

    fixed = session.modify_commitment({
        'action': 'create', 'title': 'late meeting',
        'start_utc': '2026-06-02T02:00:00Z',
        'end_utc': '2026-06-02T03:00:00Z',
        'timing': 'fixed', 'target_pct': 150,
    })
    assert fixed['ok'] is True
    assert fixed['sleep_status'] == 'needs_repair'
    assert fixed['needs_repair'] is True
    assert fixed['pinned_sleep_conflict'] is None
    assert fixed['conflicting_sleep_blocks']
    blocked_id = fixed['conflicting_sleep_blocks'][0]['block_id']
    assert blocked_id == draft['blocks'][0]['block_id']

    observed = session.observe()
    assert observed['sleep_status'] == 'needs_repair'
    gate = observed['sleep_and_gate']
    assert gate['gate_passed'] is False
    assert 'fixed_commitment_overlap' in gate['failure_codes']
    # Observation and modify_sleep did not alter the current draft seed.
    assert session.sleep_draft.blocks[0].start_utc \
        == '2026-06-01T23:00:00Z'

    repaired = session.search({'max_evaluations': 80,
                               'refine_evaluations': 8})
    assert repaired['ok'] is True
    assert repaired['mode'] == 'warm'
    assert repaired['main'] is not None
    assert repaired['sleep_status'] == 'ok'
    assert repaired['needs_repair'] is False
    assert repaired['conflict_count'] == 0
    assert repaired['sleep_conflicts'] == []
    assert repaired['resolved_sleep_conflicts'] >= 1
    for block in repaired['main']['blocks']:
        assert not _overlaps(
            block, '2026-06-02T02:00:00Z', '2026-06-02T03:00:00Z')
    after = session.observe()
    assert after['sleep_status'] == 'ok'
    assert after['sleep_and_gate']['gate_passed'] is True
    assert after['sleep_and_gate']['failure_codes'] == []


def test_acceptance4_pinned_sleep_conflict_is_flagged_and_never_moved(
        base_fixture):
    session = _session(base_fixture)
    draft = session.modify_sleep({
        'blocks': [{
            'start_utc': '2026-06-01T23:00:00Z',
            'end_utc': '2026-06-02T07:00:00Z',
            'role': 'main',
        }],
        'pinned': [0],
    })
    assert draft['ok'] is True
    pinned_id = draft['pinned_block_ids'][0]
    assert pinned_id == draft['blocks'][0]['block_id']
    pinned_before = session.sleep_draft.blocks[0]

    fixed = session.modify_commitment({
        'action': 'create', 'title': 'night appointment',
        'start_utc': '2026-06-02T02:00:00Z',
        'end_utc': '2026-06-02T03:00:00Z',
        'timing': 'fixed',
    })
    assert fixed['ok'] is True
    assert fixed['sleep_status'] == 'pinned_sleep_conflict'
    assert fixed['pinned_sleep_conflict'] is not None
    assert fixed['pinned_sleep_conflict']['code'] == 'pinned_sleep_conflict'
    assert pinned_id in fixed['pinned_sleep_conflict']['block_ids']
    assert fixed['conflicting_sleep_blocks'][0]['pinned'] is True

    observed = session.observe()
    assert observed['sleep_status'] == 'pinned_sleep_conflict'
    assert observed['pinned_sleep_conflict'] is not None
    assert observed['sleep_and_gate']['gate_passed'] is False
    assert pinned_id in observed['sleep_and_gate']['seed'][
        'pinned_block_ids']

    blocked = session.search({'max_evaluations': 60})
    assert blocked['ok'] is False
    assert blocked['status'] == 'pinned_sleep_conflict'
    assert blocked['code'] == 'pinned_sleep_conflict'
    assert blocked['main'] is None
    assert blocked['pinned_sleep_conflict']['code'] \
        == 'pinned_sleep_conflict'
    # Pinned block identity, span and role remain literally untouched.
    assert session.sleep_draft.pinned_block_ids == (pinned_id,)
    assert session.sleep_draft.blocks[0] == pinned_before
    assert session.observe()['sleep_and_gate']['sleep_blocks'][0][
        'pinned'] is True


# ---------------------------------------------------------------------------
# Stable pinned block identity across prepending and cold-start
# ---------------------------------------------------------------------------
def test_pinned_identity_survives_prepending_nap_and_cold_start(base_fixture):
    session = _session(base_fixture)
    first = session.modify_sleep({
        'blocks': [{
            'start_utc': '2026-06-01T23:00:00Z',
            'end_utc': '2026-06-02T07:00:00Z',
            'role': 'main',
        }],
        'pinned': [0],
    })
    assert first['ok'] is True
    main_id = first['pinned_block_ids'][0]
    main_start = first['blocks'][0]['start_utc']
    main_end = first['blocks'][0]['end_utc']

    # Prepend an unpinned nap without re-sending pins: the old pin follows
    # the stable main block identity to its new sorted index (1), never onto
    # the prepended nap.
    prepended = session.modify_sleep({
        'blocks': [
            {
                'start_utc': '2026-06-01T10:00:00Z',
                'end_utc': '2026-06-01T10:30:00Z',
                'role': 'nap',
            },
            {
                'block_id': main_id,
                'start_utc': main_start,
                'end_utc': main_end,
                'role': 'main',
            },
        ],
    })
    assert prepended['ok'] is True
    assert prepended['pinned_block_ids'] == [main_id]
    assert prepended['pinned_block_indices'] == [1]
    assert prepended['blocks'][0]['role'] == 'nap'
    assert prepended['blocks'][0]['pinned'] is False
    assert prepended['blocks'][1]['block_id'] == main_id
    assert prepended['blocks'][1]['pinned'] is True
    assert prepended['blocks'][0]['block_id'] != main_id

    # Legacy pinned indices remain backward compatible.
    legacy = session.modify_sleep({
        'blocks': prepended['blocks'],
        'pinned': [1],
    })
    assert legacy['ok'] is True
    assert legacy['pinned_block_indices'] == [1]
    assert legacy['pinned_block_ids'] == [main_id]

    # Explicit pinned_block_ids input works too.
    by_id = session.modify_sleep({
        'blocks': prepended['blocks'],
        'pinned_block_ids': [main_id],
    })
    assert by_id['ok'] is True
    assert by_id['pinned_block_ids'] == [main_id]
    assert by_id['pinned_block_indices'] == [1]

    warm = session.search({'max_evaluations': 60,
                           'refine_evaluations': 6})
    assert warm['ok'] is True
    assert warm['mode'] == 'warm'
    assert warm['main'] is not None
    assert warm['pinned_block_ids'] == [main_id]
    assert warm['pinned_blocks_preserved'] is True
    assert any(block['start_utc'] == main_start
               and block['end_utc'] == main_end
               and block['role'] == 'main'
               for block in warm['main']['blocks'])
    assert main_id in warm['sleep_draft']['pinned_block_ids']

    cold = session.search({'max_evaluations': 80, 'cold_start': True})
    assert cold['ok'] is True
    assert cold['mode'] == 'cold'
    assert cold['main'] is not None
    assert cold['pinned_block_ids'] == [main_id]
    assert any(block['start_utc'] == main_start
               and block['end_utc'] == main_end
               and block['role'] == 'main'
               for block in cold['main']['blocks'])
    assert main_id in cold['sleep_draft']['pinned_block_ids']
    pinned_draft_blocks = [
        block for block in cold['sleep_draft']['blocks']
        if block['block_id'] == main_id
    ]
    assert len(pinned_draft_blocks) == 1
    pinned_draft = pinned_draft_blocks[0]
    assert pinned_draft['start_utc'] == main_start
    assert pinned_draft['end_utc'] == main_end
    assert pinned_draft['role'] == 'main'
    assert pinned_draft['pinned'] is True


# ---------------------------------------------------------------------------
# Unified session draft refresh, immutability and single-writer ownership
# ---------------------------------------------------------------------------
def test_session_refresh_immutability_and_landscape_ownership(base_fixture):
    snapshot = deepcopy(base_fixture['snapshot'])
    snapshot_copy = deepcopy(snapshot)
    session = PlannerToolSession(
        snapshot,
        reference_time_utc=snapshot['now_utc'],
        horizon_hours=base_fixture['horizon'],
    )
    assert session.timeline_snapshot == snapshot_copy

    session.modify_sleep({
        'blocks': [{
            'start_utc': '2026-06-01T23:00:00Z',
            'end_utc': '2026-06-02T07:00:00Z',
            'role': 'main',
        }],
    })
    session.modify_landscape({
        'action': 'upsert_pull', 'pull_id': 'independent',
        'start_utc': '2026-06-02T03:00:00Z',
        'end_utc': '2026-06-02T04:00:00Z',
        'target_pct': 35,
    })
    initial_search = session.search({'max_evaluations': 20})
    assert initial_search['ok'] is True
    assert session.last_search_result is not None
    old_snapshot_id = session.snapshot_id
    old_revision = session.draft_revision

    created = session.modify_commitment({
        'action': 'create', 'title': 'dinner',
        'start_utc': '2026-06-02T21:00:00Z',
        'end_utc': '2026-06-02T22:00:00Z',
        'timing': 'flexible', 'target_pct': 150,
    })
    assert created['ok'] is True
    cid = created['commitment_id']
    assert session.draft_revision == old_revision + 1
    assert session.snapshot_id != old_snapshot_id
    assert session.geometry.snapshot_id == session.snapshot_id
    assert session.landscape.snapshot_id == session.snapshot_id
    assert session.sleep_draft.snapshot_id == session.snapshot_id
    assert session.last_search_result is None
    assert 'draft-r' in session.snapshot_id
    # Caller input and public snapshot attribute are byte-for-byte untouched.
    assert snapshot == snapshot_copy
    assert session.timeline_snapshot == snapshot_copy

    observed = session.observe()
    assert observed['draft_revision'] == old_revision + 1
    assert observed['snapshot_id'] == session.snapshot_id
    assert observed['session_draft']['revision'] == old_revision + 1
    assert _commitment_by_id(observed, cid)['timing'] == 'flexible'
    assert any(pull['pull_id'] == 'independent'
               for pull in observed['landscape_pulls']['pulls'])
    # inspect_landscape validates against the refreshed geometry/landscape.
    inspected = session.inspect_landscape({
        'start_utc': '2026-06-02T21:00:00Z',
        'end_utc': '2026-06-02T21:30:00Z',
        'step_minutes': 15,
    })
    assert inspected['ok'] is True
    assert inspected['landscape']['snapshot_id'] == session.snapshot_id

    # Independent preference edits cannot overwrite/remove a linked peak.
    linked_pull_id = created['linked_pull_id']
    for action_args in (
        {'action': 'upsert_pull', 'pull_id': linked_pull_id,
         'start_utc': '2026-06-02T21:00:00Z',
         'end_utc': '2026-06-02T22:00:00Z', 'target_pct': 10},
        {'action': 'remove_pull', 'pull_id': linked_pull_id},
    ):
        rejected = session.modify_landscape(action_args)
        assert rejected['ok'] is False
        assert rejected['code'] == 'commitment_linked_peak'
        assert rejected['written'] is False
    linked_pull = next(pull for pull in session.landscape.pulls
                       if pull.linked_commitment_id == cid)
    assert linked_pull.target_pct == pytest.approx(150.0)

    # reset clears independent pulls but preserves commitment-linked peaks.
    reset = session.modify_landscape({'action': 'reset'})
    assert reset['ok'] is True
    assert reset['removed_independent_pull_ids'] == ['independent']
    assert reset['preserved_linked_pull_ids'] == [linked_pull_id]
    assert [pull.pull_id for pull in session.landscape.pulls] == [
        linked_pull_id]
    assert session.landscape.pulls[0].linked_commitment_id == cid

    # Update refreshes snapshot/revision and invalidates a stale search result.
    session.search({'max_evaluations': 20})
    assert session.last_search_result is not None
    before_update = session.observe()
    updated = session.modify_commitment({
        'action': 'update', 'commitment_id': cid,
        'start_utc': '2026-06-02T23:00:00Z',
        'end_utc': '2026-06-03T00:00:00Z',
        'target_pct': 90,
    })
    assert updated['ok'] is True
    assert updated['draft_revision'] == before_update['draft_revision'] + 1
    assert session.snapshot_id != before_update['snapshot_id']
    assert session.last_search_result is None
    after_update = session.observe()
    assert _commitment_by_id(after_update, cid)['start_utc'] \
        == '2026-06-02T23:00:00Z'
    assert _commitment_by_id(after_update, cid)['target_pct'] == \
        pytest.approx(90.0)
    linked_updated = next(pull for pull in session.landscape.pulls
                          if pull.linked_commitment_id == cid)
    assert linked_updated.tau_us == int(round(0.5 * HOUR_US))
    assert linked_updated.start_us == _h(40)
    assert linked_updated.end_us == _h(41)
    assert snapshot == snapshot_copy
    assert session.timeline_snapshot == snapshot_copy
    assert TOOL_NAMES == (
        'observe', 'inspect_landscape', 'modify_commitment',
        'modify_landscape', 'modify_sleep', 'search')
