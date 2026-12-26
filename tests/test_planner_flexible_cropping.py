"""M2 tests through the high-level 6-tool ``PlannerToolSession`` seam.

Covers flexible Commitment sleep-intrusion projection (``intact`` /
``cropped_left`` / ``cropped_right`` / ``mid_split`` / ``fully_covered``),
solver candidate filtering before frontier selection and continuous polish,
the fixed-input Landscape invariant, and the ``fixed`` vs ``flexible``
contrast.  Every assertion uses the public tool methods (``modify_commitment``,
``modify_sleep``, ``observe``, ``search``) on the real deterministic kernel.
"""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from app.contracts.time import dt
from app.planner.tools import PlannerToolSession
from tests.helpers.scenario_fixtures import (
    STEADY_DAY,
    load_scenario_fixture,
    planner_view,
)

US_PER_MINUTE = 60_000_000
ALLOWED_STATUSES = {'intact', 'cropped_left', 'cropped_right'}


@pytest.fixture(scope='module')
def base_fixture():
    loaded = load_scenario_fixture(STEADY_DAY)
    return {
        'fixture': loaded,
        'snapshot': planner_view(loaded),
        'horizon': float(loaded['horizon_hours']),
    }


def _session(base_fixture, *, drop_duty=False, snapshot=None):
    if snapshot is None:
        snapshot = deepcopy(base_fixture['snapshot'])
        if drop_duty:
            snapshot['events'] = [
                deepcopy(event) for event in snapshot.get('events') or []
                if event.get('kind') != 'duty'
            ]
    return PlannerToolSession(
        snapshot,
        reference_time_utc=base_fixture['snapshot']['now_utc'],
        horizon_hours=base_fixture['horizon'],
    )


def _rel_us(session, instant_utc):
    return int(round(
        (dt(instant_utc) - session.kernel.t0).total_seconds() * 1_000_000))


def _flexible_observed(observed):
    flexible = observed['schedule']['flexible_commitments']
    assert len(flexible) == 1
    return flexible[0]


def _flexible_projection(payload):
    projections = payload['flexible_commitment_projections']
    assert projections == payload['flexible_commitments']
    assert len(projections) == 1
    return projections[0]


# ---------------------------------------------------------------------------
# Pure classification / observe projection through the session draft view
# ---------------------------------------------------------------------------
def test_observe_projects_single_side_crop_touching_mid_split_and_full(
        base_fixture):
    session = _session(base_fixture, drop_duty=True)
    snapshot_before = deepcopy(session.timeline_snapshot)
    created = session.modify_commitment({
        'action': 'create', 'title': 'gym',
        'start_utc': '2026-06-01T15:00:00Z',
        'end_utc': '2026-06-01T16:00:00Z',
        'timing': 'flexible', 'target_pct': 150,
    })
    assert created['ok'] is True
    cid = created['commitment_id']

    def observe_for(sleep_start, sleep_end):
        draft = session.modify_sleep({
            'blocks': [{
                'start_utc': sleep_start, 'end_utc': sleep_end,
                'role': 'main',
            }],
        })
        assert draft['ok'] is True
        observed = session.observe()
        projected = _flexible_observed(observed)
        commitment = observed['schedule']['commitments'][0]
        assert projected['timing'] == 'flexible'
        assert commitment['timing'] == 'flexible'
        assert projected['intrusion_status'] == commitment[
            'intrusion_status']
        assert projected['effective_start_utc'] == commitment[
            'effective_start_utc']
        assert projected['effective_end_utc'] == commitment[
            'effective_end_utc']
        # Original Commitment window is never rewritten by projection.
        for item in (projected, commitment):
            assert item['id'] == cid
            assert item['start_utc'] == '2026-06-01T15:00:00Z'
            assert item['end_utc'] == '2026-06-01T16:00:00Z'
            assert item['original_start_utc'] == '2026-06-01T15:00:00Z'
            assert item['original_end_utc'] == '2026-06-01T16:00:00Z'
        return projected

    # MVP gym example: 15:00-16:00 minus sleep 14:00-15:30 -> 15:30-16:00.
    left = observe_for('2026-06-01T14:00:00Z', '2026-06-01T15:30:00Z')
    assert left['intrusion_status'] == 'cropped_left'
    assert left['effective_start_utc'] == '2026-06-01T15:30:00Z'
    assert left['effective_end_utc'] == '2026-06-01T16:00:00Z'
    assert left['remaining_minutes'] == pytest.approx(30.0)
    assert left['cropped_minutes'] == pytest.approx(30.0)
    assert left['fragment_count'] == 1
    assert left['timing'] == 'flexible'

    # Symmetric crop: 15:00-16:00 minus sleep 15:30-17:00 -> 15:00-15:30.
    right = observe_for('2026-06-01T15:30:00Z', '2026-06-01T17:00:00Z')
    assert right['intrusion_status'] == 'cropped_right'
    assert right['effective_start_utc'] == '2026-06-01T15:00:00Z'
    assert right['effective_end_utc'] == '2026-06-01T15:30:00Z'
    assert right['remaining_minutes'] == pytest.approx(30.0)
    assert right['cropped_minutes'] == pytest.approx(30.0)

    # Touching endpoints cause zero positive intrusion and stay intact.
    touch_left = observe_for(
        '2026-06-01T14:00:00Z', '2026-06-01T15:00:00Z')
    assert touch_left['intrusion_status'] == 'intact'
    assert touch_left['effective_start_utc'] == '2026-06-01T15:00:00Z'
    assert touch_left['effective_end_utc'] == '2026-06-01T16:00:00Z'
    assert touch_left['remaining_minutes'] == pytest.approx(60.0)
    assert touch_left['cropped_minutes'] == pytest.approx(0.0)

    touch_right = observe_for(
        '2026-06-01T16:00:00Z', '2026-06-01T17:00:00Z')
    assert touch_right['intrusion_status'] == 'intact'
    assert touch_right['remaining_minutes'] == pytest.approx(60.0)
    assert touch_right['cropped_minutes'] == pytest.approx(0.0)

    # Middle sleep leaves two disconnected fragments -> mid_split projection.
    split = observe_for('2026-06-01T15:15:00Z', '2026-06-01T15:45:00Z')
    assert split['intrusion_status'] == 'mid_split'
    assert split['effective_start_utc'] == '2026-06-01T15:00:00Z'
    assert split['effective_end_utc'] == '2026-06-01T16:00:00Z'
    assert split['remaining_minutes'] == pytest.approx(30.0)
    assert split['cropped_minutes'] == pytest.approx(30.0)
    assert split['fragment_count'] == 2
    assert [
        (span['start_utc'], span['end_utc'])
        for span in split['remaining_spans']
    ] == [
        ('2026-06-01T15:00:00Z', '2026-06-01T15:15:00Z'),
        ('2026-06-01T15:45:00Z', '2026-06-01T16:00:00Z'),
    ]

    # Complete swallow -> fully_covered with no visible remaining window.
    covered = observe_for(
        '2026-06-01T14:00:00Z', '2026-06-01T17:00:00Z')
    assert covered['intrusion_status'] == 'fully_covered'
    assert covered['effective_start_utc'] is None
    assert covered['effective_end_utc'] is None
    assert covered['remaining_minutes'] == pytest.approx(0.0)
    assert covered['cropped_minutes'] == pytest.approx(60.0)
    assert covered['fragment_count'] == 0
    assert covered['timing'] == 'flexible'

    # Underlying caller snapshot never changes.
    assert snapshot_before == session.timeline_snapshot


def test_observe_without_sleep_draft_reports_intact_flexible_projection(
        base_fixture):
    session = _session(base_fixture)
    created = session.modify_commitment({
        'action': 'create', 'title': 'gym',
        'start_utc': '2026-06-02T18:00:00Z',
        'end_utc': '2026-06-02T19:00:00Z',
        'timing': 'flexible', 'target_pct': 150,
    })
    assert created['ok'] is True
    observed = session.observe()
    projected = _flexible_observed(observed)
    assert observed['sleep_and_gate']['has_sleep_plan'] is False
    assert projected['intrusion_status'] == 'intact'
    assert projected['effective_start_utc'] == '2026-06-02T18:00:00Z'
    assert projected['effective_end_utc'] == '2026-06-02T19:00:00Z'
    assert projected['remaining_minutes'] == pytest.approx(60.0)
    assert projected['cropped_minutes'] == pytest.approx(0.0)
    assert projected['timing'] == 'flexible'


# ---------------------------------------------------------------------------
# Solver candidate filtering, deterministic diagnostics and draft projection
# ---------------------------------------------------------------------------
def test_search_filters_mid_split_and_fully_covered_before_selection(
        base_fixture):
    start = '2026-06-01T23:30:00Z'
    end = '2026-06-02T06:30:00Z'

    def make_session():
        session = _session(base_fixture)
        created = session.modify_commitment({
            'action': 'create', 'title': 'flexible window',
            'start_utc': start, 'end_utc': end,
            'timing': 'flexible', 'target_pct': 150,
        })
        assert created['ok'] is True
        return session

    session = make_session()
    linked_before = tuple(pull for pull in session.landscape.pulls)
    assert len(linked_before) == 1
    linked = linked_before[0]
    assert (linked.start_us, linked.end_us) == (
        _rel_us(session, start), _rel_us(session, end))
    assert linked.target_pct == pytest.approx(150.0)
    assert linked.tau_us == 30 * US_PER_MINUTE
    landscape_before = session.landscape
    snapshot_before = deepcopy(session.timeline_snapshot)

    result = session.search({
        'max_evaluations': 60, 'cold_start': True})
    assert result['ok'] is True
    assert result['mode'] == 'cold'
    assert result['main'] is not None
    assert result['recommendation'] == result['main']

    diagnostics = result['candidate_filter']
    assert diagnostics == result['candidate_filter_diagnostics']
    assert diagnostics == result['filter_diagnostics']
    assert diagnostics == result['search_info']['candidate_filter']
    assert diagnostics['discrete_mid_split'] > 0
    assert diagnostics['discrete_fully_covered'] > 0
    assert diagnostics['mid_split'] == (
        diagnostics['discrete_mid_split']
        + diagnostics['polish_mid_split'])
    assert diagnostics['fully_covered'] == (
        diagnostics['discrete_fully_covered']
        + diagnostics['polish_fully_covered'])
    assert diagnostics['filtered_total'] == diagnostics['mid_split'] + (
        diagnostics['fully_covered'])
    assert diagnostics['filtered_total'] == (
        diagnostics['discrete_filtered_total']
        + diagnostics['polish_rejected_total'])
    assert diagnostics['eligible_total'] > 0
    assert diagnostics['valid_pool_size'] == (
        diagnostics['eligible_total'] + diagnostics['filtered_total'])
    assert result['valid_pool_size'] == diagnostics['eligible_total']
    assert result['raw_valid_pool_size'] == diagnostics['valid_pool_size']
    assert result['no_eligible_candidates'] is False
    assert result['promotion_status'] == 'promoted'

    # Present candidate/recommended payloads carry the same projection and
    # only allowed intrusion statuses.
    payloads = [result['main'], result['recommendation']]
    payloads.extend(result['alternatives'])
    payloads.extend(result['lifestyle_picks'].values())
    payloads.extend(result['policy_picks'].values())
    seen_payload_ids = set()
    for item in payloads:
        if item is None or id(item) in seen_payload_ids:
            continue
        seen_payload_ids.add(id(item))
        projection = _flexible_projection(item)
        assert projection['timing'] == 'flexible'
        assert projection['intrusion_status'] in ALLOWED_STATUSES
        assert projection['intrusion_status'] != 'mid_split'
        assert projection['intrusion_status'] != 'fully_covered'
        assert projection['start_utc'] == start
        assert projection['end_utc'] == end
        assert projection['original_start_utc'] == start
        assert projection['original_end_utc'] == end
        assert projection['remaining_minutes'] + projection[
            'cropped_minutes'] == pytest.approx(420.0)
        if projection['intrusion_status'] == 'cropped_right':
            assert projection['effective_start_utc'] == start
            assert projection['effective_end_utc'] < end
        if projection['intrusion_status'] == 'cropped_left':
            assert projection['effective_start_utc'] > start
            assert projection['effective_end_utc'] == end

    main_projection = result['main']['flexible_commitment_projections'][0]
    assert result['flexible_commitments'] == [
        main_projection]
    assert result['flexible_commitment_projections'] == [
        main_projection]

    # observe() shares the same projection against the promoted sleep draft.
    observed = session.observe()
    observed_projection = _flexible_observed(observed)
    for key in ('intrusion_status', 'effective_start_utc',
                'effective_end_utc', 'remaining_minutes', 'cropped_minutes',
                'timing'):
        assert observed_projection[key] == main_projection[key]
    assert observed['schedule']['commitments'][0]['intrusion_status'] == \
        main_projection['intrusion_status']

    # Fixed input Landscape and all commitment-linked peaks stay immutable.
    assert session.landscape == landscape_before
    assert tuple(session.landscape.pulls) == linked_before
    linked_after = session.landscape.pulls[0]
    assert (linked_after.start_us, linked_after.end_us) == (
        linked.start_us, linked.end_us)
    assert linked_after.target_pct == pytest.approx(150.0)
    assert linked_after.tau_us == 30 * US_PER_MINUTE
    assert linked_after.linked_commitment_id == linked.linked_commitment_id
    assert session.timeline_snapshot == snapshot_before

    # Deterministic filter diagnostics across identical fresh sessions.
    repeated = make_session().search({
        'max_evaluations': 60, 'cold_start': True})
    assert repeated['candidate_filter'] == result['candidate_filter']
    assert repeated['main']['plan'] == result['main']['plan']


def test_search_reports_no_eligible_candidate_without_promoting_forbidden(
        base_fixture):
    session = _session(base_fixture)
    created = session.modify_commitment({
        'action': 'create', 'title': 'all day flexible',
        'start_utc': '2026-06-01T07:00:00Z',
        'end_utc': '2026-06-03T07:00:00Z',
        'timing': 'flexible', 'target_pct': 150,
    })
    assert created['ok'] is True
    landscape_before = session.landscape

    result = session.search({
        'max_evaluations': 50, 'cold_start': True})
    assert result['ok'] is True
    assert result['main'] is None
    assert result['recommendation'] is None
    assert result['alternatives'] == []
    assert result['lifestyle_picks'] == {
        'more_daytime': None, 'less_fatigue': None, 'reserve_first': None}
    assert result['no_eligible_candidates'] is True
    assert result['promotion_status'] == 'no_eligible_candidates'
    assert result['flexible_commitments'] == []
    assert result['flexible_commitment_projections'] == []

    diagnostics = result['candidate_filter']
    assert diagnostics['eligible_total'] == 0
    assert diagnostics['mid_split'] > 0
    assert diagnostics['filtered_total'] == diagnostics['mid_split']
    assert diagnostics['valid_pool_size'] == diagnostics['filtered_total']
    assert result['valid_pool_size'] == 0
    # No forbidden candidate is silently promoted into the session draft.
    assert result['sleep_draft'] is None
    assert session.sleep_draft is None
    assert session.observe()['sleep_and_gate']['has_sleep_plan'] is False
    assert session.landscape == landscape_before


def test_search_rejects_polish_variant_that_splits_or_swallows_commitment(
        base_fixture, monkeypatch):
    import app.planner.tools as tools_module

    commitment_start = '2026-06-01T23:30:00Z'
    commitment_end = '2026-06-02T06:30:00Z'
    forbidden_cases = [
        ('mid_split',
         '2026-06-01T23:45:00Z', '2026-06-02T06:15:00Z'),
        ('fully_covered',
         '2026-06-01T23:30:00Z', '2026-06-02T06:30:00Z'),
    ]
    for expected_status, polish_start, polish_end in forbidden_cases:
        session = _session(base_fixture)
        created = session.modify_commitment({
            'action': 'create', 'title': 'flexible night',
            'start_utc': commitment_start, 'end_utc': commitment_end,
            'timing': 'flexible', 'target_pct': 150,
        })
        assert created['ok'] is True
        draft = session.modify_sleep({
            'blocks': [{
                'start_utc': '2026-06-01T22:00:00Z',
                'end_utc': '2026-06-02T06:00:00Z',
                'role': 'main',
            }],
            'allow_shift': True, 'allow_resize': True,
        })
        assert draft['ok'] is True

        forged_plan = [(
            _rel_us(session, polish_start),
            _rel_us(session, polish_end),
        )]
        forged_blocks = ({
            'id': 'polish-sleep-1',
            'block_id': None,
            'start_utc': polish_start,
            'end_utc': polish_end,
            'role': 'main',
            'timezone': 'UTC',
        },)
        # The forged polish variant is physically gate-passing, so only the
        # flexible intrusion promotion gate can reject it.
        fresh = session.kernel.evaluate([dict(forged_blocks[0])])
        assert fresh.gate_passed is True

        def fake_refine(*args, **kwargs):
            return SimpleNamespace(
                status='improved',
                evaluations=2,
                improved=True,
                cliff_rejections=0,
                eq17_clips=0,
                initial_plan=tuple(
                    (int(start), int(end))
                    for start, end in kwargs.get('initial_plan', ())),
                best_plan=tuple(forged_plan),
                best_blocks=forged_blocks,
                # Non-EventSearchMetrics triggers authoritative recomputation.
                best_metrics=object(),
            )

        monkeypatch.setattr(
            tools_module, 'continuous_cooperative_refine', fake_refine)
        result = session.search({
            'max_evaluations': 60, 'refine_evaluations': 4})
        assert result['ok'] is True
        assert result['mode'] == 'warm'
        assert result['main'] is not None
        assert result['main']['source'] != 'continuous_polish'
        assert tuple(tuple(span) for span in result['main']['plan']) != \
            tuple(forged_plan)
        assert result['polish']['rejected_by_intrusion'] is True
        assert result['polish']['rejection_status'] == expected_status
        assert result['polish']['promoted'] is False
        diagnostics = result['candidate_filter']
        assert diagnostics['polish_rejected_total'] == 1
        assert diagnostics['polish_' + expected_status] == 1
        assert diagnostics['polish_' + next(
            status for status in ('mid_split', 'fully_covered')
            if status != expected_status)] == 0
        assert diagnostics['polish_' + expected_status] <= diagnostics[
            expected_status]
        main_projection = _flexible_projection(result['main'])
        assert main_projection['intrusion_status'] in ALLOWED_STATUSES


# ---------------------------------------------------------------------------
# Fixed vs flexible contrast: gate 0 overlap vs allowed single-side crop
# ---------------------------------------------------------------------------
def test_fixed_commitment_gate_zero_overlap_vs_flexible_single_side_crop(
        base_fixture):
    window_start = '2026-06-01T18:00:00Z'
    window_end = '2026-06-01T19:00:00Z'
    sleep_start = '2026-06-01T18:30:00Z'
    sleep_end = '2026-06-01T20:00:00Z'

    def setup(timing):
        session = _session(base_fixture)
        created = session.modify_commitment({
            'action': 'create', 'title': 'night block',
            'start_utc': window_start, 'end_utc': window_end,
            'timing': timing, 'target_pct': 150,
        })
        assert created['ok'] is True
        draft = session.modify_sleep({
            'blocks': [{
                'start_utc': sleep_start, 'end_utc': sleep_end,
                'role': 'main',
            }],
        })
        assert draft['ok'] is True
        return session, created['commitment_id']

    fixed_session, _ = setup('fixed')
    fixed_observed = fixed_session.observe()
    assert fixed_observed['schedule']['flexible_commitments'] == []
    assert len(fixed_observed['schedule']['fixed_commitments']) == 1
    assert fixed_observed['sleep_and_gate']['gate_passed'] is False
    assert 'fixed_commitment_overlap' in fixed_observed['sleep_and_gate'][
        'failure_codes']
    fixed_search = fixed_session.search({'max_evaluations': 60})
    assert fixed_search['ok'] is True
    assert fixed_search['main'] is not None
    assert fixed_search['candidate_filter']['mid_split'] == 0
    assert fixed_search['candidate_filter']['fully_covered'] == 0
    assert fixed_search['flexible_commitment_projections'] == []
    for block in fixed_search['main']['blocks']:
        assert not (
            block['start_utc'] < window_end
            and block['end_utc'] > window_start)
    assert fixed_session.observe()['sleep_and_gate']['gate_passed'] is True

    flexible_session, cid = setup('flexible')
    flexible_observed = flexible_session.observe()
    fixed_observed_flex = flexible_observed['schedule']['fixed_commitments']
    assert fixed_observed_flex == []
    projected = _flexible_observed(flexible_observed)
    assert projected['id'] == cid
    assert projected['timing'] == 'flexible'
    assert projected['intrusion_status'] == 'cropped_right'
    assert projected['effective_start_utc'] == window_start
    assert projected['effective_end_utc'] == sleep_start
    assert projected['remaining_minutes'] == pytest.approx(30.0)
    assert projected['cropped_minutes'] == pytest.approx(30.0)
    assert projected['timing'] == 'flexible'
    assert flexible_observed['sleep_and_gate']['gate_passed'] is True
    assert 'fixed_commitment_overlap' not in flexible_observed[
        'sleep_and_gate']['failure_codes']
    flexible_search = flexible_session.search({'max_evaluations': 60})
    assert flexible_search['ok'] is True
    assert flexible_search['main'] is not None
    main_projection = _flexible_projection(flexible_search['main'])
    assert main_projection['intrusion_status'] in ALLOWED_STATUSES
    assert main_projection['timing'] == 'flexible'
    observed_after = _flexible_observed(flexible_session.observe())
    assert observed_after['intrusion_status'] == main_projection[
        'intrusion_status']
    assert observed_after['effective_start_utc'] == main_projection[
        'effective_start_utc']
    assert observed_after['effective_end_utc'] == main_projection[
        'effective_end_utc']
    assert observed_after['timing'] == 'flexible'
