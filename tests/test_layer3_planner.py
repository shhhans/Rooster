"""Layer 3 deterministic Pareto planner contract tests (top-level seam only)."""
from datetime import datetime, timedelta, timezone
import math
from zoneinfo import ZoneInfo

import pytest

from app.planner import PlannerResult, plan_sleep_schedules as _plan_sleep_schedules
from app.planner.pipeline import PlannerExperimentConfig

UTC = timezone.utc
T0 = datetime(2027, 4, 6, 7, 0, tzinfo=UTC)

#: The behavioural contracts below target the explicitly archived ADR-0005
#: beam + legacy 4D comparison path; the production default is covered by the
#: default 3D integration test at the end of this module.
LEGACY_EXPERIMENT = PlannerExperimentConfig(search_backend='beam',
                                            policy_version='old_4d')


def _plan_legacy(timeline_snapshot, **kwargs):
    return _plan_sleep_schedules(timeline_snapshot,
                                 experiment=LEGACY_EXPERIMENT, **kwargs)


def iso(value):
    return value.isoformat().replace('+00:00', 'Z')


def make_snapshot(*, horizon, extra_events=()):
    """Synthetic habitual 23:00-07:00 sleeper with five nights of history."""
    events = [{
        'id': f'sleep-{i}', 'kind': 'sleep_actual',
        'source': 'synthetic_observation',
        'start_utc': iso(T0 - timedelta(hours=8 + 24 * i)),
        'end_utc': iso(T0 - timedelta(hours=24 * i)),
        'timezone': 'UTC',
    } for i in range(5)]
    events.append({
        'id': 'env-home', 'kind': 'environment', 'location': 'home',
        'timezone': 'UTC', 'availability': 'available', 'confirmed': True,
        'start_utc': iso(T0 - timedelta(days=6)),
        'end_utc': iso(T0 + timedelta(hours=horizon)),
    })
    events.extend(extra_events)
    return {
        'snapshot_id': 'planner-test-fixture', 'revision': 1,
        'now_utc': iso(T0),
        'horizon_end_utc': iso(T0 + timedelta(hours=horizon)),
        'profile': {
            'home_timezone': 'UTC', 'habit_bed_local': '23:00',
            'habit_wake_local': '07:00', 'sleep_need_hours': 8,
        },
        'initial_state': {}, 'events': events,
    }


def duty(event_id, start_hours, end_hours):
    return {'id': event_id, 'kind': 'duty',
            'start_utc': iso(T0 + timedelta(hours=start_hours)),
            'end_utc': iso(T0 + timedelta(hours=end_hours)),
            'timezone': 'UTC'}


def fixed_commitment(event_id, start_hours, end_hours):
    return {'id': event_id, 'kind': 'commitment', 'locked': True,
            'start_utc': iso(T0 + timedelta(hours=start_hours)),
            'end_utc': iso(T0 + timedelta(hours=end_hours)),
            'timezone': 'UTC'}


def make_travel_snapshot(*, horizon=72.0):
    """Multi-day New York sleeper with an environment shift to London."""
    travel_t0 = datetime(2027, 1, 14, 12, 0, tzinfo=UTC)  # 07:00 EST
    zone = ZoneInfo('America/New_York')
    events = []
    for index in range(5):
        end_local = datetime(2027, 1, 14, 7, 0, tzinfo=zone) - timedelta(days=index)
        start_local = end_local - timedelta(hours=8)
        events.append({
            'id': f'sleep-{index}', 'kind': 'sleep_actual',
            'source': 'synthetic_observation',
            'start_utc': iso(start_local), 'end_utc': iso(end_local),
            'timezone': 'America/New_York',
        })
    events.append({
        'id': 'env-home', 'kind': 'environment', 'location': 'home',
        'timezone': 'America/New_York', 'availability': 'available',
        'confirmed': True, 'start_utc': iso(travel_t0 - timedelta(days=6)),
        'end_utc': iso(travel_t0 + timedelta(hours=24)),
    })
    events.append({
        'id': 'env-travel', 'kind': 'environment', 'location': 'hotel',
        'timezone': 'Europe/London', 'availability': 'available',
        'confirmed': True, 'start_utc': iso(travel_t0 + timedelta(hours=24)),
        'end_utc': iso(travel_t0 + timedelta(hours=horizon)),
    })
    for day in range((int(horizon) + 23) // 24):
        duty_start = (datetime(2027, 1, 14, tzinfo=zone)
                      + timedelta(days=day)).replace(hour=9)
        duty_end = duty_start + timedelta(hours=8)
        if duty_start < travel_t0 + timedelta(hours=horizon):
            events.append({
                'id': f'duty-{day}', 'kind': 'duty',
                'start_utc': iso(duty_start), 'end_utc': iso(duty_end),
                'timezone': 'America/New_York',
            })
    snapshot = {
        'snapshot_id': 'planner-travel-fixture', 'revision': 1,
        'now_utc': iso(travel_t0),
        'horizon_end_utc': iso(travel_t0 + timedelta(hours=horizon)),
        'profile': {
            'home_timezone': 'America/New_York',
            'habit_bed_local': '23:00', 'habit_wake_local': '07:00',
            'sleep_need_hours': 8,
        },
        'initial_state': {}, 'events': events,
    }
    return snapshot, travel_t0


def parse_interval(item):
    start = datetime.fromisoformat(item['start_utc'].replace('Z', '+00:00'))
    end = datetime.fromisoformat(item['end_utc'].replace('Z', '+00:00'))
    return start, end


def overlaps(a, b):
    return max(a[0], b[0]) < min(a[1], b[1])


MODULE_HORIZON = 48.0
MODULE_EVENTS = (
    duty('duty-1', 2, 10),
    duty('duty-2', 26, 34),
    fixed_commitment('fixed-1', 12, 14),
)
MODULE_KWARGS = dict(beam_width=4, refine_top_k=2, max_evaluated_candidates=4)


@pytest.fixture(scope='module')
def scenario():
    return make_snapshot(horizon=MODULE_HORIZON, extra_events=MODULE_EVENTS)


@pytest.fixture(scope='module')
def solved(scenario):
    return _plan_legacy(
        scenario, reference_time_utc=iso(T0), horizon_hours=MODULE_HORIZON,
        **MODULE_KWARGS)


def _oriented(report):
    quality = report.waking_quality
    return (
        quality.w_eff,
        report.recovery_curve.reserve_score[-1],
        -report.circadian_alignment.mean_cpd_hours,
        -(quality.habit_deviation_hours + quality.flexible_commitment_overlap_hours),
    )


def _dominates(a, b):
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def _signature(candidate):
    return tuple((block['start_utc'], block['end_utc']) for block in candidate.blocks)


# ---------------------------------------------------------------------------
# 1. Validity gate and zero intrusion into Duty / fixed Commitments
# ---------------------------------------------------------------------------

def test_every_returned_candidate_passes_validity_gate(scenario, solved):
    assert isinstance(solved, PlannerResult)
    assert solved.candidates
    assert solved.stats.valid_candidates >= len(solved.candidates)
    assert solved.stats.invalid_candidates == 0
    # Stage 2 actually proposed and retained deterministic local improvements.
    assert solved.stats.refinement_proposals > 0
    assert solved.stats.refinement_accepted > 0

    hard_spans = [parse_interval(event) for event in scenario['events']
                  if event['kind'] in ('duty', 'flight', 'commute')
                  or (event['kind'] == 'commitment' and event.get('locked', True))]
    horizon_start = T0
    horizon_end = T0 + timedelta(hours=MODULE_HORIZON)
    for candidate in solved.candidates:
        assert candidate.report.validity_gate.passed is True
        assert candidate.report.validity_gate.criteria['hard_constraints'] is True
        assert candidate.report.validity_gate.failure_reasons == []
        spans = [parse_interval(block) for block in candidate.blocks]
        for span, block in zip(spans, candidate.blocks):
            assert block['role'] == 'main'
            assert horizon_start <= span[0] < span[1] <= horizon_end
            for hard in hard_spans:
                assert not overlaps(span, hard)
        for index, first in enumerate(spans):
            for second in spans[index + 1:]:
                assert not overlaps(first, second)


# ---------------------------------------------------------------------------
# 2. Strict 4D Pareto frontier, Utopia Knee Point and named policy picks
# ---------------------------------------------------------------------------

def test_commute_is_hard_non_sleepable_for_planner():
    commute = {'id': 'commute-block', 'kind': 'commute',
               'start_utc': iso(T0 + timedelta(hours=12)),
               'end_utc': iso(T0 + timedelta(hours=14)),
               'timezone': 'UTC'}
    snapshot = make_snapshot(horizon=24.0,
                             extra_events=(duty('duty-1', 2, 10), commute))
    result = _plan_legacy(
        snapshot, reference_time_utc=iso(T0), horizon_hours=24.0,
        beam_width=2, refine_top_k=1, refine_rounds=0,
        max_evaluated_candidates=2)
    assert result.candidates
    commute_span = parse_interval(commute)
    for candidate in result.candidates:
        assert candidate.report.validity_gate.passed is True
        for block in candidate.blocks:
            assert not overlaps(parse_interval(block), commute_span)


def test_frontier_is_strictly_nondominated_and_matches_manual_policy_picks(solved):
    candidates = solved.candidates
    assert len(candidates) >= 2
    vectors = [_oriented(candidate.report) for candidate in candidates]
    for candidate, vector in zip(candidates, vectors):
        assert candidate.metrics.objective_vector == pytest.approx(vector, abs=1e-12)
    for i, a in enumerate(vectors):
        for j, b in enumerate(vectors):
            if i != j:
                assert not _dominates(a, b)
                assert not _dominates(b, a)

    lower = [min(vector[d] for vector in vectors) for d in range(4)]
    upper = [max(vector[d] for vector in vectors) for d in range(4)]
    manual_normalized = [
        tuple(1.0 if upper[d] <= lower[d] else (vector[d] - lower[d]) / (upper[d] - lower[d])
              for d in range(4))
        for vector in vectors
    ]
    manual_distances = [
        math.sqrt(sum((1.0 - value) ** 2 for value in row))
        for row in manual_normalized
    ]
    signatures = [_signature(candidate) for candidate in candidates]

    for candidate, row, distance in zip(candidates, manual_normalized, manual_distances):
        assert candidate.normalized_metrics == pytest.approx(row, abs=1e-12)
        assert candidate.utopia_distance == pytest.approx(distance, abs=1e-12)

    expected_balanced = min(range(len(candidates)), key=lambda index: (
        manual_distances[index],
    ) + tuple(-value for value in vectors[index]) + (signatures[index],))
    assert solved.balanced is candidates[expected_balanced]
    assert solved.balanced.utopia_distance == pytest.approx(
        manual_distances[expected_balanced], abs=1e-12)

    for attribute, dimension in (
            ('waking_first', 0), ('recovery_first', 1), ('habit_aligned', 3)):
        pick = getattr(solved, attribute)
        assert pick is not None
        expected_index = min(range(len(candidates)), key=lambda index: (
            -vectors[index][dimension],
        ) + tuple(-vectors[index][d] for d in range(4) if d != dimension)
            + (signatures[index],))
        assert pick is candidates[expected_index]
        assert pick.objective_vector[dimension] == pytest.approx(
            max(vector[dimension] for vector in vectors), abs=1e-12)
    assert solved.policy_picks.balanced is solved.balanced
    assert solved.frontier == solved.candidates


# ---------------------------------------------------------------------------
# 3. Determinism: identical inputs produce bit-identical schedules and picks
# ---------------------------------------------------------------------------

def test_identical_inputs_produce_identical_plans_and_picks(scenario, solved):
    second = _plan_legacy(
        scenario, reference_time_utc=iso(T0), horizon_hours=MODULE_HORIZON,
        **MODULE_KWARGS)
    assert second.stats == solved.stats
    assert [candidate.blocks for candidate in second.candidates] == [
        candidate.blocks for candidate in solved.candidates]
    assert [candidate.metrics for candidate in second.candidates] == [
        candidate.metrics for candidate in solved.candidates]
    assert [candidate.normalized_metrics for candidate in second.candidates] == [
        candidate.normalized_metrics for candidate in solved.candidates]
    assert [candidate.report.to_dict() for candidate in second.candidates] == [
        candidate.report.to_dict() for candidate in solved.candidates]
    for attribute in ('balanced', 'waking_first', 'recovery_first', 'habit_aligned'):
        assert _signature(getattr(second, attribute)) == _signature(getattr(solved, attribute))


# ---------------------------------------------------------------------------
# 4. Degenerate and empty frontier boundaries
# ---------------------------------------------------------------------------

def test_single_point_frontier_normalizes_degenerate_dimensions_to_one():
    snapshot = make_snapshot(horizon=24.0, extra_events=(duty('duty-1', 2, 10),))
    result = _plan_legacy(
        snapshot, reference_time_utc=iso(T0), horizon_hours=24.0,
        beam_width=1, refine_top_k=1, refine_rounds=0, max_evaluated_candidates=1)
    assert len(result.candidates) == 1
    candidate = result.candidates[0]
    assert candidate.report.validity_gate.passed is True
    assert candidate.normalized_metrics == (1.0, 1.0, 1.0, 1.0)
    assert candidate.utopia_distance == 0.0
    assert result.balanced is candidate
    assert result.waking_first is candidate
    assert result.recovery_first is candidate
    assert result.habit_aligned is candidate


def test_infeasible_input_returns_clear_empty_frontier():
    snapshot = make_snapshot(horizon=24.0, extra_events=(duty('duty-all-day', 0, 24),))
    result = _plan_legacy(
        snapshot, reference_time_utc=iso(T0), horizon_hours=24.0)
    assert result.stats.free_window_count == 0
    assert result.stats.evaluated_candidates == 0
    assert result.candidates == ()
    assert result.frontier == ()
    assert result.balanced is None
    assert result.waking_first is None
    assert result.recovery_first is None
    assert result.habit_aligned is None
    assert result.policy_picks.balanced is None


# ---------------------------------------------------------------------------
# 5. Action-space reachability: solver can produce a legitimate shifted main sleep
# ---------------------------------------------------------------------------

def test_solver_reaches_legitimate_shifted_main_sleep():
    # Duty 09:00-17:00 and a pre-dawn duty next day 05:00-07:00 force the main
    # sleep opportunity into the earlier 17:00-05:00 free window.
    snapshot = make_snapshot(
        horizon=24.0,
        extra_events=(duty('duty-day', 2, 10), duty('duty-pre-dawn', 22, 24)))
    result = _plan_legacy(
        snapshot, reference_time_utc=iso(T0), horizon_hours=24.0,
        beam_width=2, refine_top_k=2, max_evaluated_candidates=4)
    assert result.candidates
    habitual_bed = T0 + timedelta(hours=16)       # 23:00 UTC
    shifted_window_end = T0 + timedelta(hours=22)  # 05:00 UTC next duty
    shifted = []
    for candidate in result.candidates:
        assert candidate.report.validity_gate.passed is True
        for block in candidate.blocks:
            start, end = parse_interval(block)
            assert T0 + timedelta(hours=10) <= start < end <= shifted_window_end
            if start < habitual_bed:
                shifted.append(block)
    assert shifted, 'solver should generate at least one shifted main-sleep block'
    for block in shifted:
        start, end = parse_interval(block)
        # Behavior: the main sleep is materially earlier than the 23:00 habit
        # and still finishes before the pre-dawn duty; exact clock times are
        # free to improve as the solver changes.
        assert start <= habitual_bed - timedelta(hours=1)
        assert end <= shifted_window_end


def test_refine_top_k_zero_keeps_deduplicated_stage1_terminals(scenario):
    result = _plan_legacy(
        scenario, reference_time_utc=iso(T0), horizon_hours=MODULE_HORIZON,
        beam_width=4, refine_top_k=0, refine_rounds=2,
        max_evaluated_candidates=4)
    assert result.stats.stage1_terminal_count > 0
    assert result.stats.refinement_proposals == 0
    assert result.stats.refinement_accepted == 0
    assert result.stats.evaluated_candidates > 0
    assert result.stats.invalid_candidates == 0
    assert result.candidates
    assert all(candidate.report.validity_gate.passed is True
               for candidate in result.candidates)
    assert all(candidate.source == 'stage1' for candidate in result.candidates)
    assert result.balanced is not None
    assert result.waking_first is not None
    assert result.recovery_first is not None
    assert result.habit_aligned is not None


# ---------------------------------------------------------------------------
# 6. Multi-day transmeridian phase trajectory alignment
# ---------------------------------------------------------------------------

def test_multiday_transmeridian_candidates_pass_phase_aligned_validation():
    horizon = 72.0
    snapshot, travel_t0 = make_travel_snapshot(horizon=horizon)
    result = _plan_legacy(
        snapshot, reference_time_utc=iso(travel_t0), horizon_hours=horizon,
        beam_width=3, refine_top_k=2, refine_rounds=1,
        max_evaluated_candidates=4)
    assert result.stats.evaluated_candidates >= 3
    assert result.stats.valid_candidates == result.stats.evaluated_candidates
    assert result.stats.invalid_candidates == 0
    assert result.candidates
    # Multi-day plans carry several main-sleep blocks across the timezone shift.
    assert max(len(candidate.blocks) for candidate in result.candidates) >= 3
    for candidate in result.candidates:
        assert candidate.report.validity_gate.passed is True
        diagnostics = candidate.report.per_block_diagnostics
        assert len(diagnostics) == len(candidate.blocks)
        assert all(block.passed and block.track == 'main_sleep'
                   for block in diagnostics)


# ---------------------------------------------------------------------------
# 7. Joint chronological Strategic Nap (<= 40 min) branching
# ---------------------------------------------------------------------------

NAP_T0 = datetime(2027, 4, 6, 0, 0, tzinfo=UTC)
NAP_HORIZON = 36.0
NAP_SOLVE_KWARGS = dict(beam_width=4, refine_top_k=2, refine_rounds=2,
                        max_evaluated_candidates=8)


def _nap_snapshot(*, duties):
    """Overnight-awake History ending 17 h before t0 plus given Duties."""
    events = []
    for index in range(4):
        events.append({
            'id': f'nap-sleep-{index}', 'kind': 'sleep_actual',
            'source': 'synthetic_observation',
            'start_utc': iso(datetime(2027, 4, 4 - index, 23, 0, tzinfo=UTC)),
            'end_utc': iso(datetime(2027, 4, 5 - index, 7, 0, tzinfo=UTC)),
            'timezone': 'UTC',
        })
    events.append({
        'id': 'nap-wake', 'kind': 'wake_actual',
        'source': 'synthetic_observation',
        'start_utc': iso(datetime(2027, 4, 5, 7, 0, tzinfo=UTC)),
        'end_utc': iso(NAP_T0), 'timezone': 'UTC',
    })
    events.append({
        'id': 'nap-env-home', 'kind': 'environment', 'location': 'home',
        'timezone': 'UTC', 'availability': 'available', 'confirmed': True,
        'start_utc': iso(NAP_T0 - timedelta(days=6)),
        'end_utc': iso(NAP_T0 + timedelta(hours=NAP_HORIZON)),
    })
    events.extend(duties)
    return {
        'snapshot_id': 'planner-strategic-nap-fixture', 'revision': 1,
        'now_utc': iso(NAP_T0),
        'horizon_end_utc': iso(NAP_T0 + timedelta(hours=NAP_HORIZON)),
        'profile': {
            'home_timezone': 'UTC', 'habit_bed_local': '23:00',
            'habit_wake_local': '07:00', 'sleep_need_hours': 8,
        },
        'initial_state': {}, 'events': events,
    }


def _nap_duty(event_id, start_minutes, end_minutes):
    return {
        'id': event_id, 'kind': 'duty',
        'start_utc': iso(NAP_T0 + timedelta(minutes=start_minutes)),
        'end_utc': iso(NAP_T0 + timedelta(minutes=end_minutes)),
        'timezone': 'UTC',
    }


@pytest.fixture(scope='module')
def pre_duty_nap_scenario():
    # Awake since 07:00 the previous day; early 07:00 Duty and next-day Duty.
    return _nap_snapshot(duties=(
        _nap_duty('nap-duty-early', 7 * 60, 12 * 60),
        _nap_duty('nap-duty-next', 31 * 60, 36 * 60),
    ))


@pytest.fixture(scope='module')
def pre_duty_nap_solved(pre_duty_nap_scenario):
    return _plan_legacy(
        pre_duty_nap_scenario, reference_time_utc=iso(NAP_T0),
        horizon_hours=NAP_HORIZON, **NAP_SOLVE_KWARGS)


@pytest.fixture(scope='module')
def tight_gap_nap_scenario():
    # Overnight Duty ends 08:00, next Duty starts 08:50: a 50 min gap with a
    # 0 min single-track post-wake sleep buffer.
    return _nap_snapshot(duties=(
        _nap_duty('nap-duty-night', 0, 8 * 60),
        _nap_duty('nap-duty-follow', 8 * 60 + 50, 14 * 60),
    ))


@pytest.fixture(scope='module')
def tight_gap_nap_solved(tight_gap_nap_scenario):
    return _plan_legacy(
        tight_gap_nap_scenario, reference_time_utc=iso(NAP_T0),
        horizon_hours=NAP_HORIZON, **NAP_SOLVE_KWARGS)


def _assert_strategic_nap_contract(scenario, result):
    hard_spans = [parse_interval(event) for event in scenario['events']
                  if event['kind'] in ('duty', 'flight', 'commute')
                  or (event['kind'] == 'commitment'
                      and event.get('locked', True))]
    t0 = datetime.fromisoformat(scenario['now_utc'].replace('Z', '+00:00'))
    horizon_end = datetime.fromisoformat(
        scenario['horizon_end_utc'].replace('Z', '+00:00'))
    nap_count = 0
    for candidate in result.candidates:
        assert candidate.report.validity_gate.passed is True
        assert candidate.report.validity_gate.criteria['hard_constraints'] is True
        assert candidate.report.validity_gate.criteria['nap_inertia_buffer'] is True
        assert candidate.report.validity_gate.failure_reasons == []
        diagnostics = {diag.block_id: diag
                       for diag in candidate.report.per_block_diagnostics}
        spans = [parse_interval(block) for block in candidate.blocks]
        nap_since_main = 0
        for block, span in zip(candidate.blocks, spans):
            start, end = span
            assert t0 <= start < end <= horizon_end
            for hard in hard_spans:
                assert not overlaps(span, hard)
            if block['role'] == 'strategic_nap':
                nap_count += 1
                nap_since_main += 1
                assert nap_since_main <= 1
                duration_minutes = (end - start).total_seconds() / 60.0
                assert 30.0 <= duration_minutes <= 40.0
                diag = diagnostics[block['id']]
                assert diag.track == 'strategic_nap'
                assert diag.sol_minutes <= 30.0
                assert diag.passed is True
            elif block['role'] == 'main':
                nap_since_main = 0
            else:
                raise AssertionError(f"unexpected block role {block['role']!r}")
        for index, first in enumerate(spans):
            for second in spans[index + 1:]:
                assert not overlaps(first, second)
    return nap_count


def _has_nap_before_main(candidate):
    seen_nap = False
    for block in sorted(candidate.blocks, key=lambda item: item['start_utc']):
        if block['role'] == 'strategic_nap':
            seen_nap = True
        elif block['role'] == 'main' and seen_nap:
            return True
    return False


def test_strategic_nap_branches_reach_valid_nap_and_subsequent_main_sleep(
        pre_duty_nap_scenario, pre_duty_nap_solved):
    result = pre_duty_nap_solved
    assert result.stats.invalid_candidates == 0
    assert _assert_strategic_nap_contract(pre_duty_nap_scenario, result) > 0
    nap_candidates = [
        candidate for candidate in result.candidates
        if any(block['role'] == 'strategic_nap' for block in candidate.blocks)
    ]
    assert nap_candidates
    assert any(_has_nap_before_main(candidate) for candidate in nap_candidates)
    # The downstream main sleep is evaluated from the true post-nap state and
    # still passes the authoritative Layer 2 Validity gate.
    for candidate in nap_candidates:
        assert candidate.report.validity_gate.passed is True
        main_diagnostics = [
            diag for diag in candidate.report.per_block_diagnostics
            if diag.track == 'main_sleep'
        ]
        assert main_diagnostics
        assert all(diag.passed for diag in main_diagnostics)


def test_tight_inter_duty_gap_nap_respects_zero_buffer_and_anti_fragmentation(
        tight_gap_nap_scenario, tight_gap_nap_solved):
    result = tight_gap_nap_solved
    assert result.stats.invalid_candidates == 0
    assert _assert_strategic_nap_contract(tight_gap_nap_scenario, result) > 0
    gap_span = (NAP_T0 + timedelta(hours=8),
                NAP_T0 + timedelta(hours=8, minutes=50))
    tight_gap_naps = [
        block for candidate in result.candidates for block in candidate.blocks
        if block['role'] == 'strategic_nap'
        and gap_span[0] <= parse_interval(block)[0] < parse_interval(block)[1]
        <= gap_span[1]
    ]
    assert tight_gap_naps
    for block in tight_gap_naps:
        end = parse_interval(block)[1]
        assert end <= gap_span[1]


def _short_sleep_snapshot(*, t0, history_end, sleep_hours, duties):
    """Finite-history snapshot with chronically short sleep for phase probes."""
    horizon = 24.0
    events = []
    for index in range(5):
        end = history_end - timedelta(days=index)
        start = end - timedelta(hours=sleep_hours)
        events.append({
            'id': f'short-sleep-{index}', 'kind': 'sleep_actual',
            'source': 'synthetic_observation',
            'start_utc': iso(start), 'end_utc': iso(end), 'timezone': 'UTC',
        })
    if history_end < t0:
        events.append({
            'id': 'short-wake', 'kind': 'wake_actual',
            'source': 'synthetic_observation',
            'start_utc': iso(history_end), 'end_utc': iso(t0),
            'timezone': 'UTC',
        })
    events.append({
        'id': 'short-env-home', 'kind': 'environment', 'location': 'home',
        'timezone': 'UTC', 'availability': 'available', 'confirmed': True,
        'start_utc': iso(t0 - timedelta(days=6)),
        'end_utc': iso(t0 + timedelta(hours=horizon)),
    })
    events.extend(duties)
    return {
        'snapshot_id': 'planner-short-sleep-fixture', 'revision': 1,
        'now_utc': iso(t0),
        'horizon_end_utc': iso(t0 + timedelta(hours=horizon)),
        'profile': {
            'home_timezone': 'UTC', 'habit_bed_local': '23:00',
            'habit_wake_local': '07:00', 'sleep_need_hours': 8,
        },
        'initial_state': {}, 'events': events,
    }


@pytest.fixture(scope='module')
def observed_wake_before_ref_solved():
    # Observed wake at 07:00 the previous day (17 h before t0), early 06:00
    # Duty with only a 6 h pre-Duty window: onsets before 06:00 are < 6 h
    # from t0 but > 22 h from the observed wake boundary.
    snapshot = _short_sleep_snapshot(
        t0=NAP_T0, history_end=NAP_T0 - timedelta(hours=17),
        sleep_hours=4.0,
        duties=(_nap_duty('short-duty-early', 6 * 60, 10 * 60),))
    return snapshot, _plan_legacy(
        snapshot, reference_time_utc=iso(NAP_T0), horizon_hours=24.0,
        **NAP_SOLVE_KWARGS)


def test_observed_wake_before_reference_unlocks_pre_duty_nap(
        observed_wake_before_ref_solved):
    snapshot, result = observed_wake_before_ref_solved
    assert result.stats.invalid_candidates == 0
    assert _assert_strategic_nap_contract(snapshot, result) > 0
    duty_start = NAP_T0 + timedelta(hours=6)
    pre_duty_naps = [
        block for candidate in result.candidates for block in candidate.blocks
        if block['role'] == 'strategic_nap'
        and NAP_T0 <= parse_interval(block)[0] < parse_interval(block)[1]
        <= duty_start
    ]
    assert pre_duty_naps


@pytest.fixture(scope='module')
def short_wake_tight_gap_solved():
    # Sleep ends exactly at t0, so only 4 h of continuous wakefulness at the
    # 04:00-04:50 tight gap (0 min sleep buffer).
    t0 = NAP_T0
    snapshot = _short_sleep_snapshot(
        t0=t0, history_end=t0, sleep_hours=4.0,
        duties=(
            {'id': 'short-duty-night', 'kind': 'duty',
             'start_utc': iso(t0), 'end_utc': iso(t0 + timedelta(hours=4)),
             'timezone': 'UTC'},
            {'id': 'short-duty-follow', 'kind': 'duty',
             'start_utc': iso(t0 + timedelta(hours=4, minutes=50)),
             'end_utc': iso(t0 + timedelta(hours=8, minutes=50)),
             'timezone': 'UTC'},
        ))
    return snapshot, _plan_legacy(
        snapshot, reference_time_utc=iso(t0), horizon_hours=24.0,
        **NAP_SOLVE_KWARGS)


def test_tight_gap_nap_has_no_six_hour_wake_precondition(
        short_wake_tight_gap_solved):
    snapshot, result = short_wake_tight_gap_solved
    assert result.stats.invalid_candidates == 0
    assert _assert_strategic_nap_contract(snapshot, result) > 0
    gap_start = NAP_T0 + timedelta(hours=4)
    gap_end = NAP_T0 + timedelta(hours=4, minutes=50)
    gap_naps = [
        block for candidate in result.candidates for block in candidate.blocks
        if block['role'] == 'strategic_nap'
        and gap_start <= parse_interval(block)[0] < parse_interval(block)[1]
        <= gap_end
    ]
    assert gap_naps


@pytest.fixture(scope='module')
def long_tight_gap_solved():
    # 90 min inter-Duty gap (12:00-13:30) that cannot host a main-sleep
    # placement at this state, but can host a 30-40 min nap (0 min buffer).
    t0 = NAP_T0 + timedelta(hours=7)
    snapshot = _short_sleep_snapshot(
        t0=t0, history_end=t0, sleep_hours=4.0,
        duties=(
            _nap_duty('long-gap-duty-1', 9 * 60, 12 * 60),
            _nap_duty('long-gap-duty-2', 13 * 60 + 30, 16 * 60 + 30),
        ))
    return snapshot, _plan_legacy(
        snapshot, reference_time_utc=iso(t0), horizon_hours=24.0,
        **NAP_SOLVE_KWARGS)


def test_tight_gap_beyond_sixty_minutes_triggers_nap_when_main_sleep_infeasible(
        long_tight_gap_solved):
    snapshot, result = long_tight_gap_solved
    assert result.stats.invalid_candidates == 0
    assert _assert_strategic_nap_contract(snapshot, result) > 0
    gap_start = NAP_T0 + timedelta(hours=12)
    gap_end = NAP_T0 + timedelta(hours=13, minutes=30)
    assert (gap_end - gap_start).total_seconds() / 60.0 == 90.0
    gap_naps = [
        block for candidate in result.candidates for block in candidate.blocks
        if block['role'] == 'strategic_nap'
        and gap_start <= parse_interval(block)[0] < parse_interval(block)[1]
        <= gap_end
    ]
    assert gap_naps


# ---------------------------------------------------------------------------
# 8. Production default: enhanced event_search + explicit 3D frontier
# ---------------------------------------------------------------------------
def test_default_solver_is_enhanced_event_search_with_3d_lifestyle_picks(scenario):
    from app.planner.pipeline import DEFAULT_EVENT_SEARCH_CONFIG
    assert DEFAULT_EVENT_SEARCH_CONFIG.max_evaluations == 240
    assert DEFAULT_EVENT_SEARCH_CONFIG.window_anchored_seeds is True
    assert DEFAULT_EVENT_SEARCH_CONFIG.window_reanchor_moves is True
    assert DEFAULT_EVENT_SEARCH_CONFIG.clip_to_spontaneous is True
    assert DEFAULT_EVENT_SEARCH_CONFIG.max_proposals_per_parent == 20
    assert PlannerExperimentConfig().search_backend == 'event_search'
    assert PlannerExperimentConfig().policy_version == 'new_3d'

    result = _plan_sleep_schedules(
        scenario, reference_time_utc=iso(T0), horizon_hours=MODULE_HORIZON,
        max_evaluated_candidates=4)
    assert result.metadata['search_backend'] == 'event_search'
    assert result.metadata['event_search_max_evaluations'] == 240
    assert result.metadata['event_search_switches'] == {
        'window_anchored_seeds': True,
        'window_reanchor_moves': True,
        'max_proposals_per_parent': 20,
        'clip_to_spontaneous': True,
    }
    assert result.metadata['policy_version'] == 'astra_3d'
    assert result.metadata['policy_selection'] == '3d_minmax_utopia_knee'
    assert result.more_daytime is not None
    assert result.less_fatigue is not None
    assert result.reserve_first is not None
    assert result.balanced is not None
    assert result.waking_first is None
    assert result.recovery_first is None
    assert result.habit_aligned is None
    assert result.candidates
    for candidate in result.candidates:
        assert candidate.report.validity_gate.passed is True
        assert len(candidate.normalized_metrics) == 3
        assert 0.0 <= candidate.utopia_distance <= math.sqrt(3.0)
    vectors = [
        (candidate.metrics.off_duty_waking_quality,
         -candidate.metrics.supra_exceedance_hours,
         candidate.metrics.reserve_score)
        for candidate in result.candidates]
    for index, first in enumerate(vectors):
        for other_index, second in enumerate(vectors):
            if index != other_index:
                assert not (all(a >= b for a, b in zip(first, second))
                            and any(a > b for a, b in zip(first, second)))
