"""Stage B2 tests: warm-start seeds, bounded repair, budgets and polish.

Uses only the committed in-memory scenario fixtures and the pure-numeric
``FastKernel`` (no DB, no network, no RNG). Covers the Astra phase-2 release
gates: delay relocation and stale-snapshot rejection, zero overreach on pinned
and unauthorized split/delete/role edits, recovery within explicit authority,
distinct infeasible / budget-exhausted outcomes, reserved budgets immune to
duplicate/invalid seeds, fast-kernel / authoritative ranking alignment, and
fixed-topology deterministic cooperative refinement with cliff guardrails.
"""
from copy import deepcopy
from dataclasses import FrozenInstanceError
from datetime import timedelta
import inspect

import pytest

from app.contracts.time import dt, stamp
from app.evaluation import evaluate_sleep_plan, simulate_instinctive_schedule
from app.planner.event_search import (
    EventSearchConfig,
    run_event_search,
)
from app.planner.fast_kernel import FastKernel
from app.planner.landscape import Band, SchedulingLandscape
from app.planner.warm_start import (
    BUDGET_REFLOW_ORDER,
    CooperativeRefinementConfig,
    WARM_START_STATUSES,
    WarmStartBlock,
    WarmStartSeed,
    authorized_transition_violations,
    continuous_cooperative_refine,
    diagnose_warm_start_seed,
    preference_weighted_waking_hours,
    relocate_warm_start_seed,
    repair_warm_start_seed,
    run_warm_start_search,
    warm_blocks_from_dicts,
)
from tests.helpers.scenario_fixtures import (
    STEADY_DAY,
    load_scenario_fixture,
    planner_view,
)


HOUR_US = 3_600_000_000
MINUTE_US = 60_000_000
ALIGNMENT_ATOL = 1e-6


@pytest.fixture(scope='module')
def steady():
    fixture = load_scenario_fixture(STEADY_DAY)
    snapshot = planner_view(fixture)
    t0 = dt(snapshot['now_utc'])
    horizon = float(fixture['horizon_hours'])
    kernel = FastKernel(
        deepcopy(snapshot), reference_time_utc=stamp(t0),
        horizon_hours=horizon, enable_sleep_inertia=True)
    instinctive = simulate_instinctive_schedule(
        deepcopy(snapshot), reference_time_utc=stamp(t0),
        horizon_hours=horizon)
    blocks = warm_blocks_from_dicts(
        [dict(block) for block in instinctive.sleep_blocks])
    seed = WarmStartSeed(
        seed_id='steady-baseline', source='user_accepted',
        snapshot_id=snapshot['snapshot_id'], blocks=blocks)
    plan = tuple(
        (int(round((dt(block.start_utc) - t0).total_seconds() * 1_000_000)),
         int(round((dt(block.end_utc) - t0).total_seconds() * 1_000_000)))
        for block in blocks)
    return {
        'fixture': fixture, 'snapshot': snapshot, 't0': t0,
        'horizon': horizon, 'kernel': kernel, 'blocks': blocks,
        'seed': seed, 'plan': plan,
    }


def _eq17_seed(steady):
    first = steady['blocks'][0]
    extended = WarmStartBlock(
        start_utc=first.start_utc,
        end_utc=stamp(dt(first.end_utc) + timedelta(hours=1)),
        role=first.role)
    return WarmStartSeed(
        seed_id='eq17', source='user_accepted',
        snapshot_id=steady['snapshot']['snapshot_id'],
        blocks=(extended, steady['blocks'][1]),
        allow_resize=True)


def _conflict_block(steady):
    t0 = steady['t0']
    return WarmStartBlock(
        start_utc=stamp(t0 + timedelta(hours=2)),
        end_utc=stamp(t0 + timedelta(hours=6)),
        role='main')


def test_warm_start_seed_contract_is_frozen_conservative_and_validated(steady):
    seed = steady['seed']
    assert seed.source == 'user_accepted'
    assert isinstance(seed.blocks, tuple)
    assert isinstance(seed.pinned_block_indices, tuple)
    assert seed.authority == {
        'allow_shift': False, 'allow_resize': False, 'allow_split': False,
        'allow_delete': False, 'allow_role_change': False,
    }
    with pytest.raises(FrozenInstanceError):
        seed.allow_shift = True  # type: ignore[misc]
    with pytest.raises(ValueError):
        WarmStartSeed('x', 'evil', seed.snapshot_id, seed.blocks)
    with pytest.raises(ValueError):
        WarmStartSeed('x', 'model_draft', seed.snapshot_id, list(seed.blocks))
    with pytest.raises(ValueError):
        WarmStartSeed('x', 'model_draft', seed.snapshot_id, seed.blocks,
                      pinned_block_indices=(99,))
    with pytest.raises(ValueError):
        WarmStartSeed('x', 'model_draft', seed.snapshot_id, seed.blocks,
                      allow_shift=1)
    with pytest.raises(ValueError):
        WarmStartSeed('x', 'model_draft', seed.snapshot_id, seed.blocks,
                      min_continuous_main_minutes=0)
    with pytest.raises(ValueError):
        WarmStartBlock('2026-06-01T10:00:00Z', '2026-06-01T09:00:00Z')
    with pytest.raises(ValueError):
        WarmStartBlock('2026-06-01T10:00:00Z', '2026-06-01T11:00:00Z',
                       role='invalid')
    # Model drafts remain distinct provenance, pins canonicalized.
    draft = WarmStartSeed(
        'draft', 'model_draft', seed.snapshot_id, seed.blocks,
        pinned_block_indices=(1,))
    assert draft.source == 'model_draft'
    assert draft.pinned_block_indices == (1,)
    # Role canonicalization on legacy block dicts.
    legacy = warm_blocks_from_dicts([
        {'start_utc': '2026-06-01T10:00:00Z',
         'end_utc': '2026-06-01T10:30:00Z', 'role': 'strategic_nap'}])
    assert legacy[0].role == 'nap'


def test_relocation_rebuilds_relative_time_clips_executed_and_replays_history(steady):
    snapshot = steady['snapshot']
    t0 = steady['t0']
    seed = steady['seed']
    new_t0 = t0 + timedelta(hours=15)
    new_snapshot = deepcopy(snapshot)
    new_snapshot['snapshot_id'] = 'snapshot-after-delay'
    new_snapshot['now_utc'] = stamp(new_t0)
    new_snapshot['horizon_end_utc'] = stamp(new_t0 + timedelta(hours=steady['horizon']))
    # Fresh factual conflict that did not exist in the old snapshot.
    new_snapshot['events'].append({
        'id': 'new-duty-conflict', 'kind': 'duty',
        'start_utc': stamp(t0 + timedelta(hours=16)),
        'end_utc': stamp(t0 + timedelta(hours=18)),
        'timezone': 'UTC',
    })
    new_kernel = FastKernel(
        deepcopy(new_snapshot), reference_time_utc=stamp(new_t0),
        horizon_hours=steady['horizon'], enable_sleep_inertia=True)
    assert repair_warm_start_seed(steady['kernel'], seed, budget=3).status \
        == 'accepted_as_is'
    assert repair_warm_start_seed(new_kernel, seed, budget=3).status \
        == 'stale_snapshot'

    relocated = relocate_warm_start_seed(seed, new_kernel)
    assert relocated.source_snapshot_id == snapshot['snapshot_id']
    assert relocated.target_snapshot_id == 'snapshot-after-delay'
    assert relocated.seed.snapshot_id == 'snapshot-after-delay'
    assert relocated.executed_us > 0
    assert relocated.clipped_block_indices == (0,)
    # Relative times are rebuilt from the absolute blocks and new t0.
    old_plan = steady['plan']
    assert relocated.relative_plan != old_plan
    assert relocated.relative_plan[0][0] == 0
    assert relocated.relative_plan[0][1] == old_plan[0][1] - 15 * HOUR_US
    assert relocated.relative_plan[1] == (
        old_plan[1][0] - 15 * HOUR_US,
        old_plan[1][1] - 15 * HOUR_US)
    # Old gate outcome is not reused: fresh duty conflict requires repair.
    diagnosis = diagnose_warm_start_seed(relocated.seed, new_kernel)
    assert diagnosis.snapshot_matches is True
    assert any('new-duty-conflict' in item for item in diagnosis.conflicts)
    result = repair_warm_start_seed(new_kernel, relocated.seed, budget=5)
    assert result.status == 'requires_confirmation'
    assert result.recommended_plan is None
    assert 'duty_overlap' in result.attempts[0].failure_codes \
        or result.evaluations == 0


def test_stale_snapshot_rejected_without_evaluation(steady):
    stale = WarmStartSeed(
        seed_id='old', source='user_accepted', snapshot_id='old-snapshot',
        blocks=steady['blocks'], allow_shift=True, allow_resize=True)
    result = repair_warm_start_seed(steady['kernel'], stale, budget=10)
    assert result.status == 'stale_snapshot'
    assert result.evaluations == 0
    assert result.recommended_plan is None
    assert result.diagnosis.snapshot_matches is False


def test_pinned_lock_is_never_moved_and_requires_confirmation(steady):
    conflict = _conflict_block(steady)
    seed = WarmStartSeed(
        'pinned-conflict', 'user_accepted',
        steady['snapshot']['snapshot_id'], (conflict,),
        pinned_block_indices=(0,), allow_shift=True, allow_resize=True,
        allow_split=True, allow_delete=True, allow_role_change=True)
    diagnosis = diagnose_warm_start_seed(seed, steady['kernel'])
    assert 0 in diagnosis.locked_conflicts
    result = repair_warm_start_seed(steady['kernel'], seed, budget=20)
    assert result.status == 'requires_confirmation'
    assert result.recommended_plan is None
    assert result.recommended_candidate is None
    assert result.blocked_alternatives
    original_span = (diagnosis.blocks[0].start_us, diagnosis.blocks[0].end_us)
    for _op, plan, violations in result.blocked_alternatives:
        assert plan != (original_span,)
        assert any('pinned_block_modified:0' in item for item in violations)
    # Same conflict unpinned and with explicit shift authority is repairable.
    unpinned = WarmStartSeed(
        'unpinned', 'user_accepted', steady['snapshot']['snapshot_id'],
        (conflict,), allow_shift=True)
    repaired = repair_warm_start_seed(steady['kernel'], unpinned, budget=20)
    assert repaired.status == 'repaired_within_authority'
    assert repaired.recommended_plan is not None
    assert repaired.recommended_plan != result.original_plan
    assert authorized_transition_violations(
        unpinned, steady['kernel'], repaired.recommended_plan) == ()


def test_unauthorized_split_delete_role_and_pin_edits_are_rejected(steady):
    seed = steady['seed']
    original = steady['plan']
    first = original[0]
    split = (
        (first[0], first[0] + 3 * HOUR_US),
        (first[0] + 3 * HOUR_US + 10 * MINUTE_US, first[1]),
    ) + original[1:]
    deleted = original[1:]
    moved = ((first[0] - 30 * MINUTE_US, first[1] - 30 * MINUTE_US),
             original[1])
    # Defaults are conservative: every edit is rejected.
    split_violations = authorized_transition_violations(
        seed, steady['kernel'], split)
    assert any('split_not_authorized' in item for item in split_violations)
    delete_violations = authorized_transition_violations(
        seed, steady['kernel'], deleted)
    assert any('delete_not_authorized' in item for item in delete_violations)
    shift_violations = authorized_transition_violations(
        seed, steady['kernel'], moved)
    assert any('shift_not_authorized' in item for item in shift_violations)
    role_violations = authorized_transition_violations(
        seed, steady['kernel'], original, candidate_roles=('nap', 'main'))
    assert any('role_change_not_authorized' in item
               for item in role_violations)
    # Explicit grants open only the matching operation.
    granted = WarmStartSeed(
        'granted', 'user_accepted', seed.snapshot_id, seed.blocks,
        allow_shift=True, allow_split=True, allow_delete=True,
        allow_role_change=True)
    assert authorized_transition_violations(
        granted, steady['kernel'], moved) == ()
    assert authorized_transition_violations(
        granted, steady['kernel'], split) == ()
    assert authorized_transition_violations(
        granted, steady['kernel'], deleted) == ()
    assert authorized_transition_violations(
        granted, steady['kernel'], original, candidate_roles=('nap', 'main')) == ()
    # Pinned blocks stay immutable even when every grant is on.
    pinned = WarmStartSeed(
        'pinned', 'user_accepted', seed.snapshot_id, seed.blocks,
        pinned_block_indices=(0,), allow_shift=True, allow_resize=True,
        allow_split=True, allow_delete=True, allow_role_change=True)
    assert any('pinned_block_modified:0' in item for item in
               authorized_transition_violations(pinned, steady['kernel'], moved))
    assert any('pinned_block_modified:0' in item for item in
               authorized_transition_violations(pinned, steady['kernel'], split))
    assert any('pinned_block_modified:0' in item for item in
               authorized_transition_violations(pinned, steady['kernel'], deleted))


def test_continuous_main_sleep_commitment_is_not_faked_by_split_nap(steady):
    # 4 h main + 2 h nap sums to 6 h total but is not a continuous 6 h main
    # sleep. With no edit authority the seed must not be accepted as-is.
    t0 = steady['t0']
    plan_seed = WarmStartSeed(
        'split-main', 'user_accepted', steady['snapshot']['snapshot_id'],
        (WarmStartBlock(stamp(t0 + timedelta(hours=14)),
                        stamp(t0 + timedelta(hours=18)), 'main'),
         WarmStartBlock(stamp(t0 + timedelta(hours=22)),
                        stamp(t0 + timedelta(hours=24)), 'nap')),
        min_continuous_main_minutes=360.0)
    result = repair_warm_start_seed(steady['kernel'], plan_seed, budget=12)
    assert result.status in ('requires_confirmation', 'proven_infeasible')
    assert result.status != 'accepted_as_is'
    assert result.recommended_plan is None
    # Even with split+resize authority, any recommendation must contain one
    # continuous main block >= 6 h, never a 4 h + 2 h fake.
    flexible = WarmStartSeed(
        'flex-main', 'user_accepted', steady['snapshot']['snapshot_id'],
        plan_seed.blocks, allow_shift=True, allow_resize=True,
        allow_split=True, allow_role_change=True,
        min_continuous_main_minutes=360.0)
    repaired = repair_warm_start_seed(steady['kernel'], flexible, budget=30)
    if repaired.recommended_plan is not None:
        assert any(
            repaired.recommended_roles[index] == 'main'
            and (end - start) >= 6 * HOUR_US
            for index, (start, end) in enumerate(repaired.recommended_plan))
    assert repaired.status in WARM_START_STATUSES


def test_repair_recovers_physiology_gate_failure_within_authority(steady):
    seed = _eq17_seed(steady)
    assert diagnose_warm_start_seed(seed, steady['kernel']).valid_structure
    budget_one = repair_warm_start_seed(steady['kernel'], seed, budget=1)
    assert budget_one.status == 'budget_exhausted'
    assert budget_one.evaluations == 1
    result = repair_warm_start_seed(steady['kernel'], seed, budget=10)
    assert result.status == 'repaired_within_authority'
    assert result.is_recommended
    assert result.recommended_plan is not None
    assert result.recommended_candidate is not None
    assert result.recommended_candidate.plan == result.recommended_plan
    assert result.recommended_candidate.source != 'repair-probe'
    assert result.recommended_plan != result.original_plan
    assert result.attempts[0].gate_passed is False
    assert 'eq17_planned_exceeds_spontaneous' in result.attempts[0].failure_codes
    assert result.attempts[-1].recommended is True
    assert not any(attempt.recommended for attempt in result.attempts[:-1])
    # Full fresh fast-kernel replay matches the recommended metrics.
    fresh = steady['kernel'].evaluate(
        [dict(block) for block in result.recommended_blocks])
    assert fresh.gate_passed is True
    metrics = result.recommended_metrics
    assert metrics.w_eff == pytest.approx(fresh.w_eff, abs=1e-9)
    assert metrics.exceedance_hours == pytest.approx(
        fresh.supra_exceedance_hours, abs=1e-9)
    assert metrics.reserve_score_end == pytest.approx(
        fresh.reserve_score[-1], abs=1e-9)
    stages = {diff.stage for diff in result.diffs}
    assert stages == {'original_to_repaired', 'repaired_to_recommended'}
    assert result.diffs[0].resized
    assert authorized_transition_violations(
        seed, steady['kernel'], result.recommended_plan) == ()
    # Without resize authority the same failure requires confirmation.
    no_auth = WarmStartSeed(
        'noauth', 'user_accepted', seed.snapshot_id, seed.blocks)
    blocked = repair_warm_start_seed(steady['kernel'], no_auth, budget=10)
    assert blocked.status == 'requires_confirmation'
    assert blocked.recommended_plan is None
    assert any('resize_not_authorized' in item
               for item in blocked.required_authorizations)


def test_explicit_statuses_are_distinct_and_audited(steady):
    assert set(WARM_START_STATUSES) == {
        'accepted_as_is', 'repaired_within_authority',
        'requires_confirmation', 'proven_infeasible',
        'budget_exhausted', 'stale_snapshot'}
    accepted = repair_warm_start_seed(
        steady['kernel'], steady['seed'], budget=2)
    assert accepted.status == 'accepted_as_is'
    assert accepted.recommended_plan == accepted.original_plan
    assert accepted.evaluations == 1

    impossible = WarmStartSeed(
        'impossible', 'user_accepted', steady['snapshot']['snapshot_id'],
        steady['blocks'], min_continuous_main_minutes=30 * 60.0)
    infeasible = repair_warm_start_seed(
        steady['kernel'], impossible, budget=10)
    assert infeasible.status == 'proven_infeasible'
    assert infeasible.evaluations == 0
    assert infeasible.recommended_plan is None
    assert infeasible.unmet_commitments
    assert any('reduce min_continuous_main_minutes' in item
               for item in infeasible.relaxations)

    budget = repair_warm_start_seed(
        steady['kernel'], _eq17_seed(steady), budget=1)
    assert budget.status == 'budget_exhausted'
    assert budget.recommended_plan is None
    assert budget.evaluations == budget.budget == 1

    pinned_conflict = WarmStartSeed(
        'pinned', 'user_accepted', steady['snapshot']['snapshot_id'],
        (_conflict_block(steady),), pinned_block_indices=(0,),
        allow_shift=True)
    confirmation = repair_warm_start_seed(
        steady['kernel'], pinned_conflict, budget=10)
    assert confirmation.status == 'requires_confirmation'
    assert confirmation.recommended_plan is None
    assert confirmation.required_authorizations


def test_certificate_infeasible_is_distinct_from_bounded_queue_exhaustion(steady):
    # Certificate path: every legal free window is shorter than the required
    # continuous main sleep, proved before any candidate evaluation.
    certificate_seed = WarmStartSeed(
        'certificate', 'user_accepted', steady['snapshot']['snapshot_id'],
        steady['blocks'], min_continuous_main_minutes=30 * 60.0)
    certificate = repair_warm_start_seed(
        steady['kernel'], certificate_seed, budget=10)
    assert certificate.status == 'proven_infeasible'
    assert certificate.evaluations == 0
    assert 'no legal free window' in certificate.reason
    assert certificate.recommended_plan is None

    # Bounded-queue exhaustion path: the 14 h requirement fits the longest
    # 16 h legal free window (so no geometry certificate exists), all edits are
    # authorized (no blocked authority path), and the evaluation budget 300 is
    # never exhausted; the finite (depth/proposal-capped) queue simply runs out.
    queue_seed = WarmStartSeed(
        'queue', 'user_accepted', steady['snapshot']['snapshot_id'],
        steady['blocks'], allow_shift=True, allow_resize=True,
        min_continuous_main_minutes=14 * 60.0)
    exhausted = repair_warm_start_seed(
        steady['kernel'], queue_seed, budget=300)
    assert exhausted.status == 'budget_exhausted'
    assert exhausted.status != 'proven_infeasible'
    assert 'bounded deterministic repair queue exhausted' in exhausted.reason
    assert exhausted.evaluations < exhausted.budget
    assert exhausted.evaluations == len(exhausted.attempts)
    assert exhausted.diagnosis.valid_structure is True
    assert exhausted.blocked_alternatives == ()
    assert exhausted.recommended_plan is None


def test_budget_accounting_protects_cold_from_invalid_and_duplicate_seeds(steady):
    assert BUDGET_REFLOW_ORDER == ('cold', 'hot_neighborhood', 'repair')
    with pytest.raises(ValueError):
        EventSearchConfig(max_evaluations=10, cold_reserved_evaluations=6,
                          hot_neighborhood_reserved_evaluations=4,
                          repair_reserved_evaluations=1)
    with pytest.raises(ValueError):
        EventSearchConfig(max_evaluations=10, max_warm_seeds=-1)
    config = EventSearchConfig(
        max_evaluations=40, cold_reserved_evaluations=20,
        hot_neighborhood_reserved_evaluations=10,
        repair_reserved_evaluations=5)
    valid_seed = WarmStartSeed(
        'valid', 'user_accepted', steady['snapshot']['snapshot_id'],
        steady['blocks'], allow_shift=True, allow_resize=True)
    stale_seed = WarmStartSeed(
        'stale', 'user_accepted', 'old-snapshot', steady['blocks'],
        allow_shift=True, allow_resize=True)
    warm_seeds = [stale_seed] * 6 + [valid_seed, valid_seed, stale_seed]
    first = run_warm_start_search(
        steady['kernel'], warm_seeds=warm_seeds, config=config)
    second = run_warm_start_search(
        steady['kernel'], warm_seeds=warm_seeds, config=config)
    assert first.evaluations <= 40
    assert first.evaluations == second.evaluations
    assert [candidate.plan for candidate in first.valid_pool] == \
        [candidate.plan for candidate in second.valid_pool]
    accounting = dict((phase, (allowance, used))
                      for phase, allowance, used in first.budget_accounting)
    assert accounting['cold'][1] >= 20
    assert accounting['repair'][1] <= 5
    assert accounting['hot_neighborhood'][1] <= 10
    assert sum(used for _allowance, used in accounting.values()) \
        == first.evaluations
    assert first.invalid_warm_proposals >= 6
    statuses = [result.status for result in first.warm_start_results]
    assert statuses.count('accepted_as_is') == 1
    assert statuses.count('stale_snapshot') >= 1
    # Reflow: unused warm reserves return to the cold pool in fixed order.
    assert accounting['cold'][0] >= accounting['cold'][1] >= 20


def test_warm_search_promotes_only_gate_passing_authorized_recommendations(steady):
    seed = _eq17_seed(steady)
    config = EventSearchConfig(
        max_evaluations=36, cold_reserved_evaluations=18,
        hot_neighborhood_reserved_evaluations=10,
        repair_reserved_evaluations=6,
        max_proposals_per_parent=8)
    result = run_event_search(
        steady['kernel'], initial_blocks=[], warm_seeds=[seed],
        config=config)
    assert len(result.warm_start_results) == 1
    repair_result = result.warm_start_results[0]
    assert repair_result.status == 'repaired_within_authority'
    assert result.evaluations <= 36
    assert repair_result.recommended_plan is not None
    valid_plans = {candidate.plan for candidate in result.valid_pool}
    assert repair_result.recommended_plan in valid_plans
    # No failed generator probe ever enters the recommended valid pool.
    assert all(candidate.source != 'repair-probe'
               for candidate in result.valid_pool)
    for candidate in result.valid_pool:
        fresh = steady['kernel'].evaluate(
            [dict(block) for block in candidate.blocks])
        assert fresh.gate_passed is True
        assert candidate.metrics.w_eff == pytest.approx(fresh.w_eff, abs=1e-9)
    assert result.budget_accounting
    assert sum(used for _phase, _allowance, used in result.budget_accounting) \
        == result.evaluations


def test_fast_kernel_and_authoritative_ranking_agree(steady):
    snapshot = steady['snapshot']
    t0 = steady['t0']
    horizon = steady['horizon']
    # Non-empty intent terrain exercises the weighted objective path.
    landscape = SchedulingLandscape(
        version=1, snapshot_id=snapshot['snapshot_id'],
        bands=(Band(19 * HOUR_US, 21 * HOUR_US, 200, 'dinner'),))
    result = run_event_search(
        steady['kernel'],
        config=EventSearchConfig(max_evaluations=30, max_proposals_per_parent=6))
    candidates = sorted(
        result.valid_pool,
        key=lambda candidate: candidate.metrics.objective,
        reverse=True)
    assert len(candidates) >= 2
    official_order = []
    for candidate in candidates[:2]:
        report = evaluate_sleep_plan(
            deepcopy(snapshot),
            deepcopy([dict(block) for block in candidate.blocks]),
            reference_time_utc=stamp(t0), horizon_hours=horizon,
            enable_sleep_inertia=True)
        assert report.validity_gate.passed is True
        metrics = candidate.metrics
        assert metrics.w_eff == pytest.approx(
            report.waking_quality.w_eff, abs=ALIGNMENT_ATOL)
        assert metrics.exceedance_hours == pytest.approx(
            report.waking_quality.supra_exceedance_hours, abs=ALIGNMENT_ATOL)
        assert metrics.reserve_score_end == pytest.approx(
            report.recovery_curve.reserve_score[-1], abs=ALIGNMENT_ATOL)
        assert metrics.cpd_mean_hours == pytest.approx(
            report.circadian_alignment.mean_cpd_hours, abs=ALIGNMENT_ATOL)
        official = (
            float(report.waking_quality.w_eff),
            -float(report.waking_quality.supra_exceedance_hours),
            float(report.recovery_curve.reserve_score[-1]),
            -float(report.circadian_alignment.mean_cpd_hours))
        official_order.append(official)
        fast_eval = steady['kernel'].evaluate(
            [dict(block) for block in candidate.blocks])
        weighted = preference_weighted_waking_hours(
            steady['kernel'], fast_eval, landscape)
        assert weighted >= 0.0
    # Fast-kernel ordering between the two leaders matches authoritative order.
    if official_order[0] != official_order[1]:
        assert (tuple(candidates[0].metrics.objective)
                <= tuple(candidates[1].metrics.objective)) == (
            official_order[0] <= official_order[1])
    # Determinism of the enhanced path.
    repeat = run_event_search(
        steady['kernel'],
        config=EventSearchConfig(max_evaluations=30, max_proposals_per_parent=6))
    assert [c.plan for c in repeat.valid_pool] == \
        [c.plan for c in result.valid_pool]
    assert 'simulate_instinctive_schedule' not in inspect.getsource(
        inspect.getmodule(continuous_cooperative_refine))


def test_continuous_cooperative_refine_is_deterministic_and_cliff_guarded(steady):
    landscape = SchedulingLandscape(
        version=1, snapshot_id=steady['snapshot']['snapshot_id'],
        bands=(Band(19 * HOUR_US, 21 * HOUR_US, 200, 'dinner'),))
    config = CooperativeRefinementConfig(max_evaluations=30)
    first = continuous_cooperative_refine(
        steady['kernel'], steady['plan'], landscape=landscape,
        config=config, pinned_block_indices=(0,))
    second = continuous_cooperative_refine(
        steady['kernel'], steady['plan'], landscape=landscape,
        config=config, pinned_block_indices=(0,))
    assert first.status == second.status
    assert first.best_plan == second.best_plan
    assert first.best_objective == second.best_objective
    assert first.evaluations == second.evaluations <= 30
    assert first.steps == second.steps
    assert first.improved is True
    assert first.best_objective > first.initial_objective
    assert first.best_plan is not None
    assert len(first.best_plan) == len(steady['plan'])
    assert first.pinned_block_indices == (0,)
    assert first.best_plan[0] == steady['plan'][0]
    # Physics gate re-check and guardrails (fatigue / reserve no worse than start).
    fresh = steady['kernel'].evaluate(
        [dict(block) for block in first.best_blocks])
    assert fresh.gate_passed is True
    assert fresh.supra_exceedance_hours <= \
        first.initial_metrics.exceedance_hours + 1e-9
    assert fresh.reserve_score[-1] >= \
        first.initial_metrics.reserve_score_end - 1e-9
    assert first.best_objective == pytest.approx(
        preference_weighted_waking_hours(steady['kernel'], fresh, landscape),
        abs=1e-9)
    assert first.cliff_rejections > 0
    assert any(not step.accepted and step.reason for step in first.steps)
    assert all(step.gate_passed for step in first.steps if step.accepted)
    assert all(step.accepted is False or step.objective is not None
               for step in first.steps)
    assert all(
        (step.exceedance_hours is None
         or step.exceedance_hours <= first.initial_metrics.exceedance_hours + 1e-9)
        for step in first.steps if step.accepted)


def test_continuous_refine_handles_pins_guards_and_infeasible_initial(steady):
    landscape = SchedulingLandscape(
        version=1, snapshot_id=steady['snapshot']['snapshot_id'],
        bands=(Band(19 * HOUR_US, 21 * HOUR_US, 200, 'dinner'),))
    # All blocks pinned => no topology or endpoint may move.
    pinned = continuous_cooperative_refine(
        steady['kernel'], steady['plan'], landscape=landscape,
        config=CooperativeRefinementConfig(max_evaluations=4),
        pinned_block_indices=(0, 1))
    assert pinned.status == 'no_improvement'
    assert pinned.best_plan == steady['plan']
    assert pinned.evaluations == 1
    # Explicit tight guard rejects any worsening of fatigue/reserve.
    guarded = continuous_cooperative_refine(
        steady['kernel'], steady['plan'], landscape=landscape,
        config=CooperativeRefinementConfig(
            max_evaluations=12,
            guard_max_exceedance_hours=0.0,
            guard_min_reserve_score=100.0),
        pinned_block_indices=(0,))
    assert guarded.best_objective >= guarded.initial_objective
    if guarded.best_blocks is not None:
        fresh = steady['kernel'].evaluate(
            [dict(block) for block in guarded.best_blocks])
        assert fresh.gate_passed is True
        assert fresh.supra_exceedance_hours <= 1e-9
        assert fresh.reserve_score[-1] >= 100.0 - 1e-9
    # Gate-failing initial plan is reported as initial_infeasible.
    eq17_seed = _eq17_seed(steady)
    bad_plan = tuple(
        (int(round((dt(block.start_utc) - steady['t0']).total_seconds() * 1e6)),
         int(round((dt(block.end_utc) - steady['t0']).total_seconds() * 1e6)))
        for block in eq17_seed.blocks)
    infeasible = continuous_cooperative_refine(
        steady['kernel'], bad_plan, landscape=landscape,
        config=CooperativeRefinementConfig(max_evaluations=5))
    assert infeasible.status == 'initial_infeasible'
    assert infeasible.best_plan is None
    assert infeasible.evaluations == 1
    # Explicit config validation.
    with pytest.raises(ValueError):
        CooperativeRefinementConfig(max_evaluations=0)
    with pytest.raises(ValueError):
        CooperativeRefinementConfig(initial_step_minutes=1.0,
                                    min_step_minutes=2.0)
