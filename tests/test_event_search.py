"""Contract tests for the deterministic 4D event search on the 6D fast kernel.

Numeric & Integration tier on the canonical 48 h ``steady_day`` fixture with
``enable_sleep_inertia=True``:

- determinism: the same snapshot, baseline seed and fixed budget produce an
  identical frontier, policy picks, counters and operator accounting on fresh
  kernels;
- 4D Pareto archive discipline over the oriented
  ``(W_eff, -exceedance_hours, reserve_score_end, -cpd_mean_hours)`` vector:
  every frontier point is gate-passing, pairwise strictly non-dominated and
  matches a fresh kernel evaluation; manual min-max balanced and named policy
  picks match the public result fields;
- official re-check of representative and balanced plans through
  ``evaluate_sleep_plan(..., enable_sleep_inertia=True)``;
- fixed evaluation budget cap, configuration bounds and empty-frontier
  boundary.

All kernel/search runs use committed in-memory fixtures; no database, no
network and no wall-clock cutoff are involved.
"""
from copy import deepcopy
from datetime import timedelta
import math

import pytest

from app.contracts.time import dt
from app.evaluation import evaluate_sleep_plan, simulate_instinctive_schedule
from app.planner.event_search import EventSearchConfig, run_event_search
from app.planner.fast_kernel import FastKernel

from tests.helpers.scenario_fixtures import (
    STEADY_DAY,
    load_scenario_fixture,
    planner_view,
)

OBJECTIVE_DIMENSIONS = 4
SEARCH_BUDGET = 80
OFFICIAL_ALIGNMENT_ATOL = 1e-6


def _relative_us(value, origin):
    delta = dt(value) - dt(origin)
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def _dominates(a, b):
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def _pick_payload(candidate):
    if candidate is None:
        return None
    return (candidate.plan, candidate.blocks, candidate.metrics, candidate.source)


def _result_fingerprint(result):
    return {
        'frontier': [_pick_payload(candidate) for candidate in result.frontier],
        'balanced': _pick_payload(result.balanced),
        'policy_picks': {key: _pick_payload(candidate)
                         for key, candidate in result.policy_picks.items()},
        'counts': (
            result.evaluations,
            result.gate_passing_evaluations,
            result.failed_evaluations,
            result.seed_count,
            result.max_evaluations,
        ),
        'operator_evaluations': dict(result.operator_evaluations),
        'operator_valid': dict(result.operator_valid),
    }


@pytest.fixture(scope='module')
def search_run():
    fixture = load_scenario_fixture(STEADY_DAY)
    snapshot = planner_view(fixture)
    t0 = snapshot['now_utc']
    horizon = float(fixture['horizon_hours'])
    instinctive = simulate_instinctive_schedule(
        deepcopy(snapshot), reference_time_utc=t0, horizon_hours=horizon)
    baseline = [dict(block) for block in instinctive.sleep_blocks]
    assert baseline, 'canonical steady_day fixture must provide an instinctive plan'
    config = EventSearchConfig(max_evaluations=SEARCH_BUDGET)

    def make_kernel():
        return FastKernel(
            deepcopy(snapshot), reference_time_utc=t0, horizon_hours=horizon,
            enable_sleep_inertia=True)

    first_kernel = make_kernel()
    first = run_event_search(first_kernel, initial_blocks=[baseline], config=config)
    second = run_event_search(make_kernel(), initial_blocks=[baseline], config=config)
    return {
        'fixture': fixture,
        'snapshot': snapshot,
        't0': t0,
        'horizon': horizon,
        'baseline': baseline,
        'config': config,
        'kernel': first_kernel,
        'first': first,
        'second': second,
    }


def test_identical_inputs_produce_identical_search_results(search_run):
    first = search_run['first']
    second = search_run['second']
    assert _result_fingerprint(first) == _result_fingerprint(second)
    assert first.frontier == second.frontier
    assert first.balanced == second.balanced
    assert first.policy_picks == second.policy_picks
    assert first.elapsed_seconds >= 0.0
    assert second.elapsed_seconds >= 0.0


def test_frontier_is_strictly_nondominated_4d_pareto_over_gate_passing_plans(search_run):
    first = search_run['first']
    config = search_run['config']
    kernel = search_run['kernel']
    t0 = search_run['t0']

    # Fixed evaluation budget accounting.
    assert first.max_evaluations == config.max_evaluations == SEARCH_BUDGET
    assert first.evaluations == SEARCH_BUDGET
    assert first.gate_passing_evaluations + first.failed_evaluations == first.evaluations
    assert first.gate_passing_evaluations >= len(first.frontier) > 0
    assert set(first.operator_evaluations) == {
        'shift', 'resize', 'insert_delete', 'split_merge'}
    assert set(first.operator_valid) == set(first.operator_evaluations)
    assert sum(first.operator_evaluations.values()) <= first.evaluations
    assert all(first.operator_valid[name] <= first.operator_evaluations[name]
               for name in first.operator_evaluations)
    assert sum(first.operator_valid.values()) <= first.gate_passing_evaluations

    frontier = first.frontier
    assert len({candidate.plan for candidate in frontier}) == len(frontier)
    objectives = [candidate.metrics.objective for candidate in frontier]
    for i, a in enumerate(objectives):
        for j, b in enumerate(objectives):
            if i != j:
                assert not _dominates(a, b)
                assert not _dominates(b, a)

    # Every frontier point is gate-passing, canonical and reproducible through
    # a fresh evaluation of its emitted blocks.
    for candidate in frontier:
        assert candidate.source
        assert candidate.plan == tuple(sorted(candidate.plan))
        assert len(candidate.plan) == len(candidate.blocks) <= config.max_blocks
        emitted = tuple(sorted((_relative_us(block['start_utc'], t0),
                                _relative_us(block['end_utc'], t0))
                               for block in candidate.blocks))
        assert candidate.plan == emitted
        fresh = kernel.evaluate([dict(block) for block in candidate.blocks])
        assert fresh.gate_passed is True
        metrics = candidate.metrics
        expected_objective = (
            float(fresh.w_eff),
            -float(fresh.supra_exceedance_hours),
            float(fresh.reserve_score[-1]),
            -float(fresh.mean_cpd_hours),
        )
        assert metrics.objective == pytest.approx(expected_objective, abs=1e-12)
        assert metrics.exceedance_hours >= 0.0
        assert metrics.cpd_mean_hours >= 0.0
        assert 0.0 <= metrics.reserve_score_end <= 100.0


def test_balanced_and_named_policy_picks_match_manual_frontier_selection(search_run):
    first = search_run['first']
    frontier = first.frontier
    assert frontier
    objectives = [candidate.metrics.objective for candidate in frontier]
    lower = [min(objective[d] for objective in objectives)
             for d in range(OBJECTIVE_DIMENSIONS)]
    upper = [max(objective[d] for objective in objectives)
             for d in range(OBJECTIVE_DIMENSIONS)]

    def normalized(objective):
        return tuple(
            1.0 if upper[d] <= lower[d]
            else (objective[d] - lower[d]) / (upper[d] - lower[d])
            for d in range(OBJECTIVE_DIMENSIONS))

    normalized_rows = [normalized(objective) for objective in objectives]
    distances = [math.sqrt(sum((1.0 - value) ** 2 for value in row))
                 for row in normalized_rows]
    expected_balanced = min(range(len(frontier)), key=lambda index: (
        distances[index],
    ) + tuple(-value for value in objectives[index]) + (frontier[index].plan,))
    assert first.balanced is frontier[expected_balanced]
    assert first.policy_picks['balanced'] is first.balanced

    for key, dimension in (
            ('waking_first', 0), ('exceedance_first', 1),
            ('recovery_first', 2), ('cpd_first', 3)):
        best = min(range(len(frontier)), key=lambda index: (
            -objectives[index][dimension],
        ) + tuple(-objectives[index][other]
                  for other in range(OBJECTIVE_DIMENSIONS) if other != dimension)
            + (frontier[index].plan,))
        assert first.policy_picks[key] is frontier[best]
        assert (objectives[best][dimension]
                == max(objective[dimension] for objective in objectives))


def test_representative_and_balanced_plans_pass_official_gate_and_match_metrics(search_run):
    snapshot = search_run['snapshot']
    t0 = search_run['t0']
    horizon = search_run['horizon']
    first = search_run['first']
    candidates = {
        'balanced': first.balanced,
        'waking_first': first.policy_picks['waking_first'],
    }
    for label, candidate in candidates.items():
        assert candidate is not None, f'{label} pick must exist on steady_day'
        official = evaluate_sleep_plan(
            deepcopy(snapshot),
            deepcopy([dict(block) for block in candidate.blocks]),
            reference_time_utc=t0, horizon_hours=horizon,
            enable_sleep_inertia=True)
        assert official.validity_gate.passed is True
        assert all(official.validity_gate.criteria.values())
        assert official.per_block_diagnostics
        assert all(block.passed for block in official.per_block_diagnostics)

        metrics = candidate.metrics
        assert abs(metrics.w_eff - official.waking_quality.w_eff) <= OFFICIAL_ALIGNMENT_ATOL
        assert abs(metrics.exceedance_hours
                   - official.waking_quality.supra_exceedance_hours) <= OFFICIAL_ALIGNMENT_ATOL
        assert abs(metrics.reserve_score_end
                   - official.recovery_curve.reserve_score[-1]) <= OFFICIAL_ALIGNMENT_ATOL
        assert abs(metrics.cpd_mean_hours
                   - official.circadian_alignment.mean_cpd_hours) <= OFFICIAL_ALIGNMENT_ATOL


def test_budget_is_a_hard_cap_and_never_exceeded(search_run):
    result = run_event_search(
        search_run['kernel'], initial_blocks=[search_run['baseline']],
        config=EventSearchConfig(max_evaluations=9))
    assert result.max_evaluations == 9
    assert result.evaluations == 9
    assert result.gate_passing_evaluations + result.failed_evaluations == 9
    assert sum(result.operator_evaluations.values()) <= result.evaluations
    assert all(candidate.metrics is not None for candidate in result.frontier)
    assert result.policy_picks['balanced'] is result.balanced


def test_valid_pool_exposes_full_fast_metrics_and_canonical_records(search_run):
    first = search_run['first']
    kernel = search_run['kernel']
    pool = first.valid_pool
    assert pool
    assert len(pool) == first.gate_passing_evaluations
    assert [candidate.plan for candidate in pool] == sorted(
        candidate.plan for candidate in pool)
    assert len({candidate.plan for candidate in pool}) == len(pool)
    for candidate in pool:
        assert candidate.source
        metrics = candidate.metrics
        assert metrics.habit_deviation_hours >= 0.0
        assert metrics.flexible_commitment_overlap_hours >= 0.0
        assert metrics.supra_auc_ms_hours >= 0.0
        assert metrics.d_bar_end == pytest.approx(metrics.d_bar_end)
        assert metrics.non_duty_awake_hours >= 0.0
        assert len(metrics.cpd_x_hours) == len(metrics.cpd_y_hours) \
            == len(metrics.cpd_day_values_hours)
        fresh = kernel.evaluate([dict(block) for block in candidate.blocks])
        assert fresh.gate_passed is True
        assert metrics.habit_deviation_hours == pytest.approx(
            fresh.habit_deviation_hours, abs=1e-12)
        assert metrics.flexible_commitment_overlap_hours == pytest.approx(
            fresh.flexible_commitment_overlap_hours, abs=1e-12)
        assert metrics.cpd_x_hours == pytest.approx(
            tuple(float(value) for value in fresh.cpd_x_hours), abs=1e-12)


@pytest.mark.parametrize('kwargs', [
    {'max_evaluations': 0},
    {'parents_per_round': 0},
    {'max_blocks': 0},
    {'merge_gap_minutes': -1.0},
    {'post_nap_buffer_minutes': -1.0},
])
def test_event_search_config_rejects_invalid_bounds(kwargs):
    with pytest.raises(ValueError):
        EventSearchConfig(**kwargs)


def test_event_search_defaults_to_zero_sleep_buffer():
    assert EventSearchConfig().post_nap_buffer_minutes == 0.0


def test_preferred_sleep_hour_rounding_to_midnight_does_not_crash_search():
    fixture = load_scenario_fixture(STEADY_DAY)
    snapshot = planner_view(fixture)
    snapshot['profile']['habit_bed_local'] = 23.999
    snapshot['profile']['preferred_sleep_start_hour'] = 23.999
    t0 = snapshot['now_utc']
    horizon = float(fixture['horizon_hours'])
    kernel = FastKernel(
        deepcopy(snapshot), reference_time_utc=t0, horizon_hours=horizon,
        enable_sleep_inertia=True)
    result = run_event_search(
        kernel, config=EventSearchConfig(max_evaluations=12))
    assert 0 < result.evaluations <= 12
    assert result.gate_passing_evaluations + result.failed_evaluations == result.evaluations
    assert result.seed_count >= 1
    assert all(candidate.metrics is not None for candidate in result.frontier)


def test_fully_busy_scenario_returns_empty_frontier_and_zero_evaluation(search_run):
    fixture = load_scenario_fixture(STEADY_DAY)
    snapshot = planner_view(fixture)
    t0 = snapshot['now_utc']
    horizon = float(fixture['horizon_hours'])
    start = dt(t0)
    snapshot['events'] = [event for event in snapshot['events']
                          if event['kind'] != 'duty']
    snapshot['events'].append({
        'id': 'full-horizon-duty',
        'kind': 'duty',
        'start_utc': t0,
        'end_utc': (start + timedelta(hours=horizon)).isoformat().replace('+00:00', 'Z'),
        'timezone': 'UTC',
    })
    kernel = FastKernel(
        deepcopy(snapshot), reference_time_utc=t0, horizon_hours=horizon,
        enable_sleep_inertia=True)
    result = run_event_search(kernel, initial_blocks=[])
    assert result.evaluations == 0
    assert result.gate_passing_evaluations == 0
    assert result.failed_evaluations == 0
    assert result.frontier == ()
    assert result.balanced is None
    assert all(candidate is None for candidate in result.policy_picks.values())
    assert sum(result.operator_evaluations.values()) == 0
    assert sum(result.operator_valid.values()) == 0
