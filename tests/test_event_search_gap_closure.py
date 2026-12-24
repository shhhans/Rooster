"""Contract tests for the optional deterministic ``event_search`` gap closure.

All tests use the committed in-memory ``steady_day`` scenario fixture (no
database, no network, no RNG, no wall-clock cutoff):

- default ``EventSearchConfig`` keeps the PR #77 baseline switches off;
- window-anchored seeds and large-step re-anchor/fill neighbors are opt-in,
  deterministic and preserve legal free-span plans;
- Eq 17 spontaneous-duration clipping only projects candidates that fail
  exclusively that rule and records them as ``<source>+clip`` valid candidates;
- a bounded per-parent proposal list plus all switches remains deterministic
  and reproduces fresh-kernel metrics for every valid-pool candidate.
"""
from copy import deepcopy
import inspect

import pytest

from app.planner import event_search as event_search_module
from app.planner.event_search import (EventSearchConfig, _free_spans,
                                      _initial_seeds, _is_valid_plan,
                                      _operator_neighbors, run_event_search)
from app.planner.fast_kernel import FastKernel

from tests.helpers.scenario_fixtures import (
    STEADY_DAY,
    load_scenario_fixture,
    planner_view,
)

US_H = 3_600_000_000
FLAGS_ON = dict(
    window_anchored_seeds=True,
    window_reanchor_moves=True,
    clip_to_spontaneous=True,
    max_proposals_per_parent=20,
)


def _kernel():
    fixture = load_scenario_fixture(STEADY_DAY)
    snapshot = planner_view(fixture)
    return FastKernel(
        deepcopy(snapshot), reference_time_utc=snapshot['now_utc'],
        horizon_hours=float(fixture['horizon_hours']),
        enable_sleep_inertia=True)


def _fingerprint(result):
    return {
        'frontier': [(candidate.plan, candidate.source, candidate.metrics)
                     for candidate in result.frontier],
        'balanced': result.balanced.plan if result.balanced else None,
        'policy_picks': {
            key: (candidate.plan if candidate else None)
            for key, candidate in result.policy_picks.items()},
        'counts': (result.evaluations, result.gate_passing_evaluations,
                   result.failed_evaluations, result.seed_count,
                   result.max_evaluations),
        'operators': (dict(result.operator_evaluations),
                      dict(result.operator_valid)),
        'valid_pool': [(candidate.plan, candidate.source, candidate.metrics)
                       for candidate in result.valid_pool],
    }


def test_gap_closure_switches_default_off_and_config_validates_cap():
    config = EventSearchConfig()
    assert config.window_anchored_seeds is False
    assert config.window_reanchor_moves is False
    assert config.clip_to_spontaneous is False
    assert config.max_proposals_per_parent == 0
    with pytest.raises(ValueError):
        EventSearchConfig(max_proposals_per_parent=-1)


def test_default_config_keeps_legacy_seeds_neighbors_and_no_clipping():
    kernel = _kernel()
    seeds = _initial_seeds(kernel, config=EventSearchConfig())
    assert [name for name, _plan in seeds] == [
        'seed-local-19h-8h', 'seed-local-20h-8h',
        'seed-local-21h-8h', 'seed-local-23h-8h']
    default = run_event_search(kernel, config=EventSearchConfig(max_evaluations=60))
    explicit_off = run_event_search(
        _kernel(), config=EventSearchConfig(max_evaluations=60,
                                            window_anchored_seeds=False,
                                            window_reanchor_moves=False,
                                            clip_to_spontaneous=False,
                                            max_proposals_per_parent=0))
    assert _fingerprint(default) == _fingerprint(explicit_off)
    assert all('window' not in candidate.source for candidate in default.valid_pool)
    assert all('+clip' not in candidate.source for candidate in default.valid_pool)
    assert 'simulate_instinctive_schedule' not in inspect.getsource(
        event_search_module)


def test_window_anchored_seeds_cover_boundaries_and_stay_plan_valid():
    kernel = _kernel()
    free_spans = _free_spans(kernel)
    first = _initial_seeds(
        kernel, config=EventSearchConfig(window_anchored_seeds=True))
    second = _initial_seeds(
        _kernel(), config=EventSearchConfig(window_anchored_seeds=True))
    assert [name for name, _ in first] == [name for name, _ in second]
    assert [plan for _, plan in first] == [plan for _, plan in second]
    names = {name for name, _ in first}
    assert 'seed-window-start-0h-need' in names
    assert 'seed-window-start-2h-recovery' in names
    assert 'seed-window-end-0h-need' in names
    assert 'seed-window-both-1h' in names
    for name, plan in first:
        if 'window' in name:
            assert plan
            assert _is_valid_plan(
                plan, free_spans, kernel.horizon_us,
                EventSearchConfig().max_blocks)


def test_large_step_reanchor_and_window_fill_neighbors_are_opt_in():
    kernel = _kernel()
    free_spans = _free_spans(kernel)
    free_start, free_end = free_spans[1]
    plan = ((free_start + 4 * US_H, free_start + 8 * US_H),)
    default = [candidate for _op, candidate in _operator_neighbors(
        plan, free_spans, kernel, EventSearchConfig())]
    enhanced = _operator_neighbors(
        plan, free_spans, kernel,
        EventSearchConfig(window_reanchor_moves=True))
    enhanced_plans = [candidate for _op, candidate in enhanced]
    assert len(enhanced_plans) == len(set(enhanced_plans))
    assert ((free_start, free_start + 4 * US_H),) not in default
    assert ((free_start, free_start + 4 * US_H),) in enhanced_plans
    assert ((free_end - 4 * US_H, free_end),) in enhanced_plans
    # Large +/-120 min shift of the interior block as a single move.
    assert ((free_start + 2 * US_H, free_start + 6 * US_H),) not in default
    assert ((free_start + 2 * US_H, free_start + 6 * US_H),) in enhanced_plans
    # Extension to the 8 h sleep need starting at the current onset.
    assert ((free_start + 4 * US_H, free_start + 12 * US_H),) in enhanced_plans


def test_clip_to_spontaneous_projects_only_eq17_failures_and_replays():
    kernel = _kernel()
    result = run_event_search(
        kernel, config=EventSearchConfig(
            max_evaluations=60, clip_to_spontaneous=True))
    clipped = [candidate for candidate in result.valid_pool
               if candidate.source.endswith('+clip')]
    assert clipped
    for candidate in clipped:
        fresh = kernel.evaluate([dict(block) for block in candidate.blocks])
        assert fresh.gate_passed is True
        assert candidate.metrics.w_eff == pytest.approx(fresh.w_eff, abs=1e-12)
        assert candidate.metrics.exceedance_hours == pytest.approx(
            fresh.supra_exceedance_hours, abs=1e-12)
        assert candidate.metrics.reserve_score_end == pytest.approx(
            fresh.reserve_score[-1], abs=1e-12)
        assert len(candidate.plan) <= EventSearchConfig().max_blocks


def test_improved_configuration_is_deterministic_and_replays_valid_pool():
    first = run_event_search(
        _kernel(), config=EventSearchConfig(max_evaluations=60, **FLAGS_ON))
    second = run_event_search(
        _kernel(), config=EventSearchConfig(max_evaluations=60, **FLAGS_ON))
    assert _fingerprint(first) == _fingerprint(second)
    assert first.evaluations == 60
    assert first.gate_passing_evaluations + first.failed_evaluations == 60
    assert set(first.operator_evaluations) == {
        'shift', 'resize', 'insert_delete', 'split_merge'}
    assert sum(first.operator_evaluations.values()) <= first.evaluations
    assert sum(first.operator_valid.values()) <= first.gate_passing_evaluations
    assert len(first.valid_pool) == first.gate_passing_evaluations
    assert any('window' in candidate.source for candidate in first.valid_pool)
    assert any(candidate.source.endswith('+clip')
               for candidate in first.valid_pool)
    for candidate in first.valid_pool:
        fresh = _kernel().evaluate([dict(block) for block in candidate.blocks])
        assert fresh.gate_passed is True
        assert candidate.metrics.w_eff == pytest.approx(fresh.w_eff, abs=1e-12)
        assert candidate.metrics.exceedance_hours == pytest.approx(
            fresh.supra_exceedance_hours, abs=1e-12)
        assert candidate.metrics.reserve_score_end == pytest.approx(
            fresh.reserve_score[-1], abs=1e-12)
