"""Controlled Layer 3 event-search / policy projection rule and seam tests.

Rule tests cover the centralized raw-metric projections, dominance, single
point normalization, reserve saturation, the strict 340 ms severe-fatigue axis
and the legacy-4D zero-conflict domination case. Seam tests cover the #72
minute=60 habit-clock carry boundary, default beam compatibility and the
internal ``event_search`` backend (authoritative ranking flip/failure backfill,
new 3D lifestyle picks and explicit metadata) using deterministic test doubles
where no real ODE solve is needed.
"""
from dataclasses import dataclass
import math
from types import SimpleNamespace

import pytest

from app.planner import plan_sleep_schedules
from app.planner.event_search import (EventCandidate, EventSearchConfig,
                                      EventSearchMetrics, EventSearchResult)
import app.planner.pipeline as pipeline_module
from app.planner.pareto import (NEW_3D_POLICY, OLD_4D_POLICY,
                                RawMetrics, extract_frontier,
                                project_raw_metrics,
                                select_policy_picks_for, select_tolerance_pick,
                                tolerance_pick_key)

from tests.helpers.scenario_fixtures import (STEADY_DAY,
                                             load_scenario_fixture,
                                             planner_view)


@dataclass(frozen=True)
class _FakeCandidate:
    metrics: object
    signature: tuple


def _raw(**overrides):
    values = dict(w_eff=5.0, exceedance_hours=1.0, reserve_score_end=80.0,
                  cpd_mean_hours=2.0, habit_deviation_hours=3.0,
                  flexible_commitment_overlap_hours=2.0,
                  supra_auc_ms_hours=10.0, d_bar_end=0.1,
                  non_duty_awake_hours=20.0, max_cpd_hours=4.0,
                  cpd_x_hours=(1.0, 2.0), cpd_y_hours=(1.0, 1.0),
                  cpd_day_values_hours=(math.sqrt(2.0), math.sqrt(5.0)))
    values.update(overrides)
    return RawMetrics(**values)


def test_context_habit_clock_rounds_minute_60_into_next_day():
    from app.planner.pipeline import PlannerExperimentConfig
    fixture = load_scenario_fixture(STEADY_DAY)
    snapshot = planner_view(fixture)
    snapshot['profile']['habit_bed_local'] = 23.999
    snapshot['profile']['preferred_sleep_start_hour'] = 23.999
    snapshot['profile']['habit_wake_local'] = 7.999
    result = plan_sleep_schedules(
        snapshot, reference_time_utc=snapshot['now_utc'],
        horizon_hours=float(fixture['horizon_hours']),
        beam_width=1, refine_top_k=0, refine_rounds=0,
        max_evaluated_candidates=1,
        experiment=PlannerExperimentConfig(search_backend='beam',
                                           policy_version='old_4d'))
    assert result.reference_time_utc == snapshot['now_utc']
    assert result.stats.free_window_count >= 1
    assert result.stats.evaluated_candidates == 1


def test_central_projection_matches_legacy_4d_and_explicit_3d_directions():
    raw = _raw()
    assert project_raw_metrics(raw, OLD_4D_POLICY) == pytest.approx(
        (5.0, 80.0, -2.0, -5.0))
    assert project_raw_metrics(raw, NEW_3D_POLICY) == pytest.approx(
        (5.0, -1.0, 80.0))
    metadata = NEW_3D_POLICY.metadata()
    assert metadata['objective_dimension_count'] == 3
    assert metadata['objective_dimensions'] == (
        'off_duty_waking_quality', 'severe_fatigue_exceedance_hours',
        'reserve_score')
    assert metadata['objective_directions'] == {
        'off_duty_waking_quality': 'maximize',
        'severe_fatigue_exceedance_hours': 'minimize',
        'reserve_score': 'maximize',
    }
    old_specs = OLD_4D_POLICY.metadata()['objective_specs']
    assert old_specs[3]['raw_components'] == [
        {'metric': 'habit_deviation_hours', 'coefficient': -1.0},
        {'metric': 'flexible_commitment_overlap_hours', 'coefficient': -1.0},
    ]
    assert old_specs[2]['direction'] == 'minimize'


def test_night_exceedance_and_strict_340_boundary_project_on_exceedance_axis():
    no_exceedance = _raw(exceedance_hours=0.0)
    night_exceedance = _raw(exceedance_hours=0.75)  # W unchanged by night >340
    assert project_raw_metrics(no_exceedance, NEW_3D_POLICY)[1] == 0.0
    assert project_raw_metrics(night_exceedance, NEW_3D_POLICY)[1] == pytest.approx(-0.75)
    old_no = _FakeCandidate(no_exceedance, (1,))
    old_night = _FakeCandidate(night_exceedance, (2,))
    assert extract_frontier([old_no, old_night], NEW_3D_POLICY) == [old_no]
    picks, _, _, _ = select_policy_picks_for([old_night, old_no], NEW_3D_POLICY)
    assert picks['less_fatigue'] == 1  # zero-exceedance candidate regardless order


def test_reserve_saturation_ties_break_to_fatigue_then_waking_and_single_point():
    saturated_a = _raw(w_eff=6.0, exceedance_hours=0.0, reserve_score_end=100.0)
    saturated_b = _raw(w_eff=7.0, exceedance_hours=0.5, reserve_score_end=100.0)
    below = _raw(w_eff=9.0, exceedance_hours=0.0, reserve_score_end=99.0)
    candidates = [_FakeCandidate(saturated_b, (2,)),
                  _FakeCandidate(below, (3,)),
                  _FakeCandidate(saturated_a, (1,))]
    picks, objectives, normalized, distances = select_policy_picks_for(
        candidates, NEW_3D_POLICY)
    assert objectives[0][2] == 100.0 and objectives[2][2] == 100.0
    assert normalized[0][2] == 1.0 and normalized[2][2] == 1.0
    # Both saturated candidates win reserve; tie breaks by E min then W max.
    assert picks['reserve_first'] == 2
    assert picks['less_fatigue'] == 1  # zero exceedance tie, W 9 > 6
    assert picks['more_daytime'] == 1  # unconstrained W maximum
    # Single point frontier: every dimension (including zero-span) maps to 1.0.
    single = [_FakeCandidate(saturated_a, (1,))]
    single_picks, single_obj, single_norm, single_dist = select_policy_picks_for(
        single, NEW_3D_POLICY)
    assert single_obj == [pytest.approx((6.0, 0.0, 100.0))]
    assert single_norm == [(1.0, 1.0, 1.0)]
    assert single_dist == [0.0]
    assert single_picks['balanced'] == 0
    assert single_picks['more_daytime'] == 0
    assert single_picks['less_fatigue'] == 0
    assert single_picks['reserve_first'] == 0


def test_zero_flexible_conflict_candidate_is_dominated_under_legacy_4d_objective():
    zero_flexible_conflict = _raw(
        w_eff=5.0, exceedance_hours=1.0, reserve_score_end=70.0,
        cpd_mean_hours=2.0, habit_deviation_hours=4.0,
        flexible_commitment_overlap_hours=0.0)
    smaller_habit_with_overlap = _raw(
        w_eff=5.0, exceedance_hours=1.0, reserve_score_end=70.0,
        cpd_mean_hours=2.0, habit_deviation_hours=1.0,
        flexible_commitment_overlap_hours=1.0)
    a = _FakeCandidate(zero_flexible_conflict, (1,))
    b = _FakeCandidate(smaller_habit_with_overlap, (2,))
    assert project_raw_metrics(zero_flexible_conflict, OLD_4D_POLICY)[3] == -4.0
    assert project_raw_metrics(smaller_habit_with_overlap, OLD_4D_POLICY)[3] == -2.0
    assert extract_frontier([a, b], OLD_4D_POLICY) == [b]
    assert extract_frontier([a, b], NEW_3D_POLICY) == [a, b]


def test_ordered_tolerance_pick_filters_exceedance_then_reserve_then_waking():
    # (W_eff, exceedance hours, reserve score)
    candidates = [
        _FakeCandidate(_raw(w_eff=10.0, exceedance_hours=0.0, reserve_score_end=80.0), (1,)),
        _FakeCandidate(_raw(w_eff=9.0, exceedance_hours=1.5, reserve_score_end=70.0), (2,)),
        _FakeCandidate(_raw(w_eff=8.0, exceedance_hours=2.0, reserve_score_end=95.0), (3,)),
        _FakeCandidate(_raw(w_eff=9.5, exceedance_hours=3.5, reserve_score_end=96.0), (4,)),
        _FakeCandidate(_raw(w_eff=11.0, exceedance_hours=2.2, reserve_score_end=93.0), (5,)),
    ]
    # tol_E=2.0 keeps candidates 1/2/3 (E<=2.0); max R in that set is 95,
    # tol_R=5 keeps only candidate 3 (R>=90), beating candidate 2's higher W.
    assert select_tolerance_pick(
        candidates, max_exceedance_tolerance_hours=2.0,
        reserve_loss_tolerance_points=5.0) == 2
    # tol_E=4.0 admits 4/5 too; max R is 96; R>=91 keeps 3/4/5 and max W
    # selects candidate 5 despite candidate 4 holding the reserve maximum.
    assert select_tolerance_pick(
        candidates, max_exceedance_tolerance_hours=4.0,
        reserve_loss_tolerance_points=5.0) == 4
    assert tolerance_pick_key(2.0, 5.0) == 'tolE2_tolR5'
    assert tolerance_pick_key(4.0, 5.5) == 'tolE4_tolR5.5'
    assert select_tolerance_pick(
        [], max_exceedance_tolerance_hours=2.0,
        reserve_loss_tolerance_points=5.0) is None
    for kwargs in (
            {'max_exceedance_tolerance_hours': -1.0,
             'reserve_loss_tolerance_points': 5.0},
            {'max_exceedance_tolerance_hours': 2.0,
             'reserve_loss_tolerance_points': -1.0},
            {'max_exceedance_tolerance_hours': float('nan'),
             'reserve_loss_tolerance_points': 5.0}):
        with pytest.raises(ValueError):
            select_tolerance_pick(candidates, **kwargs)


def test_old_and_new_policy_selection_is_deterministic_and_explicit():
    candidates = [
        _FakeCandidate(_raw(w_eff=8.0, exceedance_hours=2.0, reserve_score_end=60.0), (1,)),
        _FakeCandidate(_raw(w_eff=5.0, exceedance_hours=0.0, reserve_score_end=75.0), (2,)),
        _FakeCandidate(_raw(w_eff=6.0, exceedance_hours=1.0, reserve_score_end=95.0), (3,)),
    ]
    new_picks, _, _, _ = select_policy_picks_for(candidates, NEW_3D_POLICY)
    assert set(new_picks) == {'balanced', 'more_daytime', 'less_fatigue', 'reserve_first'}
    assert new_picks['more_daytime'] == 0
    assert new_picks['less_fatigue'] == 1
    assert new_picks['reserve_first'] == 2
    old_picks, _, _, _ = select_policy_picks_for(candidates, OLD_4D_POLICY)
    assert set(old_picks) == {'balanced', 'waking_first', 'recovery_first', 'habit_aligned'}


# ---------------------------------------------------------------------------
# Pipeline event_search seam tests (pure test doubles; no real ODE solve)
# ---------------------------------------------------------------------------

T0 = '2026-11-12T13:00:00Z'
HORIZON = 24.0


def _snapshot():
    return {
        'snapshot_id': 'pipeline-seam-test', 'revision': 1,
        'now_utc': T0, 'horizon_end_utc': '2026-11-13T13:00:00Z',
        'profile': {'home_timezone': 'UTC', 'habit_bed_local': '23:00',
                    'habit_wake_local': '07:00', 'sleep_need_hours': 8},
        'initial_state': {}, 'events': [],
    }


def _block(identifier, start_hour):
    return {
        'id': identifier,
        'start_utc': f'2026-11-12T{start_hour:02d}:00:00Z',
        'end_utc': f'2026-11-12T{start_hour + 8:02d}:00:00Z',
        'role': 'main',
        'timezone': 'UTC',
    }


def _fast_metrics(w, exceedance, reserve, cpd=1.0, habit=1.0, flexible=0.0):
    return EventSearchMetrics(
        w_eff=w, exceedance_hours=exceedance,
        reserve_score_end=reserve, cpd_mean_hours=cpd,
        habit_deviation_hours=habit,
        flexible_commitment_overlap_hours=flexible)


def _event_candidate(identifier, start_hour, metrics):
    blocks = (_block(identifier, start_hour),)
    start = start_hour * 3600 * 1_000_000
    end = (start_hour + 8) * 3600 * 1_000_000
    return EventCandidate(plan=((start, end),), blocks=blocks,
                          metrics=metrics, source='seed-test')


def _search_result(valid_pool, evaluations=17):
    return EventSearchResult(
        frontier=(), balanced=None, policy_picks={}, evaluations=evaluations,
        gate_passing_evaluations=len(valid_pool), failed_evaluations=0,
        elapsed_seconds=0.0, seed_count=1,
        operator_evaluations={'shift': 0, 'resize': 0,
                              'insert_delete': 8, 'split_merge': 0},
        operator_valid={'shift': 0, 'resize': 0,
                        'insert_delete': 8, 'split_merge': 0},
        max_evaluations=20, valid_pool=tuple(valid_pool),
        free_window_count=3)


def _report(raw, *, passed=True):
    return SimpleNamespace(
        waking_quality=SimpleNamespace(
            w_eff=raw.w_eff,
            supra_exceedance_hours=raw.exceedance_hours,
            supra_auc_ms_hours=raw.supra_auc_ms_hours,
            habit_deviation_hours=raw.habit_deviation_hours,
            flexible_commitment_overlap_hours=raw.flexible_commitment_overlap_hours,
            non_duty_awake_hours=raw.non_duty_awake_hours),
        recovery_curve=SimpleNamespace(
            reserve_score=[50.0, raw.reserve_score_end],
            d_bar_end=raw.d_bar_end),
        circadian_alignment=SimpleNamespace(
            mean_cpd_hours=raw.cpd_mean_hours,
            max_cpd_hours=raw.max_cpd_hours,
            days=[SimpleNamespace(x_hours=x, y_hours=y, cpd_hours=cpd)
                  for x, y, cpd in zip(raw.cpd_x_hours, raw.cpd_y_hours,
                                       raw.cpd_day_values_hours)]),
        validity_gate=SimpleNamespace(
            passed=passed,
            failure_reasons=([] if passed else [SimpleNamespace(code='sol_hard_gate')]),
        ))


def _install_event_search_doubles(monkeypatch, search_result, official_by_id):
    monkeypatch.setattr(pipeline_module, 'FastKernel', lambda *args, **kwargs: object())
    monkeypatch.setattr(pipeline_module, 'run_event_search',
                        lambda kernel, *, config=None: search_result)

    def fake_evaluate(snapshot, blocks, **kwargs):
        raw, passed = official_by_id[blocks[0]['id']]
        return _report(raw, passed=passed)

    monkeypatch.setattr(pipeline_module, 'evaluate_sleep_plan', fake_evaluate)


def test_default_is_enhanced_event_search_3d_and_explicit_default_matches(monkeypatch):
    from app.planner.pipeline import (DEFAULT_EVENT_SEARCH_CONFIG,
                                      PlannerExperimentConfig)
    assert PlannerExperimentConfig().search_backend == 'event_search'
    assert PlannerExperimentConfig().policy_version == 'new_3d'
    assert DEFAULT_EVENT_SEARCH_CONFIG.max_evaluations == 240
    assert DEFAULT_EVENT_SEARCH_CONFIG.window_anchored_seeds is True
    assert DEFAULT_EVENT_SEARCH_CONFIG.window_reanchor_moves is True
    assert DEFAULT_EVENT_SEARCH_CONFIG.clip_to_spontaneous is True
    assert DEFAULT_EVENT_SEARCH_CONFIG.max_proposals_per_parent == 20

    captured = []

    def fake_search(kernel, *, config=None):
        captured.append(config)
        return _search_result([], evaluations=0)

    monkeypatch.setattr(pipeline_module, 'FastKernel', lambda *a, **k: object())
    monkeypatch.setattr(pipeline_module, 'run_event_search', fake_search)
    implicit = plan_sleep_schedules(
        _snapshot(), reference_time_utc=T0, horizon_hours=HORIZON)
    explicit = plan_sleep_schedules(
        _snapshot(), reference_time_utc=T0, horizon_hours=HORIZON,
        experiment=PlannerExperimentConfig())
    assert captured == [DEFAULT_EVENT_SEARCH_CONFIG, DEFAULT_EVENT_SEARCH_CONFIG]
    assert explicit == implicit
    assert implicit.metadata['search_backend'] == 'event_search'
    assert implicit.metadata['event_search_max_evaluations'] == 240
    assert implicit.metadata['policy_selection'] == '3d_minmax_utopia_knee'
    assert implicit.metadata['policy_version'] == 'astra_3d'
    assert implicit.more_daytime is None and implicit.less_fatigue is None
    assert implicit.reserve_first is None and implicit.balanced is None
    # The archived beam + 4D path remains explicitly selectable only.
    legacy = PlannerExperimentConfig(search_backend='beam',
                                     policy_version='old_4d')
    assert legacy.search_backend == 'beam' and legacy.policy_version == 'old_4d'


def test_event_search_policy_recomputes_authoritative_frontier_on_ranking_flip(monkeypatch):
    from app.planner.pipeline import PlannerExperimentConfig
    # Fast metrics prefer A (W 9), then B (W 8), then C (W 7).
    a_fast = _fast_metrics(9.0, 0.0, 90.0)
    b_fast = _fast_metrics(8.0, 1.0, 80.0)
    c_fast = _fast_metrics(7.0, 2.0, 70.0)
    pool = [_event_candidate('a', 1, a_fast),
            _event_candidate('b', 3, b_fast),
            _event_candidate('c', 5, c_fast)]
    official_by_id = {
        # A passes fast gate but fails authoritative verification.
        'a': (_raw(w_eff=9.0, exceedance_hours=0.0, reserve_score_end=90.0), False),
        # Authoritative ordering flips: C now dominates B despite lower fast W.
        'b': (_raw(w_eff=4.0, exceedance_hours=3.0, reserve_score_end=40.0), True),
        'c': (_raw(w_eff=7.0, exceedance_hours=0.5, reserve_score_end=85.0), True),
    }
    _install_event_search_doubles(monkeypatch, _search_result(pool), official_by_id)
    result = plan_sleep_schedules(
        _snapshot(), reference_time_utc=T0, horizon_hours=HORIZON,
        max_evaluated_candidates=3,
        experiment=PlannerExperimentConfig(search_backend='event_search',
                                           policy_version='old_4d'))
    assert result.stats.evaluated_candidates == 3
    assert result.stats.invalid_candidates == 1
    assert result.stats.valid_candidates == 2
    assert result.stats.frontier_size == 1
    assert result.balanced is not None
    assert result.balanced.blocks[0]['id'] == 'c'
    assert result.waking_first is not None
    assert result.waking_first.blocks[0]['id'] == 'c'
    assert result.metadata['search_backend'] == 'event_search'
    assert result.metadata['event_search_evaluations'] == 17
    assert result.metadata['authoritative_reevaluations'] == 3
    diagnostics = result.metadata['event_search_diagnostics']['evaluated']
    assert [entry['validated'] for entry in diagnostics] == [False, True, True]
    assert diagnostics[1]['fast_metrics']['w_eff'] == 8.0
    assert diagnostics[1]['official_metrics']['w_eff'] == 4.0


def test_event_search_verification_failure_is_backfilled_in_deterministic_order(monkeypatch):
    from app.planner.pipeline import PlannerExperimentConfig
    pool = [_event_candidate('a', 1, _fast_metrics(9.0, 0.0, 90.0)),
            _event_candidate('b', 3, _fast_metrics(8.0, 1.0, 80.0)),
            _event_candidate('c', 5, _fast_metrics(7.0, 2.0, 70.0))]
    official_by_id = {
        'a': (_raw(w_eff=9.0, exceedance_hours=0.0, reserve_score_end=90.0), False),
        'b': (_raw(w_eff=8.0, exceedance_hours=1.0, reserve_score_end=80.0), True),
        'c': (_raw(w_eff=7.0, exceedance_hours=2.0, reserve_score_end=70.0), True),
    }
    _install_event_search_doubles(monkeypatch, _search_result(pool), official_by_id)
    result = plan_sleep_schedules(
        _snapshot(), reference_time_utc=T0, horizon_hours=HORIZON,
        max_evaluated_candidates=2,
        experiment=PlannerExperimentConfig(search_backend='event_search',
                                           policy_version='new_3d'))
    # Priority order starts with the 3D W-max / E-min / R-max extremes:
    # a fails authoritative verification, then b fills the budget slot.
    assert result.stats.evaluated_candidates == 2
    assert result.stats.invalid_candidates == 1
    assert result.stats.valid_candidates == 1
    assert result.balanced is not None
    assert result.balanced.blocks[0]['id'] == 'b'
    assert result.metadata['authoritative_reevaluations'] == 2


def test_event_search_new_3d_policy_exposes_three_lifestyle_picks(monkeypatch):
    from app.planner.pipeline import PlannerExperimentConfig
    # Three non-dominated 3D points:
    # a: max W, b: min exceedance, c: max reserve.
    pool = [_event_candidate('a', 1, _fast_metrics(8.0, 2.0, 60.0)),
            _event_candidate('b', 3, _fast_metrics(5.0, 0.0, 75.0)),
            _event_candidate('c', 5, _fast_metrics(6.0, 1.0, 95.0))]
    official_by_id = {
        'a': (_raw(w_eff=8.0, exceedance_hours=2.0, reserve_score_end=60.0), True),
        'b': (_raw(w_eff=5.0, exceedance_hours=0.0, reserve_score_end=75.0), True),
        'c': (_raw(w_eff=6.0, exceedance_hours=1.0, reserve_score_end=95.0), True),
    }
    _install_event_search_doubles(monkeypatch, _search_result(pool), official_by_id)
    result = plan_sleep_schedules(
        _snapshot(), reference_time_utc=T0, horizon_hours=HORIZON,
        max_evaluated_candidates=3,
        experiment=PlannerExperimentConfig(
            search_backend='event_search', policy_version='new_3d',
            tolerance_picks=((1.5, 5.0), (3.0, 10.0))))
    assert result.more_daytime.blocks[0]['id'] == 'a'
    assert result.less_fatigue.blocks[0]['id'] == 'b'
    assert result.reserve_first.blocks[0]['id'] == 'c'
    assert set(result.tolerance_picks) == {'tolE1.5_tolR5', 'tolE3_tolR10'}
    assert result.tolerance_picks['tolE1.5_tolR5'] is not None
    assert result.metadata['tolerance_picks']['tolE1.5_tolR5'][
        'exceedance_tolerance_hours'] == 1.5
    with pytest.raises(ValueError):
        PlannerExperimentConfig(policy_version='old_4d',
                                tolerance_picks=((1.0, 2.0),))
    # Legacy 4D named fields are not silently repurposed by the 3D policy.
    assert result.waking_first is None
    assert result.recovery_first is None
    assert result.habit_aligned is None
    assert result.balanced is not None
    assert result.metadata['policy_version'] == 'astra_3d'
    assert result.metadata['objective_dimension_count'] == 3
    assert result.metadata['objective_dimensions'] == (
        'off_duty_waking_quality', 'severe_fatigue_exceedance_hours',
        'reserve_score')
    assert set(result.metadata['lifestyle_picks']) == {
        'more_daytime', 'less_fatigue', 'reserve_first', 'balanced'}
    assert all(len(candidate.normalized_metrics) == 3
               for candidate in result.candidates)
    assert all(0.0 <= candidate.utopia_distance <= math.sqrt(3.0)
               for candidate in result.candidates)


def test_priority_order_size_and_stage3_truncation_use_deduplicated_length(monkeypatch):
    from app.planner.pipeline import PlannerExperimentConfig
    metrics = _fast_metrics(9.0, 0.0, 90.0)
    candidate = _event_candidate('a', 1, metrics)
    duplicate = EventCandidate(
        plan=candidate.plan, blocks=candidate.blocks,
        metrics=_fast_metrics(9.0, 0.0, 90.0), source='duplicate')
    pool = [candidate, duplicate, candidate]
    official_by_id = {
        'a': (_raw(w_eff=9.0, exceedance_hours=0.0, reserve_score_end=90.0), True),
    }
    _install_event_search_doubles(monkeypatch, _search_result(pool), official_by_id)
    result = plan_sleep_schedules(
        _snapshot(), reference_time_utc=T0, horizon_hours=HORIZON,
        max_evaluated_candidates=1,
        experiment=PlannerExperimentConfig(
            event_search=EventSearchConfig(max_evaluations=12)))
    assert result.stats.deduplicated_candidates == 1
    assert result.stats.stage3_truncated_count == 0
    assert result.metadata['event_search_valid_pool_size'] == 1
    assert result.metadata['event_search_diagnostics']['priority_order_size'] == 1
    assert result.stats.evaluated_candidates == 1
