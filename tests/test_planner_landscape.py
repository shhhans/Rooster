"""Contract and reprojection tests for the frozen SchedulingLandscape v1.

Covers:

- frozen contract validation (bands, attendance, reserved phase/change,
  extra fields, non-finite/out-of-range values);
- empty-landscape reproduction of the original raw 3D frontier and metrics;
- raw-view invariance under arbitrary legal landscapes, including malicious
  zero-density bands over difficult periods;
- night Band(density_pct=200) across 23:00 overriding the default 0% outside
  local 07:00-23:00, with zero-weight night fatigue still counted;
- the 甲/乙 dinner counterexample where the raw frontier eliminates 乙 but the
  intent view recovers and promotes 乙;
- the empty ``F ∩ C`` diagnostic path with per-condition excess vectors and
  mutually non-dominated relaxation suggestions.
"""
from copy import deepcopy
import inspect

import pytest

from app.evaluation import simulate_instinctive_schedule
from app.planner.event_search import EventSearchConfig, run_event_search
from app.planner.fast_kernel import FastKernel
from app.planner.landscape import (
    Attendance,
    Band,
    CandidateObservation,
    ChangeLimit,
    GeometryEvent,
    LandscapeGeometry,
    PhaseAt,
    SchedulingLandscape,
    SmoothPull,
    TAU_PRESETS,
    WakingSample,
    evaluate_waking_weight,
    geometry_from_kernel,
    observation_from_report,
    observations_from_event_search_pool,
    remove_pull,
    reproject_dual_views,
    reset_landscape,
    sample_landscape_window,
    smooth_pull_kernel,
    smooth_pull_membership,
    upsert_pull,
    validate_landscape,
)
from app.planner.pareto import NEW_3D_POLICY, extract_frontier

from tests.helpers.scenario_fixtures import (
    STEADY_DAY,
    load_scenario_fixture,
    planner_view,
)


HOUR_US = 3_600_000_000
MINUTE_US = 60_000_000
HORIZON_HOURS = 24
HORIZON_US = HORIZON_HOURS * HOUR_US


def _h(hours):
    return int(round(hours * HOUR_US))


def _m(minutes):
    return int(round(minutes * MINUTE_US))


def _geom(*, horizon_us=HORIZON_US, daytime=((_h(7), _h(23)),),
          duty=(), fixed=(), events=(), snapshot_id='test-snapshot'):
    return LandscapeGeometry(
        horizon_us=horizon_us,
        daytime_spans_us=tuple(daytime),
        duty_spans_us=tuple(duty),
        fixed_spans_us=tuple(fixed),
        events=tuple(events),
        snapshot_id=snapshot_id,
    )


def _obs(candidate_id, *, plan=((_h(1), _h(2)),), w_eff=5.0,
         exceedance=0.0, reserve=85.0, samples=(), gate_passed=True):
    return CandidateObservation(
        candidate_id=candidate_id,
        plan=tuple(plan),
        gate_passed=gate_passed,
        w_eff=w_eff,
        exceedance_hours=exceedance,
        reserve_score_end=reserve,
        samples=tuple(samples),
        source='test',
    )


@pytest.fixture(scope='module')
def real_pool():
    fixture = load_scenario_fixture(STEADY_DAY)
    snapshot = planner_view(fixture)
    t0 = snapshot['now_utc']
    horizon = float(fixture['horizon_hours'])
    instinctive = simulate_instinctive_schedule(
        deepcopy(snapshot), reference_time_utc=t0, horizon_hours=horizon)
    baseline = [dict(block) for block in instinctive.sleep_blocks]
    kernel = FastKernel(
        deepcopy(snapshot), reference_time_utc=t0, horizon_hours=horizon,
        enable_sleep_inertia=True)
    result = run_event_search(
        kernel, initial_blocks=[baseline],
        config=EventSearchConfig(max_evaluations=48))
    assert result.valid_pool
    geometry = geometry_from_kernel(kernel)
    observations = observations_from_event_search_pool(
        kernel, result.valid_pool)
    return {
        'snapshot': snapshot,
        'kernel': kernel,
        'result': result,
        'geometry': geometry,
        'observations': observations,
    }


# ---------------------------------------------------------------------------
# Frozen contract validation
# ---------------------------------------------------------------------------
def test_empty_landscape_reproduces_original_3d_frontier_and_metrics(real_pool):
    geometry = real_pool['geometry']
    observations = real_pool['observations']
    landscape = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id)
    projected = reproject_dual_views(observations, landscape, geometry)

    pool = list(real_pool['result'].valid_pool)
    expected = extract_frontier(pool, NEW_3D_POLICY)
    expected_plans = tuple(sorted(candidate.plan for candidate in expected))
    result_plans = tuple(sorted(item.plan for item in projected.raw_frontier))
    assert result_plans == expected_plans
    assert result_plans
    # The raw 3D frontier never reads the intent landscape (even the default
    # smooth baseline only affects the intent view).
    for entry in projected.entries:
        observation = next(
            item for item in observations
            if item.candidate_id == entry.candidate_id)
        assert entry.gate_passed is True
        assert entry.raw_objective == (
            observation.w_eff, -observation.exceedance_hours,
            observation.reserve_score_end)
        assert entry.intent_objective is not None
        assert entry.intent_objective[1:] == entry.raw_objective[1:]

    expected_metrics = {
        candidate.signature: tuple(float(value) for value in
                                   candidate.metrics.objective[:3])
        for candidate in expected
    }
    for observation in projected.raw_frontier:
        assert observation.plan in expected_metrics

    for plan, metrics in expected_metrics.items():
        candidate = next(item for item in pool if item.plan == plan)
        assert tuple(float(value) for value in
                     NEW_3D_POLICY.project(candidate.metrics)) == pytest.approx(
            metrics, abs=0.0)


def test_raw_view_is_strictly_invariant_under_malicious_landscape(real_pool):
    geometry = real_pool['geometry']
    observations = real_pool['observations']
    horizon = geometry.horizon_us
    empty = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id)
    baseline = reproject_dual_views(observations, empty, geometry)

    # Zero out the whole local daytime window across both 48 h days and push
    # the night to 200%: a hostile intent landscape.
    malicious = SchedulingLandscape(
        version=1,
        snapshot_id=geometry.snapshot_id,
        bands=(
            Band(0, _h(16), 0, 'zero-day-1'),
            Band(_h(16), _h(24), 200, 'night-1'),
            Band(_h(24), _h(40), 0, 'zero-day-2'),
            Band(_h(40), min(_h(48), horizon), 200, 'night-2'),
        ),
    )
    validate_landscape(malicious, geometry)
    hostile = reproject_dual_views(observations, malicious, geometry)

    assert hostile.raw_frontier_ids == baseline.raw_frontier_ids
    baseline_by_id = {entry.candidate_id: entry for entry in baseline.entries}
    hostile_by_id = {entry.candidate_id: entry for entry in hostile.entries}
    assert set(hostile_by_id) == set(baseline_by_id)
    for candidate_id, baseline_entry in baseline_by_id.items():
        assert hostile_by_id[candidate_id].raw_objective == \
            baseline_entry.raw_objective
        assert hostile_by_id[candidate_id].gate_passed == \
            baseline_entry.gate_passed


def test_band_contract_rejects_overlap_illegal_density_and_extra_fields():
    with pytest.raises(ValueError):
        Band(0, 10, 75, 'e')
    with pytest.raises(ValueError):
        Band(0, 10, 50.0, 'e')
    with pytest.raises(ValueError):
        Band(0, 10, True, 'e')
    with pytest.raises(ValueError):
        Band(0, 10, 100, '   ')
    with pytest.raises(ValueError):
        Band(10, 10, 100, 'e')
    with pytest.raises(ValueError):
        Band(-1, 10, 100, 'e')
    with pytest.raises(TypeError):
        Band(start_us=0, end_us=10, density_pct=100, evidence_id='e',
             extra_field=1)

    with pytest.raises(ValueError):
        SchedulingLandscape(
            version=1, snapshot_id='s',
            bands=(Band(0, _h(10), 100, 'a'), Band(_h(5), _h(15), 50, 'b')))
    # Adjacent half-open bands do not overlap and are canonicalized by start.
    adjacent = SchedulingLandscape(
        version=1, snapshot_id='s',
        bands=(Band(_h(10), _h(20), 50, 'b'), Band(0, _h(10), 100, 'a')))
    assert adjacent.bands == (
        Band(0, _h(10), 100, 'a'), Band(_h(10), _h(20), 50, 'b'))

    too_many = tuple(
        Band(i * HOUR_US, (i + 1) * HOUR_US, 100, f'e{i}') for i in range(17))
    with pytest.raises(ValueError):
        SchedulingLandscape(version=1, snapshot_id='s', bands=too_many)

    with pytest.raises(ValueError):
        SchedulingLandscape(version=1, snapshot_id='')  # blank snapshot id
    with pytest.raises(ValueError):
        SchedulingLandscape(version=2, snapshot_id='s')  # unsupported version
    with pytest.raises(TypeError):
        SchedulingLandscape(version=1, snapshot_id='s', extra_field=1)

    geometry = _geom()
    over_horizon = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        bands=(Band(0, HORIZON_US + 1, 100, 'e'),))
    with pytest.raises(ValueError):
        validate_landscape(over_horizon, geometry)


def test_attendance_contract_validation_and_exact_intersection():
    event = GeometryEvent('dinner', 'commitment', False, _h(10), _h(12))
    fixed = GeometryEvent('locked', 'commitment', True, _h(12), _h(13))
    duty = GeometryEvent('duty', 'duty', True, _h(13), _h(14))
    geometry = _geom(events=(event, fixed, duty))

    valid = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        attendance=(Attendance('dinner', 120, 'e1'),))
    assert validate_landscape(valid, geometry) is valid

    with pytest.raises(ValueError):
        validate_landscape(SchedulingLandscape(
            version=1, snapshot_id=geometry.snapshot_id,
            attendance=(Attendance('missing', 10, 'e'),)), geometry)
    with pytest.raises(ValueError):
        validate_landscape(SchedulingLandscape(
            version=1, snapshot_id=geometry.snapshot_id,
            attendance=(Attendance('locked', 0, 'e'),)), geometry)
    with pytest.raises(ValueError):
        validate_landscape(SchedulingLandscape(
            version=1, snapshot_id=geometry.snapshot_id,
            attendance=(Attendance('duty', 0, 'e'),)), geometry)
    with pytest.raises(ValueError):
        validate_landscape(SchedulingLandscape(
            version=1, snapshot_id=geometry.snapshot_id,
            attendance=(Attendance('dinner', 121, 'e'),)), geometry)
    with pytest.raises(ValueError):
        Attendance('dinner', -1, 'e')
    with pytest.raises(ValueError):
        Attendance('dinner', 10, '')
    with pytest.raises(ValueError):
        SchedulingLandscape(
            version=1, snapshot_id=geometry.snapshot_id,
            attendance=(Attendance('dinner', 10, 'e1'),
                        Attendance('dinner', 20, 'e2')))

    # One microsecond of overlap exceeds max_missed_min=0 exactly: no rounding
    # to whole minutes may relax the condition.
    exact_geometry = _geom(events=(
        GeometryEvent('dinner', 'commitment', False, _h(10), _h(11)),))
    exact = SchedulingLandscape(
        version=1, snapshot_id=exact_geometry.snapshot_id,
        attendance=(Attendance('dinner', 0, 'e'),))
    observation = _obs(
        'one-us', plan=((_h(10), _h(10) + 1),), w_eff=1.0)
    projected = reproject_dual_views([observation], exact, exact_geometry)
    assert projected.intent_eligible_ids == ()
    status = projected.entries[0].attendance[0]
    assert status.missed_us == 1
    assert status.excess_us == 1
    assert status.satisfied is False


def test_reserved_phase_and_change_are_explicitly_unsupported():
    geometry = _geom()
    phased = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        phase=(PhaseAt(0, 0, 60, 'e'),))
    with pytest.raises(NotImplementedError, match='phase'):
        validate_landscape(phased, geometry)
    with pytest.raises(NotImplementedError, match='phase'):
        reproject_dual_views([], phased, geometry)

    changed = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        change=ChangeLimit('accepted-plan', 30, 'e'))
    with pytest.raises(NotImplementedError, match='change'):
        validate_landscape(changed, geometry)
    with pytest.raises(NotImplementedError, match='change'):
        reproject_dual_views([], changed, geometry)

    with pytest.raises(ValueError):
        PhaseAt(0, 20, 10, 'e')  # low > high
    with pytest.raises(ValueError):
        PhaseAt(0, 0, 1440, 'e')  # width not < 1440
    with pytest.raises(ValueError):
        ChangeLimit('', 10, 'e')
    with pytest.raises(ValueError):
        ChangeLimit('plan', -1, 'e')


def test_observation_and_sample_reject_nonfinite_and_out_of_range():
    with pytest.raises(ValueError):
        WakingSample(0, HOUR_US, float('nan'))
    with pytest.raises(ValueError):
        WakingSample(0, HOUR_US, float('inf'))
    with pytest.raises(ValueError):
        WakingSample(0, HOUR_US, -1.0)
    with pytest.raises(ValueError):
        _obs('bad', w_eff=float('nan'))
    with pytest.raises(ValueError):
        _obs('bad', exceedance=float('inf'))
    with pytest.raises(ValueError):
        _obs('bad', reserve=100.1)
    with pytest.raises(ValueError):
        _obs('bad', reserve=-0.1)
    geometry = _geom()
    with pytest.raises(ValueError):
        reproject_dual_views([_obs('out', plan=((_h(23), _h(25)),))],
                             SchedulingLandscape(1, geometry.snapshot_id),
                             geometry)


# ---------------------------------------------------------------------------
# Preference-weighted intent projection
# ---------------------------------------------------------------------------
def test_night_dinner_band_overrides_default_zero_and_fatigue_stays_counted():
    geometry = _geom(daytime=((_h(7), _h(23)),))
    landscape = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        bands=(Band(_h(23), _h(24), 200, 'late-dinner'),))
    # 22:00-23:00 is default daytime 100%; 23:00-24:00 is overridden to 200%.
    late = _obs(
        'late', w_eff=1.0, exceedance=0.5, reserve=80.0,
        samples=(WakingSample(_h(22), _h(24), 250.0),))
    # A fresh sample interval spans 22:30-23:30 crossing the 23:00 boundary.
    crossing = _obs(
        'crossing', w_eff=0.5, exceedance=0.25, reserve=75.0,
        samples=(WakingSample(_h(22) + _m(30), _h(24) - _m(30), 250.0),))
    # Severe fatigue during a zero-weight night window is still counted from
    # the objective raw exceedance, not dropped with the zero density.
    night_fatigue = _obs(
        'night-fatigue', w_eff=0.0, exceedance=0.75, reserve=90.0,
        samples=(WakingSample(_h(1), _h(2), 420.0),))
    projected = reproject_dual_views(
        [late, crossing, night_fatigue], landscape, geometry)
    entries = {entry.candidate_id: entry for entry in projected.entries}

    assert entries['late'].raw_objective == (1.0, -0.5, 80.0)
    # 22:00-23:00 now uses the smooth daytime edge (slightly under 100%),
    # while the 23:00-24:00 band override stays at 200%.
    assert entries['late'].intent_objective == pytest.approx(
        (2.7344121876, -0.5, 80.0), abs=1e-4)
    assert entries['crossing'].intent_objective == pytest.approx(
        (1.3161554142, -0.25, 75.0), abs=1e-4)
    assert entries['night-fatigue'].intent_objective == pytest.approx(
        (6e-6, -0.75, 90.0), abs=1e-4)
    assert entries['night-fatigue'].raw_objective == (0.0, -0.75, 90.0)
    assert set(projected.intent_frontier_ids) == {
        'late', 'crossing', 'night-fatigue'}


def test_dinner_counterexample_recovers_yi_only_in_intent_view():
    geometry = _geom(daytime=((_h(7), _h(23)),))
    landscape = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        bands=(
            Band(_h(7), _h(18), 50, 'ordinary-50'),
            Band(_h(18), _h(21), 200, 'dinner-200'),
        ))
    jia = _obs(
        '甲', w_eff=5.0, exceedance=20.0 / 60.0, reserve=85.0,
        samples=(WakingSample(_h(8), _h(13), 250.0),))
    yi = _obs(
        '乙', w_eff=4.0, exceedance=20.0 / 60.0, reserve=85.0,
        samples=(WakingSample(_h(8), _h(11), 250.0),
                 WakingSample(_h(19), _h(20), 250.0)))
    projected = reproject_dual_views([jia, yi], landscape, geometry)
    entries = {entry.candidate_id: entry for entry in projected.entries}

    # Raw view: 甲 (5, -1/3, 85) dominates 乙 (4, -1/3, 85).
    assert entries['甲'].raw_objective == (5.0, -20.0 / 60.0, 85.0)
    assert entries['乙'].raw_objective == (4.0, -20.0 / 60.0, 85.0)
    assert projected.raw_frontier_ids == ('甲',)

    # Intent view: 甲 = 5*0.5 = 2.5; 乙 = 3*0.5 + 1*2 = 3.5 -> 乙 wins.
    assert entries['甲'].intent_objective == pytest.approx(
        (2.5, -20.0 / 60.0, 85.0))
    assert entries['乙'].intent_objective == pytest.approx(
        (3.5, -20.0 / 60.0, 85.0))
    assert projected.intent_frontier_ids == ('乙',)
    assert projected.intent_frontier[0].candidate_id == '乙'


def test_zero_opportunity_window_disables_first_dimension_with_warning():
    geometry = _geom(daytime=((_h(7), _h(23)),))
    landscape = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        bands=(Band(0, HORIZON_US, 0, 'blackout'),))
    first = _obs(
        'first', w_eff=5.0, exceedance=0.2, reserve=80.0,
        samples=(WakingSample(_h(8), _h(13), 250.0),))
    second = _obs(
        'second', w_eff=9.0, exceedance=0.2, reserve=80.0,
        samples=(WakingSample(_h(8), _h(13), 250.0),))
    projected = reproject_dual_views([first, second], landscape, geometry)

    assert projected.zero_opportunity_window is True
    assert projected.first_dimension_disabled is True
    assert projected.warnings
    assert 'zero opportunity window' in projected.warnings[0]
    entries = {entry.candidate_id: entry for entry in projected.entries}
    assert entries['first'].intent_objective[0] == 0.0
    assert entries['second'].intent_objective[0] == 0.0
    # Raw metrics and raw selection remain untouched.
    assert entries['first'].raw_objective == (5.0, -0.2, 80.0)
    assert entries['second'].raw_objective == (9.0, -0.2, 80.0)
    assert projected.raw_frontier_ids == ('second',)
    # With the first dimension explicitly disabled, the tie on the remaining
    # dimensions leaves both candidates undominated instead of claiming a
    # preference-weighted winner.
    assert set(projected.intent_frontier_ids) == {'first', 'second'}


def test_attendance_filters_intent_candidates_before_dominance():
    geometry = _geom(events=(
        GeometryEvent('dinner', 'commitment', False, _h(10), _h(11)),))
    landscape = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        attendance=(Attendance('dinner', 20, 'must-attend'),))
    satisfies = _obs(
        'satisfies', plan=((_h(10), _h(10) + _m(15)),),
        w_eff=3.0, exceedance=0.1, reserve=80.0)
    fails = _obs(
        'fails', plan=((_h(10), _h(10) + _m(25)),),
        w_eff=9.0, exceedance=0.1, reserve=80.0)
    projected = reproject_dual_views([satisfies, fails], landscape, geometry)

    assert projected.raw_frontier_ids == ('fails',)
    assert projected.intent_eligible_ids == ('satisfies',)
    assert projected.intent_frontier_ids == ('satisfies',)
    entries = {entry.candidate_id: entry for entry in projected.entries}
    assert entries['fails'].satisfies_attendance is False
    assert entries['fails'].intent_eligible is False
    assert entries['fails'].intent_objective is not None


def test_empty_intent_feasible_set_returns_excess_vectors_and_suggestions():
    geometry = _geom(events=(
        GeometryEvent('lunch', 'commitment', False, _h(10), _h(11)),
        GeometryEvent('dinner', 'commitment', False, _h(12), _h(13)),
    ))
    landscape = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        attendance=(
            Attendance('lunch', 20, 'e-lunch'),
            Attendance('dinner', 20, 'e-dinner'),
        ))
    lunch_over = _obs(
        'lunch-over', plan=((_h(10), _h(10) + _m(25)),),
        w_eff=5.0, exceedance=0.1, reserve=90.0)
    dinner_over = _obs(
        'dinner-over', plan=((_h(12), _h(12) + _m(25)),),
        w_eff=4.0, exceedance=0.1, reserve=90.0)
    both_worse = _obs(
        'both-worse', plan=((_h(10), _h(10) + _m(40)),
                            (_h(12), _h(12) + _m(40))),
        w_eff=8.0, exceedance=0.1, reserve=90.0)
    projected = reproject_dual_views(
        [lunch_over, dinner_over, both_worse], landscape, geometry)

    assert projected.intent_eligible_ids == ()
    assert projected.intent_frontier == ()
    assert projected.intent_frontier_ids == ()
    assert projected.intent_failure_reason == \
        'no_attendance_satisfying_physically_valid_candidates'
    # No silent downgrade: raw view is still reported independently.
    assert projected.raw_frontier_ids == ('both-worse',)

    entries = {entry.candidate_id: entry for entry in projected.entries}
    assert entries['lunch-over'].raw_objective == (5.0, -0.1, 90.0)
    assert tuple(status.missed_minutes for status in
                 entries['lunch-over'].attendance) == pytest.approx((25.0, 0.0))
    assert tuple(status.excess_minutes for status in
                 entries['lunch-over'].attendance) == pytest.approx((5.0, 0.0))
    assert tuple(status.excess_minutes for status in
                 entries['dinner-over'].attendance) == pytest.approx((0.0, 5.0))
    assert tuple(status.excess_minutes for status in
                 entries['both-worse'].attendance) == pytest.approx((20.0, 20.0))

    suggestions = projected.relaxation_suggestions
    assert {item.candidate_id for item in suggestions} == {
        'lunch-over', 'dinner-over'}
    by_id = {item.candidate_id: item for item in suggestions}
    assert by_id['lunch-over'].excess_minutes == pytest.approx((5.0, 0.0))
    assert by_id['lunch-over'].required_max_missed_min == (25, 0)
    assert by_id['dinner-over'].excess_minutes == pytest.approx((0.0, 5.0))
    assert by_id['dinner-over'].required_max_missed_min == (0, 25)


def test_report_adapter_preserves_raw_metrics_and_samples():
    from types import SimpleNamespace

    sample = SimpleNamespace(
        start_utc='2026-01-01T01:00:00Z',
        end_utc='2026-01-01T01:15:00Z',
        rt_ms=290.0,
    )
    report = SimpleNamespace(
        validity_gate=SimpleNamespace(passed=True),
        waking_quality=SimpleNamespace(
            w_eff=1.5,
            supra_exceedance_hours=0.25,
            awake_rt_samples=(sample,),
        ),
        recovery_curve=SimpleNamespace(reserve_score=[50.0, 88.0]),
    )
    observation = observation_from_report(
        report,
        candidate_id='report-plan',
        blocks=({
            'id': 'b', 'start_utc': '2026-01-01T00:00:00Z',
            'end_utc': '2026-01-01T01:00:00Z',
        },),
        reference_time_utc='2026-01-01T00:00:00Z',
    )
    assert observation.w_eff == 1.5
    assert observation.exceedance_hours == 0.25
    assert observation.reserve_score_end == 88.0
    assert observation.plan == ((0, HOUR_US),)
    assert observation.samples == (
        WakingSample(HOUR_US, HOUR_US + 15 * MINUTE_US, 290.0),)


# ---------------------------------------------------------------------------
# Continuous SmoothPull Waking Landscape
# ---------------------------------------------------------------------------
def test_smooth_pull_contract_validation_and_landscape_bounds():
    pull = SmoothPull(_h(1), _h(3), _m(30), 150.0, 'evening',
                      pull_id='evening-pull', inferred=True)
    assert pull.target_pct == 150.0 and pull.inferred is True
    assert pull.pull_id == 'evening-pull'
    with pytest.raises(ValueError):
        SmoothPull(_h(3), _h(1), _m(30), 100.0, 'e', 'p')
    with pytest.raises(ValueError):
        SmoothPull(_h(1), _h(3), 0, 100.0, 'e', 'p')
    with pytest.raises(ValueError):
        SmoothPull(_h(1), _h(3), -1, 100.0, 'e', 'p')
    for bad_target in (-0.1, 200.1, float('nan'), float('inf'), True):
        with pytest.raises(ValueError):
            SmoothPull(_h(1), _h(3), _m(30), bad_target, 'e', 'p')
    with pytest.raises(ValueError):
        SmoothPull(_h(1), _h(3), _m(30), 100.0, 'e', 'p', inferred=1)
    with pytest.raises(ValueError):
        SmoothPull(_h(1), _h(3), _m(30), 100.0, '  ', 'p')
    with pytest.raises(ValueError):
        SmoothPull(_h(1), _h(3), _m(30), 100.0, 'e', '  ')
    with pytest.raises(TypeError):
        SmoothPull(_h(1), _h(3), _m(30), 100.0, 'e', extra=1)
    with pytest.raises(TypeError):
        SmoothPull(_h(1), _h(3), _m(30), 100.0, 'e')  # pull_id is required

    geometry = _geom()
    landscape = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        pulls=(SmoothPull(_h(2), _h(4), _m(30), 120.0, 'b', 'b-pull'),
               SmoothPull(_h(1), _h(3), _m(20), 80.0, 'a', 'a-pull')))
    assert landscape.baseline_mode == 'local_daytime'
    assert landscape.edge_tau_hours == 0.45
    # Canonical pull ordering, immutable contract.
    assert landscape.pulls[0].evidence_id == 'a'
    with pytest.raises(ValueError):
        SchedulingLandscape(version=1, snapshot_id=geometry.snapshot_id,
                            baseline_mode='body_clock')
    with pytest.raises(ValueError):
        SchedulingLandscape(version=1, snapshot_id=geometry.snapshot_id,
                            edge_tau_hours=0.0)
    with pytest.raises(ValueError):
        SchedulingLandscape(version=1, snapshot_id=geometry.snapshot_id,
                            pulls=[SmoothPull(_h(1), _h(3), _m(30), 100, 'e',
                                              'p')])
    with pytest.raises(ValueError):
        SchedulingLandscape(
            version=1, snapshot_id=geometry.snapshot_id,
            pulls=(SmoothPull(_h(1), _h(3), _m(30), 100.0, 'e', 'dup'),
                   SmoothPull(_h(2), _h(4), _m(30), 100.0, 'e', 'dup')))
    over = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        pulls=(SmoothPull(0, HORIZON_US + 1, _m(30), 100.0, 'over', 'over'),))
    with pytest.raises(ValueError):
        validate_landscape(over, geometry)
    # Pulls coexist with bands, attendance and the explicit phase/change rejection.
    mixed = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        bands=(Band(0, _h(6), 50, 'band'),),
        pulls=(SmoothPull(_h(1), _h(3), _m(30), 150.0, 'pull', 'pull'),))
    assert validate_landscape(mixed, geometry) is mixed


def test_smooth_pull_width_and_slope_are_decoupled():
    start, end = _h(8), _h(14)
    mid = (start + end) // 2
    for tau in (_m(5), _m(30), _h(2)):
        pull = SmoothPull(start, end, tau, 200.0, 'p', 'p')
        assert smooth_pull_kernel(pull, mid) == pytest.approx(1.0, abs=1e-12)
    # Same width/centre, different slope tau: both peak at 1 at the midpoint
    # but the gentler slope spreads weight farther toward the edges.
    steep = SmoothPull(start, end, _m(5), 200.0, 'steep', 'steep')
    gentle = SmoothPull(start, end, _h(2), 200.0, 'gentle', 'gentle')
    probe = start + _m(20)
    assert smooth_pull_kernel(steep, probe) > smooth_pull_kernel(gentle, probe)
    assert smooth_pull_kernel(steep, mid) == smooth_pull_kernel(gentle, mid) == 1.0
    # Width changes while slope stays fixed: each primitive still peaks at its
    # own midpoint with 1, and a narrow pull differs from a wide one.
    narrow = SmoothPull(_h(10), _h(12), _m(30), 200.0, 'narrow', 'narrow')
    wide = SmoothPull(_h(8), _h(14), _m(30), 200.0, 'wide', 'wide')
    assert smooth_pull_kernel(narrow, _h(11)) == pytest.approx(1.0)
    assert smooth_pull_kernel(wide, _h(11)) == pytest.approx(1.0)
    assert smooth_pull_kernel(narrow, _h(9)) != smooth_pull_kernel(wide, _h(9))
    # The kernel remains bounded and smooth across the horizon.
    for at_us in range(0, HORIZON_US + 1, _m(15)):
        for pull in (steep, gentle, narrow, wide):
            value = smooth_pull_kernel(pull, at_us)
            assert 0.0 <= value <= 1.0


def test_single_pull_exact_degeneration_and_no_pull_passthrough():
    pull = SmoothPull(_h(9), _h(13), _m(45), 140.0, 'single', 'single')
    assert evaluate_waking_weight(_h(11), (), baseline_pct=100.0) == 100.0
    assert smooth_pull_membership((), _h(11)) == 0.0
    for at_us in range(_h(8), _h(14), _m(20)):
        g = smooth_pull_kernel(pull, at_us)
        expected = (1.0 - g) * 25.0 + g * 140.0
        assert smooth_pull_membership((pull,), at_us) == pytest.approx(g)
        assert evaluate_waking_weight(
            at_us, (pull,), 25.0) == pytest.approx(expected, abs=1e-12)
    landscape = SchedulingLandscape(version=1, snapshot_id='s', pulls=(pull,))
    geometry = _geom()
    assert evaluate_waking_weight(_h(11), landscape, geometry) == pytest.approx(
        140.0, abs=1e-12)


def test_evaluate_waking_weight_rejects_conflicting_dropped_arguments():
    geometry = _geom(daytime=((_h(7), _h(23)),))
    pull = SmoothPull(_h(8), _h(12), _m(30), 200.0, 'morning', 'morning')
    pulls = (pull,)
    landscape = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id, pulls=pulls)
    night_us = _h(3)
    expected_landscape = evaluate_waking_weight(night_us, landscape, geometry)
    assert evaluate_waking_weight(
        night_us, landscape, geometry=geometry) == pytest.approx(
            expected_landscape, abs=0.0)
    # Landscape terrain cannot be combined with a numeric baseline: the
    # geometry/baseline inputs are never silently dropped.
    for call in (
            lambda: evaluate_waking_weight(night_us, landscape, 50.0),
            lambda: evaluate_waking_weight(night_us, landscape, baseline_pct=50.0),
            lambda: evaluate_waking_weight(night_us, landscape, base_pct=50.0),
            lambda: evaluate_waking_weight(night_us, landscape, geometry,
                                           base_pct=50.0),
            lambda: evaluate_waking_weight(night_us, landscape, geometry=geometry,
                                           baseline_pct=50.0),
            lambda: evaluate_waking_weight(night_us, landscape, geometry,
                                           geometry=geometry)):
        with pytest.raises(TypeError):
            call()
    # Normal sequence-pull calls are unchanged, while conflicting baseline or
    # geometry arguments are rejected instead of being ignored.
    day_us = _h(9)
    assert evaluate_waking_weight(day_us, pulls, 75.0) == pytest.approx(
        evaluate_waking_weight(day_us, pulls, base_pct=75.0), abs=0.0)
    assert evaluate_waking_weight(day_us, (), 100.0) == 100.0
    assert evaluate_waking_weight(day_us, pulls, geometry) == pytest.approx(
        evaluate_waking_weight(day_us, pulls, geometry=geometry), abs=0.0)
    for call in (
            lambda: evaluate_waking_weight(day_us, pulls, 75.0, geometry=geometry),
            lambda: evaluate_waking_weight(day_us, pulls, geometry, base_pct=50.0),
            lambda: evaluate_waking_weight(day_us, pulls, 50.0, base_pct=60.0),
            lambda: evaluate_waking_weight(day_us, pulls, geometry,
                                           geometry=geometry)):
        with pytest.raises(TypeError):
            call()


def test_multiple_pulls_compose_commutatively_and_stay_strictly_bounded():
    pulls = (
        SmoothPull(_h(1), _h(5), _m(30), 200.0, 'night-raise', 'night-raise'),
        SmoothPull(_h(4), _h(9), _m(60), 0.0, 'morning-dig', 'morning-dig'),
        SmoothPull(_h(10), _h(16), _m(45), 130.0, 'midday', 'midday'),
        SmoothPull(_h(18), _h(22), _m(90), 35.0, 'evening', 'evening'),
    )
    permutations = (pulls, tuple(reversed(pulls)),
                    (pulls[2], pulls[0], pulls[3], pulls[1]))
    for at_us in range(0, HORIZON_US + 1, _m(15)):
        values = [evaluate_waking_weight(at_us, order, 75.0)
                  for order in permutations]
        assert values[0] == pytest.approx(values[1], abs=1e-12)
        assert values[0] == pytest.approx(values[2], abs=1e-12)
        assert 0.0 <= values[0] <= 200.0
        membership = smooth_pull_membership(pulls, at_us)
        assert 0.0 <= membership <= 1.0


def test_pulls_raise_night_valley_and_dig_daytime_valley_without_negative_weight():
    geometry = _geom(daytime=((_h(7), _h(23)),))
    night_pull = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        pulls=(SmoothPull(_h(1), _h(4), _m(30), 200.0, 'night-activity',
                          'night-activity'),))
    # Midnight-04:00 is baseline 0%; the pull midpoint reaches exactly 200%.
    assert evaluate_waking_weight(_h(2) + _m(30), night_pull, geometry) == \
        pytest.approx(200.0, abs=1e-12)
    assert evaluate_waking_weight(_h(2) + _m(30), (), baseline_pct=0.0) == 0.0

    for target in (30.0, 0.0):
        day_pull = SchedulingLandscape(
            version=1, snapshot_id=geometry.snapshot_id,
            pulls=(SmoothPull(_h(11), _h(15), _m(30), target, 'day-dig',
                              'day-dig'),))
        assert evaluate_waking_weight(_h(13), day_pull, geometry) == \
            pytest.approx(target, abs=1e-12)
        for at_us in range(_h(7), _h(23), _m(30)):
            weight = evaluate_waking_weight(at_us, day_pull, geometry)
            assert 0.0 <= weight <= 200.0
    # Strict numerical bounds even with extreme overlapping bounded targets.
    extremes = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        pulls=(
            SmoothPull(_h(8), _h(16), _m(15), 200.0, 'max', 'max'),
            SmoothPull(_h(10), _h(14), _m(180), 0.0, 'zero', 'zero'),
            SmoothPull(0, HORIZON_US, _m(60), 199.9, 'wide-high', 'wide-high'),
        ))
    for at_us in range(0, HORIZON_US + 1, _m(10)):
        assert 0.0 <= evaluate_waking_weight(at_us, extremes, geometry) <= 200.0


def test_pulls_reprojection_changes_only_intent_and_preserves_raw_3d_metrics():
    geometry = _geom(daytime=((_h(7), _h(23)),))
    pulls = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        pulls=(SmoothPull(_h(8), _h(12), _m(30), 200.0, 'morning', 'morning'),
               SmoothPull(_h(18), _h(22), _m(60), 0.0, 'evening-dig',
                          'evening-dig')))
    early = _obs('early', w_eff=2.0, exceedance=0.25, reserve=80.0,
                 samples=(WakingSample(_h(9), _h(11), 250.0),))
    evening = _obs('evening', w_eff=0.5, exceedance=0.25, reserve=80.0,
                   samples=(WakingSample(_h(19) + _m(45),
                                         _h(20) + _m(15), 250.0),))
    baseline = reproject_dual_views([early, evening], SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id), geometry)
    projected = reproject_dual_views([early, evening], pulls, geometry)

    baseline_entries = {e.candidate_id: e for e in baseline.entries}
    entries = {e.candidate_id: e for e in projected.entries}
    for candidate_id in ('early', 'evening'):
        # Raw 3D objective and gate are untouched by the continuous terrain.
        assert entries[candidate_id].raw_objective == \
            baseline_entries[candidate_id].raw_objective
        assert entries[candidate_id].intent_objective[1] == \
            baseline_entries[candidate_id].raw_objective[1]
        assert entries[candidate_id].intent_objective[2] == \
            baseline_entries[candidate_id].raw_objective[2]
    assert projected.raw_frontier_ids == baseline.raw_frontier_ids
    # The morning peak dominates intent while the evening valley loses weight.
    assert entries['early'].intent_objective[0] > entries['evening'].intent_objective[0]
    assert entries['early'].intent_objective[0] > baseline_entries['early'].intent_objective[0]
    assert entries['evening'].intent_objective[0] < baseline_entries['evening'].intent_objective[0]
    assert entries['evening'].intent_objective[0] > 0.0


def test_zero_weight_pull_period_still_counts_severe_fatigue_exceedance():
    geometry = _geom(daytime=((_h(7), _h(23)),))
    landscape = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        bands=(Band(0, HORIZON_US, 0, 'blackout'),),
        pulls=(SmoothPull(0, HORIZON_US, _h(6), 0.0, 'zero-all',
                          'zero-all'),))
    # Daytime 100% dug to target 0% at the pull midpoint is exact zero weight.
    assert evaluate_waking_weight(_h(12), landscape, geometry) == 0.0
    observation = _obs(
        'fatigue-in-zero', w_eff=7.0, exceedance=1.25, reserve=90.0,
        samples=(WakingSample(_h(9), _h(12), 380.0),))
    projected = reproject_dual_views([observation], landscape, geometry)
    entry = projected.entries[0]
    assert entry.raw_objective == (7.0, -1.25, 90.0)
    assert entry.intent_objective[0] == pytest.approx(0.0, abs=1e-9)
    assert entry.intent_objective[1] == pytest.approx(-1.25)
    assert entry.intent_objective[2] == 90.0
    assert projected.zero_opportunity_window is True
    assert projected.first_dimension_disabled is True


def test_home_daytime_baseline_mode_uses_home_spans():
    geometry = LandscapeGeometry(
        horizon_us=HORIZON_US,
        daytime_spans_us=((_h(7), _h(23)),),
        home_daytime_spans_us=((_h(1), _h(5)),),
        snapshot_id='home-baseline')
    local = SchedulingLandscape(
        version=1, snapshot_id='home-baseline', baseline_mode='local_daytime')
    home = SchedulingLandscape(
        version=1, snapshot_id='home-baseline', baseline_mode='home_daytime')
    # Smooth daytime baseline: deep night approaches 0% (tail < 0.01%), midday
    # daytime is 100%, and home wall-clock daytime is shifted accordingly.
    assert evaluate_waking_weight(_h(2), local, geometry) == pytest.approx(
        0.0, abs=0.01)
    assert evaluate_waking_weight(_h(12), local, geometry) == pytest.approx(
        100.0, abs=0.01)
    assert evaluate_waking_weight(_h(12), home, geometry) == pytest.approx(
        0.0, abs=0.01)
    assert evaluate_waking_weight(_h(2), home, geometry) > 80.0
    assert evaluate_waking_weight(_h(3), home, geometry) == pytest.approx(
        100.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Smooth baseline continuity, pull CRUD reversibility and 15-min sampling
# ---------------------------------------------------------------------------
def test_smooth_baseline_is_continuous_and_never_drifts_raw_w_eff(real_pool):
    local_geometry = _geom(daytime=((_h(7), _h(23)),))
    smooth = SchedulingLandscape(
        version=1, snapshot_id=local_geometry.snapshot_id,
        edge_tau_hours=0.45)
    assert TAU_PRESETS == {
        'sharp': 0.25, 'medium': 0.50, 'gentle': 1.20}

    # Continuous double-Sigmoid transition across the 07:00 edge (no jump).
    edge_before = evaluate_waking_weight(_h(7) - _m(1), smooth, local_geometry)
    edge_at = evaluate_waking_weight(_h(7), smooth, local_geometry)
    edge_after = evaluate_waking_weight(_h(7) + _m(1), smooth, local_geometry)
    assert 0.0 < edge_before < edge_at < edge_after < 100.0
    assert abs(edge_after - edge_before) < 5.0
    assert evaluate_waking_weight(_h(15), smooth, local_geometry) == \
        pytest.approx(100.0, abs=1e-6)
    assert evaluate_waking_weight(_h(3), smooth, local_geometry) == \
        pytest.approx(0.0, abs=0.05)
    # Steeper edge_tau_hours produces a sharper transition, but stays smooth.
    sharper = SchedulingLandscape(
        version=1, snapshot_id=local_geometry.snapshot_id,
        edge_tau_hours=0.1)
    assert evaluate_waking_weight(_h(6) + _m(30), sharper, local_geometry) < \
        evaluate_waking_weight(_h(6) + _m(30), smooth, local_geometry)

    # Raw view and raw kernel W_eff are strictly untouched by the intent
    # baseline: every raw objective stays the original step-based measurement.
    geometry = real_pool['geometry']
    raw_landscape = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id)
    observations = real_pool['observations']
    projected = reproject_dual_views(observations, raw_landscape, geometry)
    for entry in projected.entries:
        observation = next(
            item for item in observations
            if item.candidate_id == entry.candidate_id)
        assert entry.raw_objective == (
            observation.w_eff, -observation.exceedance_hours,
            observation.reserve_score_end)
        fresh = real_pool['kernel'].evaluate(
            [dict(block) for block in _plan_blocks(
                real_pool['result'].valid_pool, observation.plan)])
        assert fresh.w_eff == pytest.approx(observation.w_eff, abs=1e-12)


def _plan_blocks(pool, plan):
    for candidate in pool:
        if candidate.plan == plan:
            return candidate.blocks
    raise AssertionError(f'plan {plan!r} not in pool')


def test_upsert_pull_replaces_in_place_and_remove_pull_is_exactly_reversible():
    geometry = _geom(daytime=((_h(7), _h(23)),))
    first = SmoothPull(_h(9), _h(12), _m(30), 140.0, 'e1', 'pull-a')
    second = SmoothPull(_h(14), _h(17), _m(60), 30.0, 'e2', 'pull-b')
    base = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id, pulls=(first, second))
    assert len(base.pulls) == 2

    replacement = SmoothPull(_h(10), _h(14), _m(15), 180.0, 'e3', 'pull-a')
    updated = upsert_pull(base, replacement)
    assert len(updated.pulls) == 2
    assert {pull.pull_id for pull in updated.pulls} == {'pull-a', 'pull-b'}
    assert next(pull for pull in updated.pulls
                if pull.pull_id == 'pull-a') == replacement
    assert updated == SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        pulls=(replacement, second))
    at_mid = _h(12)
    single_replacement = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id, pulls=(replacement,))
    assert evaluate_waking_weight(at_mid, single_replacement, geometry) == \
        pytest.approx(180.0, abs=1e-9)
    assert evaluate_waking_weight(at_mid, updated, geometry) > \
        evaluate_waking_weight(at_mid, base, geometry)

    # New id appends; removal restores the exact pure baseline with zero
    # residual pull contribution at every 15-minute sample.
    appended = upsert_pull(
        updated, SmoothPull(_h(18), _h(20), _m(45), 200.0, 'e4', 'pull-c'))
    assert len(appended.pulls) == 3
    removed = remove_pull(remove_pull(remove_pull(appended, 'pull-c'),
                                      'pull-a'), 'pull-b')
    assert removed.pulls == ()
    pure = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id)
    samples = sample_landscape_window(
        removed, geometry, 0, HORIZON_US, step_minutes=15)
    pure_samples = sample_landscape_window(
        pure, geometry, 0, HORIZON_US, step_minutes=15)
    assert samples == pure_samples
    assert all(sample.composed_pct == sample.base_pct
               and sample.delta_pct == 0.0 for sample in samples)
    assert any(sample.base_pct > 99.0 for sample in samples)

    with pytest.raises(ValueError):
        remove_pull(removed, 'missing')
    reset = reset_landscape(base, baseline_mode='home_daytime')
    assert reset.pulls == ()
    assert reset.baseline_mode == 'home_daytime'


def test_sample_landscape_window_15min_matches_evaluator():
    geometry = _geom(daytime=((_h(7), _h(23)),))
    pull = SmoothPull(_h(9), _h(13), _m(30), 200.0, 'peak', 'peak')
    landscape = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        bands=(Band(_h(7), _h(8), 50, 'early'),), pulls=(pull,))
    sample = sample_landscape_window(
        landscape, geometry, _h(8), _h(10), step_minutes=15)
    # Inclusive aligned boundaries: 08:00..10:00 every 15 min => 9 samples.
    assert len(sample) == 9
    assert [item.t_us for item in sample] == [
        _h(8) + _m(15) * index for index in range(9)]
    base_only = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        bands=(Band(_h(7), _h(8), 50, 'early'),))
    for item in sample:
        composed = evaluate_waking_weight(item.t_us, landscape, geometry)
        base = evaluate_waking_weight(item.t_us, base_only, geometry)
        assert item.composed_pct == pytest.approx(composed, abs=1e-12)
        assert item.base_pct == pytest.approx(base, abs=1e-12)
        assert item.delta_pct == pytest.approx(composed - base, abs=1e-12)
    # Inside the pull, the composed terrain is strictly above baseline.
    assert sample[-1].t_us == _h(10)
    assert sample[-1].delta_pct > 0.0
    with pytest.raises(ValueError):
        sample_landscape_window(
            landscape, geometry, _h(8), _h(10), step_minutes=0)
    with pytest.raises(ValueError):
        sample_landscape_window(
            landscape, geometry, _h(8), HORIZON_US + 1)


def test_event_search_landscape_guidance_beats_posthoc_reprojection():
    fixture = load_scenario_fixture(STEADY_DAY)
    snapshot = planner_view(fixture)
    t0 = snapshot['now_utc']
    horizon = float(fixture['horizon_hours'])
    config = EventSearchConfig(
        max_evaluations=48, max_proposals_per_parent=4)

    def make_kernel():
        return FastKernel(
            deepcopy(snapshot), reference_time_utc=t0, horizon_hours=horizon,
            enable_sleep_inertia=True)

    geometry = geometry_from_kernel(make_kernel())
    landscape = SchedulingLandscape(
        version=1, snapshot_id=geometry.snapshot_id,
        pulls=(SmoothPull(0, 24 * HOUR_US, _m(15), 200.0, 'night-peak',
                          'night-peak'),))

    plain = run_event_search(make_kernel(), config=config)
    guided = run_event_search(make_kernel(), config=config,
                              landscape=landscape)
    assert guided.landscape_guided is True
    assert plain.landscape_guided is False
    plain_plans = {candidate.plan for candidate in plain.valid_pool}
    guided_plans = {candidate.plan for candidate in guided.valid_pool}
    assert guided_plans != plain_plans
    evaluation_kernel = make_kernel()

    def intent_hours(candidate):
        if candidate.intent_waking_hours is not None:
            return float(candidate.intent_waking_hours)
        from app.planner.landscape import observation_from_event_candidate
        observation = observation_from_event_candidate(
            evaluation_kernel, candidate)
        projected = reproject_dual_views(
            [observation], landscape, geometry)
        return float(projected.entries[0].intent_objective[0])

    legacy_best = max(intent_hours(candidate) for candidate in plain.valid_pool)
    guided_best = max(intent_hours(candidate)
                      for candidate in guided.valid_pool)
    assert guided_best > legacy_best
    # Every guided candidate still carries its complete raw 3D metrics and
    # passes the unchanged physical gate on a fresh kernel evaluation.
    for candidate in guided.valid_pool:
        assert candidate.metrics.w_eff >= 0.0
        assert candidate.metrics.exceedance_hours >= 0.0
        fresh = evaluation_kernel.evaluate(
            [dict(block) for block in candidate.blocks])
        assert fresh.gate_passed is True
        assert candidate.metrics.w_eff == pytest.approx(fresh.w_eff, abs=1e-12)
    assert 'simulate_instinctive_schedule' not in inspect.getsource(
        __import__('app.planner.event_search', fromlist=['run_event_search']))
