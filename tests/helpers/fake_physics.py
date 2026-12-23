"""Deterministic ms-level physics doubles for ablation mechanism tests (#36).

``fake_physics`` replaces the Layer 1/2 and Layer 3 seams the ablation
harness consumes -- ``evaluate_sleep_plan``, ``simulate_instinctive_schedule``
and ``plan_sleep_schedules`` -- with pure-Python stand-ins so engineering-
mechanism tests (fsync, resume, fingerprints, concurrency, CLI flags, report
schema) never pay for real ODE solves. The REAL evaluator/simulator/planner
stay untouched for the tests that keep them (scientific regressions and
full-fidelity E2E). The read-only panel exporter's trajectory recomputation
seam (``app.sleep_model.api.compute``) is doubled too, so mechanism tests can
exercise ``export_panel_data`` under the same fail-fast ODE guard.

Fidelity contract (locked by ``tests/test_fake_physics_parity.py``):

- the fake ``evaluate_sleep_plan`` judges the gate's GEOMETRIC hard
  constraints exactly like the real Strict Validity Gate -- per sleep block
  against duty spans, locked fixed commitments, and the strategic-nap
  post-wake inertia buffer -- emitting the same failure codes
  (``duty_overlap`` / ``fixed_commitment_overlap`` /
  ``nap_inertia_buffer_violation``) and never hard-coding pass/fail by
  sample index. The physiological criteria (SOL, Eq 17/18, sleep
  efficiency) are NOT modeled: the fake reports them as satisfied, which
  the parity test pins against the real gate on the mock provider's sample
  classes (pass / duty_overlap failure / alternate pass);
- the fake returns real ``SleepPlanReport`` / ``InstinctiveScheduleResult``
  dataclasses, so every consumer field (``validity_gate``,
  ``per_block_diagnostics``, ``waking_quality``, ``recovery_curve``,
  ``circadian_alignment``, ``realized_sensitivity``, tool diagnostics,
  ``compare_sleep_plans``) keeps its real structure;
- the fake ``simulate_instinctive_schedule`` returns 1-2 deterministic
  non-overlapping blocks placed inside the window's free (non-duty) spans,
  keyed by (snapshot identity, SOL trigger, horizon, seed);
- structurally invalid plan input raises ``ValueError`` exactly like the
  real facade (``invalid_plan_input`` arm-level gate failures keep working).

The module also provides the fail-fast ODE solver guard: while active, ANY
call into the real Layer 1/2 ODE entries (the ``scipy.solve_ivp`` bindings
of the circadian / entrainment / literature / melatonin modules) raises
immediately, so a mechanism test that accidentally bypasses the doubles
fails loudly instead of silently running real physics.
"""
from copy import deepcopy
from datetime import timedelta
from hashlib import sha256
import importlib
import json

from app.contracts.time import dt, interval, stamp
from app.evaluation import FailureKind, InstinctiveScheduleResult
from app.evaluation.constants import DUTY_EVENT_KINDS, INERTIA_BUFFER_HOURS
from app.evaluation.gate import track_for
from app.evaluation.report import (BlockDiagnostics, CircadianAlignment, CircadianDayDeviation,
                                   GateFailure, RealizedBlock, RealizedSensitivity,
                                   RecoveryCurve, SleepPlanReport, ValidityGate, WakingQuality)
from app.planner import (PlannerCandidate, PlannerMetrics, PlannerResult, PlannerStats)
from app.sleep_model.contracts import digest

EVALUATOR_KERNEL = 'fake-physics-evaluator-v1 (#36 mechanism tests)'

#: Failure codes the fake gate models (pure geometry, identical to the real
#: gate's hard-constraint codes). Physiological codes are declared out of
#: scope and pinned by the parity test instead of emulated here.
FAKE_GATE_CODES = ('duty_overlap', 'fixed_commitment_overlap', 'nap_inertia_buffer_violation')

#: Constant metric stand-ins (mechanism tests never assert physical values;
#: see Issue #36 A1). ``awake_rt_samples`` stays empty so pairwise
#: ``compare_sleep_plans`` degenerates gracefully.
_METRICS = {'non_duty_awake_hours': 80.0, 'supra_exceedance_hours': 0.0,
            'supra_auc_ms_hours': 0.0, 'pvt_mean_rt_ms': 250.0, 'pvt_p95_rt_ms': 320.0,
            'pvt_max_rt_ms': 400.0, 'mean_reciprocal_rt_per_s': 0.004,
            'flexible_commitment_overlap_hours': 0.0, 'habit_deviation_hours': 0.0,
            'local_daytime_coverage_hours': 60.0, 'local_daytime_coverage_fraction': 0.5,
            'w_eff': 30.0}

REALIZED_METRICS = dict(_METRICS, w_eff=28.0)

GRID_STEP_HOURS = 0.25
CURVE_HISTORY_HOURS = 48.0


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      default=str).encode('utf-8')


def _stable_hash(text) -> int:
    return int.from_bytes(sha256(text.encode('utf-8')).digest()[:8], 'big')


def _validate_blocks(sleep_blocks, t0, t_end):
    """Mirror the real facade's structural validation contract (ValueError)."""
    if sleep_blocks is None:
        return []
    if not isinstance(sleep_blocks, (list, tuple)):
        raise ValueError('sleep_blocks must be a list of block dicts')
    for block in sleep_blocks:
        if not isinstance(block, dict):
            raise ValueError('sleep_blocks must be a list of block dicts')
        if not isinstance(block.get('id'), str) or not block['id'].strip():
            raise ValueError('sleep block id must be a non-empty string')
        start, end = interval(block)
        if start < t0 or end > t_end:
            raise ValueError(
                f"sleep block {block.get('id')!r} lies outside the evaluation horizon "
                f'[{stamp(t0)}, {stamp(t_end)}]; blocks must be forward of the reference time')
    spans = sorted(interval(block) for block in sleep_blocks)
    if any(b > c for (_, b), (c, _) in zip(spans, spans[1:])):
        raise ValueError('sleep blocks must not overlap')
    return list(sleep_blocks)


def _hard_spans(events):
    """Duty spans (flights included) and locked fixed commitments, as intervals."""
    duty, fixed = [], []
    for event in events or []:
        kind = event.get('kind')
        if kind in DUTY_EVENT_KINDS:
            duty.append(interval(event))
        elif kind == 'commitment' and event.get('locked', True):
            fixed.append(interval(event))
    return duty, fixed


def _overlaps(span_a, span_b):
    a_start, a_end = span_a
    b_start, b_end = span_b
    return a_start < b_end and b_start < a_end


def _fake_gate(blocks, events):
    """Geometric hard-constraint gate: the real gate's spatial rules only.

    Per block: duty overlap and locked fixed-commitment overlap are hard
    failures on both tracks; the 15 min post-wake inertia buffer is enforced
    as a failure on the strategic-nap track (never on main sleep), matching
    ``app/evaluation/gate.py``. Physiological criteria are reported as
    satisfied -- the fake models zero SOL, so every duration rule passes.
    """
    duty, fixed = _hard_spans(events)
    diagnostics = []
    all_reasons = []
    for block in blocks:
        start, end = interval(block)
        planned_hours = (end - start).total_seconds() / 3600.0
        track = track_for(planned_hours)
        reasons = []
        for span in duty:
            if _overlaps((start, end), span):
                reasons.append(GateFailure(code='duty_overlap', block_id=block.get('id'),
                                           detail=f'overlaps duty span {stamp(span[0])}..{stamp(span[1])}'))
        for span in fixed:
            if _overlaps((start, end), span):
                reasons.append(GateFailure(code='fixed_commitment_overlap', block_id=block.get('id'),
                                           detail=f'overlaps fixed commitment {stamp(span[0])}..{stamp(span[1])}'))
        buffer_end = end + timedelta(hours=INERTIA_BUFFER_HOURS)
        inertia_ok = not any(_overlaps((end, buffer_end), span) for span in duty + fixed)
        if track == 'strategic_nap' and not inertia_ok:
            reasons.append(GateFailure(code='nap_inertia_buffer_violation', block_id=block.get('id'),
                                       detail=f'post-wake {INERTIA_BUFFER_HOURS * 60:g} min inertia buffer '
                                              f'reaches {stamp(buffer_end)} inside duty/fixed commitments'))
        diagnostics.append(BlockDiagnostics(
            block_id=str(block.get('id')), start_utc=stamp(start), end_utc=stamp(end),
            track=track, planned_hours=planned_hours, sol_minutes=0.0, sol_optimal=True,
            spontaneous_duration_hours=None, realized_sleep_hours=planned_hours,
            sleep_efficiency=1.0 if planned_hours > 0 else 0.0, unfilled_plan_hours=0.0,
            truncation_deficit_hours=None, cliff_margin_hours=None,
            inertia_buffer_ok=inertia_ok, passed=not reasons, failure_reasons=reasons))
        all_reasons.extend(diagnostics[-1].failure_reasons)

    def criterion(code):
        return not any(reason.code == code for reason in all_reasons)

    criteria = {'hard_constraints': criterion('duty_overlap') and criterion('fixed_commitment_overlap'),
                'sol_hard_gate': True, 'sol_eq18_min_duration': True,
                'main_sleep_eq17_spontaneous': True, 'main_sleep_sleep_efficiency': True,
                'nap_inertia_buffer': criterion('nap_inertia_buffer_violation')}
    return ValidityGate(passed=all(criteria.values()), criteria=criteria,
                        failure_reasons=all_reasons), diagnostics


def _fake_recovery_curve(t0, t_end):
    """Constant-debt curve on the real grid shape over [t0 - 48h, t0 + horizon]."""
    grid_start = t0 - timedelta(hours=CURVE_HISTORY_HOURS)
    span_hours = (t_end - grid_start).total_seconds() / 3600.0
    count = int(span_hours / GRID_STEP_HOURS + 1e-9)
    times = [grid_start + timedelta(hours=GRID_STEP_HOURS * index) for index in range(count + 1)]
    if times[-1] < t_end - timedelta(seconds=1e-6):
        times.append(t_end)
    d_bar = [0.0] * len(times)
    return RecoveryCurve(grid_start_utc=stamp(grid_start), grid_end_utc=stamp(times[-1]),
                         step_hours=GRID_STEP_HOURS, times_utc=[stamp(instant) for instant in times],
                         d_bar=d_bar, reserve_score=[100.0] * len(times),
                         d_bar_end=0.0, d_instant_end=0.0, d0=0.0, d_4h=57.72)


def _fake_alignment(t0, horizon_hours):
    """Zero-deviation CPD over the horizon's complete internal 24 h days."""
    day_count = int(horizon_hours // 24.0) or (1 if horizon_hours > 0 else 0)
    days = []
    for index in range(day_count):
        day_start = t0 + timedelta(hours=24 * index)
        day_end = day_start + timedelta(hours=24)
        days.append(CircadianDayDeviation(day_index=index, start_utc=stamp(day_start),
                                          end_utc=stamp(day_end), x_hours=0.0, y_hours=0.0,
                                          cpd_hours=0.0))
    return CircadianAlignment(days=days, mean_cpd_hours=0.0, max_cpd_hours=0.0)


def fake_waking_quality(metrics=None):
    return WakingQuality(awake_rt_samples=[], **dict(_METRICS, **(metrics or {})))


def fake_evaluate_sleep_plan(timeline_snapshot, sleep_blocks, *, reference_time_utc,
                             horizon_hours=120.0, realized_sensitivity=False, **_kwargs):
    """Deterministic ms-level stand-in for ``app.evaluation.evaluate_sleep_plan``.

    Same signature and return type as the real facade; the validity gate is
    the real geometric hard-constraint semantics, all other outputs are
    deterministic constants. Pure function of (snapshot identity, blocks,
    reference time, horizon, realized flag): safe under threads and xdist.
    """
    if not isinstance(timeline_snapshot, dict):
        raise TypeError('timeline_snapshot must be a snapshot dict')
    if 'now_utc' not in timeline_snapshot:
        raise ValueError('timeline_snapshot missing required field: now_utc')
    t0 = dt(reference_time_utc)
    now = dt(timeline_snapshot['now_utc'])
    if t0 < now:
        raise ValueError('reference_time_utc precedes the snapshot knowledge cutoff; '
                         'Layer 2 evaluates causally forward of the known history')
    t_end = t0 + timedelta(hours=float(horizon_hours))
    blocks = _validate_blocks(sleep_blocks, t0, t_end)
    snapshot = deepcopy(timeline_snapshot)
    gate, diagnostics = _fake_gate(blocks, snapshot.get('events'))
    view = None
    if realized_sensitivity:
        realized = []
        for block in blocks:
            start, end = interval(block)
            hours = (end - start).total_seconds() / 3600.0
            realized.append(RealizedBlock(block_id=block.get('id'), planned_hours=hours,
                                          sol_minutes=0.0, spontaneous_duration_hours=None,
                                          realized_sleep_hours=hours, unachieved_hours=0.0,
                                          realized_start_utc=stamp(start),
                                          realized_end_utc=stamp(end)))
        view = RealizedSensitivity(per_block_diagnostics=realized,
                                   recovery_curve=_fake_recovery_curve(t0, t_end),
                                   circadian_alignment=_fake_alignment(t0, float(horizon_hours)),
                                   waking_quality=fake_waking_quality(REALIZED_METRICS))
    return SleepPlanReport(
        reference_time_utc=stamp(t0), horizon_hours=float(horizon_hours),
        horizon_end_utc=stamp(t_end), timeline_identity=digest(snapshot),
        validity_gate=gate, per_block_diagnostics=diagnostics,
        recovery_curve=_fake_recovery_curve(t0, t_end),
        circadian_alignment=_fake_alignment(t0, float(horizon_hours)),
        waking_quality=fake_waking_quality(), kernel=EVALUATOR_KERNEL,
        api_version=EVALUATOR_KERNEL, physiology_kernel=EVALUATOR_KERNEL,
        realized_sensitivity=view)


def _free_spans(t0, t_end, events):
    """Free (non-duty, non-locked-commitment) spans of the window, merged."""
    hard = []
    for event in events or []:
        if event.get('kind') in DUTY_EVENT_KINDS or (event.get('kind') == 'commitment'
                                                     and event.get('locked', True)):
            start, end = interval(event)
            if end > t0 and start < t_end:
                hard.append((max(t0, start), min(t_end, end)))
    hard.sort()
    free = []
    cursor = t0
    for start, end in hard:
        if start > cursor:
            free.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < t_end:
        free.append((cursor, t_end))
    return free


def fake_simulate_instinctive_schedule(timeline_snapshot, *, reference_time_utc,
                                       horizon_hours=120.0, sol_trigger_minutes=30.0,
                                       seed=None):
    """Deterministic ms-level stand-in for the Instinctive Sleeper simulation.

    Places 1-2 non-overlapping sleep blocks inside the window's free
    (non-duty) spans, keyed by (snapshot identity, SOL trigger, horizon,
    seed) so different scenarios/parameters yield different deterministic
    plans. Returns a real ``InstinctiveScheduleResult``; feasibility is the
    fake's geometric gate (the placed blocks never overlap hard spans).
    """
    if not isinstance(timeline_snapshot, dict):
        raise TypeError('timeline_snapshot must be a snapshot dict')
    t0 = dt(reference_time_utc)
    t_end = t0 + timedelta(hours=float(horizon_hours))
    snapshot = deepcopy(timeline_snapshot)
    scenario_id = str(snapshot.get('snapshot_id') or digest(snapshot))
    variation = _stable_hash(f'{scenario_id}|{sol_trigger_minutes:g}|{horizon_hours:g}|{seed}')
    lead_hours = (variation % 4) * 0.5
    base_hours = 7.0 + (variation >> 3) % 3          # 7-9 h, deterministic per key
    free = _free_spans(t0, t_end, snapshot.get('events'))
    blocks = []
    for span in free:
        if len(blocks) >= 2:
            break
        span_start, span_end = span
        available_hours = (span_end - span_start).total_seconds() / 3600.0
        if available_hours < 1.0:
            continue                                  # too small for a legal sleep block
        onset = min(span_start + timedelta(hours=lead_hours),
                    span_end - timedelta(hours=1.0))
        duration = min(base_hours, available_hours - (onset - span_start).total_seconds() / 3600.0)
        duration = max(1.0, min(duration, 12.0))
        blocks.append({'id': f'instinctive-{len(blocks)}', 'start_utc': stamp(onset),
                       'end_utc': stamp(onset + timedelta(hours=duration)),
                       'timezone': str(snapshot.get('profile', {}).get('home_timezone', 'UTC'))})
    if not blocks:
        return InstinctiveScheduleResult(
            sleep_blocks=[], sol_trigger_minutes=float(sol_trigger_minutes), seed=seed,
            is_feasible=False, re_failed=True, failure_reasons=[],
            failure_kind=FailureKind.NO_VALID_SLEEP_PLACEMENT)
    return InstinctiveScheduleResult(
        sleep_blocks=blocks, sol_trigger_minutes=float(sol_trigger_minutes), seed=seed,
        is_feasible=True, re_failed=False, failure_reasons=[], failure_kind=None)


def _clock_hours_value(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    hour, minute = str(value).split(':')
    return int(hour) + int(minute) / 60.0


def _fake_planner_blocks(t0, t_end, events, timezone):
    """Deterministic main-sleep blocks inside the window's free spans."""
    blocks = []
    for span_start, span_end in _free_spans(t0, t_end, events):
        available = (span_end - span_start).total_seconds() / 3600.0
        if available < 1.0:
            continue
        lead = min(0.5, max(0.0, available - 1.0))
        onset = span_start + timedelta(hours=lead)
        duration = max(1.0, min(7.0, available - lead))
        blocks.append({'id': f'planner-{len(blocks)}', 'start_utc': stamp(onset),
                       'end_utc': stamp(onset + timedelta(hours=duration)),
                       'role': 'main', 'timezone': timezone})
        if len(blocks) >= 2:
            break
    return blocks


def fake_plan_sleep_schedules(timeline_snapshot, *, reference_time_utc,
                              horizon_hours=120.0, physiology_config=None,
                              beam_width=6, scan_step_minutes=30.0, refine_top_k=3,
                              refine_rounds=2, max_evaluated_candidates=8,
                              action_expanders=()):
    """Deterministic ms-level stand-in for ``app.planner.plan_sleep_schedules``.

    Returns a real ``PlannerResult`` whose ``balanced`` pick is a pair of
    free-span main-sleep blocks passing the fake geometric gate. Pure function
    of (snapshot, reference time, horizon): safe under threads and xdist and
    never calls the real Layer 1/2 ODE solvers.
    """
    if not isinstance(timeline_snapshot, dict):
        raise TypeError('timeline_snapshot must be a snapshot dict')
    if 'now_utc' not in timeline_snapshot:
        raise ValueError('timeline_snapshot missing required field: now_utc')
    snapshot = deepcopy(timeline_snapshot)
    t0 = dt(reference_time_utc)
    t_end = t0 + timedelta(hours=float(horizon_hours))
    zone = str((snapshot.get('profile') or {}).get('home_timezone', 'UTC'))
    blocks = _fake_planner_blocks(t0, t_end, snapshot.get('events'), zone)
    free_window_count = len(_free_spans(t0, t_end, snapshot.get('events')))
    stats = PlannerStats(
        free_window_count=free_window_count, stage1_expanded_count=len(blocks),
        stage1_terminal_count=len(blocks), refinement_proposals=0,
        refinement_accepted=0, refined_candidate_count=0,
        deduplicated_candidates=len(blocks), evaluated_candidates=len(blocks),
        stage3_truncated_count=0, invalid_candidates=0,
        valid_candidates=len(blocks), frontier_size=len(blocks),
        beam_width=int(beam_width), scan_step_minutes=float(scan_step_minutes),
        refine_top_k=int(refine_top_k), refine_rounds=int(refine_rounds),
        max_evaluated_candidates=int(max_evaluated_candidates))
    if not blocks:
        return PlannerResult(
            reference_time_utc=stamp(t0), horizon_hours=float(horizon_hours),
            candidates=(), balanced=None, waking_first=None, recovery_first=None,
            habit_aligned=None, stats=stats,
            metadata={'schema_version': 'rooster-planner-v1',
                      'policy_selection': 'fake_physics'})
    report = fake_evaluate_sleep_plan(snapshot, blocks, reference_time_utc=reference_time_utc,
                                      horizon_hours=float(horizon_hours))
    quality = report.waking_quality
    metrics = PlannerMetrics(
        off_duty_waking_quality=quality.w_eff,
        reserve_score=report.recovery_curve.reserve_score[-1],
        cpd_mean_hours=report.circadian_alignment.mean_cpd_hours,
        habit_commitment_alignment=-(quality.habit_deviation_hours
                                     + quality.flexible_commitment_overlap_hours))
    candidate = PlannerCandidate(
        blocks=tuple(dict(block) for block in blocks), report=report, metrics=metrics,
        normalized_metrics=(1.0, 1.0, 1.0, 1.0), utopia_distance=0.0, source='stage1')
    return PlannerResult(
        reference_time_utc=stamp(t0), horizon_hours=float(horizon_hours),
        candidates=(candidate,), balanced=candidate, waking_first=candidate,
        recovery_first=candidate, habit_aligned=candidate, stats=stats,
        metadata={'schema_version': 'rooster-planner-v1',
                  'policy_selection': 'fake_physics'})


def fake_api_compute(snapshot, sleep_blocks=None, *, start_utc=None, end_utc=None,
                     mode='forecast', **_kwargs):
    """Minimal ``app.sleep_model.api.compute`` double for panel-export grids.

    Supplies the normalized snapshot (with shared `_bed`/`_wake` profile
    clocks), observed sleep history and a flat phase-track trace so the
    exporter's real Layer 2 curve/label math runs without any ODE solve.
    """
    if not isinstance(snapshot, dict):
        raise TypeError('timeline_snapshot must be a snapshot dict')
    normalized = deepcopy(snapshot)
    profile = normalized.setdefault('profile', {})
    if '_bed' not in profile:
        profile['_bed'] = _clock_hours_value(profile.get(
            'preferred_sleep_start_hour', profile.get('habit_bed_local', 23.0)))
    if '_wake' not in profile:
        profile['_wake'] = _clock_hours_value(profile.get('habit_wake_local', 7.0))
    observed = [dict(event) for event in normalized.get('events', [])
                if event.get('kind') == 'sleep_actual']
    start = dt(start_utc) if start_utc else dt(normalized['now_utc'])
    end = dt(end_utc) if end_utc else dt(normalized['horizon_end_utc'])
    trace = []
    cursor = start
    while True:
        trace.append({'time_utc': stamp(cursor), 'ump_phase_offset_hours': 0.0})
        if cursor >= end:
            break
        cursor = min(cursor + timedelta(hours=1.0), end)
    return {'normalized': {'snapshot': normalized,
                           'sleep_blocks': [dict(block) for block in (sleep_blocks or [])]},
            'actual_sleep': observed, 'trace': trace}


# ---------------------------------------------------------------------------
# Fail-fast ODE solver guard
# ---------------------------------------------------------------------------

class ODESolverGuardError(AssertionError):
    """Raised when real Layer 1/2 ODE code runs while fake physics is active."""


_ODE_MODULES = ('app.sleep_model.circadian', 'app.sleep_model.entrainment',
                'app.sleep_model.literature', 'app.sleep_model.melatonin')


def _raise_ode_guard(*_args, **_kwargs):
    raise ODESolverGuardError(
        'real Layer 1/2 ODE solver invoked while fake_physics/fast_ablation is active: '
        'a mechanism test bypassed the deterministic doubles. If this test genuinely '
        'needs physics, run it WITHOUT fast_ablation (or on the real seam) instead of '
        'weakening the guard.')


def install_ode_guard(monkeypatch):
    """Patch every ``solve_ivp`` binding the Layer 1/2 solvers use to fail fast.

    Held alive by the caller's ``monkeypatch`` so unrelated tests in the same
    process keep the real solver.
    """
    for module_name in _ODE_MODULES:
        module = importlib.import_module(module_name)
        monkeypatch.setattr(module, 'solve_ivp', _raise_ode_guard)


def activate_fake_physics(monkeypatch):
    """Install the full fake-physics seam for one test (monkeypatch-scoped).

    Patches the harness seams (runner + arms) onto the deterministic doubles
    and the four real ODE entries onto the fail-fast guard. Returns nothing;
    undo happens when ``monkeypatch`` unwinds.
    """
    import rooster_eval.ablation.arms as arms_module
    import rooster_eval.ablation.panel_export as panel_export_module
    import rooster_eval.ablation.runner as runner_module

    for module, attribute, replacement in (
            (runner_module, 'evaluate_sleep_plan', fake_evaluate_sleep_plan),
            (runner_module, 'simulate_instinctive_schedule', fake_simulate_instinctive_schedule),
            (arms_module, 'simulate_instinctive_schedule', fake_simulate_instinctive_schedule),
            (arms_module, 'plan_sleep_schedules', fake_plan_sleep_schedules),
            (panel_export_module, 'evaluate_sleep_plan', fake_evaluate_sleep_plan)):
        monkeypatch.setattr(module, attribute, replacement)

    # Shadow only the panel exporter's imported ``api`` name so the shared
    # ``app.sleep_model.api.compute`` used by the real evaluator stays intact.
    class _FakeSleepApi:
        compute = staticmethod(fake_api_compute)

    monkeypatch.setattr(panel_export_module, 'api', _FakeSleepApi)

    install_ode_guard(monkeypatch)
