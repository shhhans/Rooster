"""Public Layer 2 facade: ``evaluate_sleep_plan`` and ``compare_sleep_plans``.

The facade is the single public seam of the decoupled Layer 2 core evaluator
(ADR-0002): it consumes a Timeline snapshot and a candidate plan through
Layer 1's public APIs verbatim (``MODE_BPRIME``), never touching the legacy
``app.planning`` scoring paths, and returns the structured
``SleepPlanReport`` / ``PlanComparison`` dataclasses.
"""
from copy import deepcopy
import math
from datetime import timedelta

from app.contracts.time import dt, interval, merge, stamp
from app.sleep_model import api
from app.sleep_model.contracts import digest
from app.sleep_model.literature import (MODE_BPRIME, local_clock_hours, sleep_latency_minutes,
                                        spontaneous_sleep_duration_hours)

from .constants import (CURVE_HISTORY_HOURS, D_4H, D0, GRID_STEP_HOURS,
                        WARMUP_REQUIREMENT_HOURS)
from .gate import assess_validity, duty_spans, flexible_commitment_spans, fixed_commitment_spans
from .report import (CircadianAlignment, CircadianDayDeviation, PlanComparison,
                     RealizedBlock, RealizedSensitivity, RecoveryCurve, SleepPlanReport)
from .trajectory import (PhaseTrack, Trajectory, composite_phase_deviation,
                         habit_fixed_point, habit_sleep_spans, history_sleep_mask,
                         replay, reserve_score)
from .waking import waking_quality

EVALUATOR_API_VERSION = 'rooster-layer2-evaluator-v1'

#: Replay anchoring horizon: one ``tau_la`` (7 d) before the reference time,
#: the memory horizon of the UMP slow-debt state (ADR-0002).
REPLAY_HISTORY_HOURS = 7.0 * 24.0


def _validate_horizon(horizon_hours, grid_step_hours):
    if not isinstance(horizon_hours, (int, float)) or isinstance(horizon_hours, bool) \
            or horizon_hours <= 0 or horizon_hours > 24.0 * 30:
        raise ValueError('horizon_hours must be a positive number of hours')
    if not isinstance(grid_step_hours, (int, float)) or isinstance(grid_step_hours, bool) \
            or not 0 < grid_step_hours <= 6.0:
        raise ValueError('grid_step_hours must be a positive number of hours')


def _validate_blocks(sleep_blocks, t0, t_end):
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


def evaluate_sleep_plan(timeline_snapshot, sleep_blocks, *, reference_time_utc,
                        horizon_hours=120.0, grid_step_hours=GRID_STEP_HOURS,
                        physiology_config=None, realized_sensitivity=False):
    """Evaluate a candidate sleep plan on a Timeline snapshot (Layer 2).

    Consumes the candidate ``sleep_blocks`` together with the snapshot's
    history, evaluates them through Layer 1's public APIs verbatim
    (``MODE_BPRIME``) and returns a :class:`SleepPlanReport` with:

    - ``validity_gate``: overall verdict + per-criterion flags + structured
      failure reasons (zero hard-constraint overlap; SOL 30 min hard gate /
      15 min optimal band; zsab144 Eq 18; main-sleep Eq 17 and NSF SE >= 85%
      with SOL deducted at most once; strategic-nap track with the NASA
      15 min inertia buffer);
    - ``per_block_diagnostics``: per-block track, SOL, spontaneous duration,
      realized sleep / efficiency, unfilled-plan and truncation gaps,
      continuous ``cliff_margin`` for main sleeps (``None`` for strategic
      naps), inertia-buffer flag, pass/fail and reasons;
    - ``recovery_curve``: the causal 24 h slow-debt deviation
      ``D_bar(t) = mean(d over [t-24h, t]) - habitual cycle mean`` on the 15 min grid over
      ``[t0 - 48h, t0 + horizon]``, integrated exactly per segment (no
      Riemann sum), plus the display ``ReserveScore`` mapping, the endpoint
      ``D_bar`` and the instantaneous endpoint ``d(t_end) - d0``;
    - ``circadian_alignment``: internal-phase CPD (Fischer et al. 2016) on
      Layer 1's ``delta_phi(t)``;
    - ``waking_quality``: the four raw primary-source metric groups and the
      ``W_eff`` display wrapper over the non-duty awake set.
    - ``realized_sensitivity``: optional separate report using sequentially
      realized sleep intervals, with SOL deducted once per planned block.

    Validation contract:

    ``physiology_config`` configures the Layer 1 circadian simulation and its
    phase track used for delta_phi, CPD and RT. Slow-debt replay uses the
    locked MODE_BPRIME UMP constants independently of this configuration.

    - ``reference_time_utc`` (t0) must not precede the snapshot's knowledge
      cutoff; when it is later, the in-between gap follows the habit-prior
      fill of the history replay, and callers evaluating at a future anchor
      should supply a snapshot whose knowledge cutoff equals the anchor;
    - candidate blocks must lie inside ``[t0, t0 + horizon_hours]``;
    - the snapshot's observed sleep history must reach at least 24 h before
      t0 (``WARMUP_REQUIREMENT_HOURS``): every grid point at and after t0
      averages exactly 24 h of causal history with zero future leakage, and
      the pre-t0 curve integrates over the replayed history trajectory so
      the junction at t0 is continuous with zero jump across forks.
    """
    if not isinstance(timeline_snapshot, dict):
        raise TypeError('timeline_snapshot must be a snapshot dict')
    if 'now_utc' not in timeline_snapshot:
        raise ValueError('timeline_snapshot missing required field: now_utc')
    _validate_horizon(horizon_hours, grid_step_hours)
    t0 = dt(reference_time_utc)
    now = dt(timeline_snapshot['now_utc'])
    if t0 < now:
        raise ValueError('reference_time_utc precedes the snapshot knowledge cutoff; '
                         'Layer 2 evaluates causally forward of the known history')
    t_end = t0 + timedelta(hours=horizon_hours)
    blocks = _validate_blocks(sleep_blocks, t0, t_end)

    core = api.compute(deepcopy(timeline_snapshot), deepcopy(blocks),
                       start_utc=stamp(t0), end_utc=stamp(t_end), mode='forecast',
                       config=physiology_config)
    snapshot = core['normalized']['snapshot']
    profile = snapshot['profile']
    home_timezone = profile.get('home_timezone', 'UTC')
    observed_sleep = core['actual_sleep']

    observed_starts = [interval(record)[0] for record in observed_sleep]
    if not observed_starts or min(observed_starts) > t0 - timedelta(hours=WARMUP_REQUIREMENT_HOURS):
        raise ValueError('insufficient pre-reference history: observed sleep must reach at '
                         f'least {WARMUP_REQUIREMENT_HOURS:g} h before the reference time so the '
                         'causal averaging window is grounded in real history')

    # --- causal trajectory -------------------------------------------------
    anchor = t0 - timedelta(hours=REPLAY_HISTORY_HOURS)
    anchor = _last_habit_wake(profile, home_timezone, anchor)
    mask = history_sleep_mask(snapshot['events'], observed_sleep, profile, home_timezone,
                              anchor, t0)
    forward = merge(interval(block) for block in blocks)
    habit_sleep_hours = (float(profile['_wake']) - float(profile['_bed'])) % 24.0
    trajectory = Trajectory(replay(mask + forward, anchor, t_end,
                                   anchor_state=habit_fixed_point(
                                       24.0 - habit_sleep_hours, habit_sleep_hours)))
    phase_track = PhaseTrack(core['trace'])

    # --- strict validity gate ----------------------------------------------
    duty = duty_spans(snapshot['events'])
    fixed = fixed_commitment_spans(snapshot['events'])
    flexible = flexible_commitment_spans(snapshot['events'])
    gate, diagnostics = assess_validity(blocks, trajectory, phase_track, home_timezone,
                                        duty=duty, fixed_commitments=fixed)

    # --- causal slow-debt curve --------------------------------------------
    curve = _recovery_curve(trajectory, t0, t_end, grid_step_hours)

    # --- circadian alignment (internal-phase CPD) ---------------------------
    alignment = _circadian_alignment(phase_track, t0, horizon_hours)

    # --- off-duty waking quality --------------------------------------------
    quality = waking_quality(trajectory, phase_track, start=t0, end=t_end,
                             home_timezone=home_timezone, events=snapshot['events'],
                             sleep_blocks=blocks, habit_profile=profile, duty=duty,
                             flexible_commitments=flexible, step_hours=grid_step_hours)

    view = None
    if realized_sensitivity:
        realized_blocks = []
        realized_diagnostics = []
        initial_state = habit_fixed_point(24.0 - habit_sleep_hours, habit_sleep_hours)
        for block in sorted(blocks, key=lambda item: interval(item)[0]):
            start, end = interval(block)
            current = Trajectory(replay(mask + [interval(item) for item in realized_blocks],
                                        anchor, t_end, anchor_state=initial_state))
            phase_core = api.compute(deepcopy(timeline_snapshot), deepcopy(realized_blocks),
                                     start_utc=stamp(t0), end_utc=stamp(t_end), mode='forecast',
                                     config=physiology_config)
            phase = PhaseTrack(phase_core['trace'])
            clock = local_clock_hours(start, home_timezone=home_timezone)
            state = current.state_at(start)
            sol = sleep_latency_minutes(state, clock_hours=clock, phase_offset_hours=phase.at(start))
            planned = (end - start).total_seconds() / 3600.0
            natural = spontaneous_sleep_duration_hours(state, onset_clock_hours=clock,
                                                       phase_offset_hours=phase.at(start), mode=MODE_BPRIME,
                                                       max_hours=max(18.0, planned))
            amount = max(0.0, min(planned - sol / 60.0,
                                  natural if natural is not None else planned))
            actual_start = start + timedelta(minutes=sol)
            actual_end = actual_start + timedelta(hours=amount)
            if amount > 0:
                realized_blocks.append({'id': block['id'], 'start_utc': stamp(actual_start),
                                        'end_utc': stamp(actual_end)})
            realized_diagnostics.append(RealizedBlock(
                block_id=block['id'], planned_hours=planned, sol_minutes=sol,
                spontaneous_duration_hours=natural, realized_sleep_hours=amount,
                unachieved_hours=planned - amount,
                realized_start_utc=stamp(actual_start) if amount > 0 else None,
                realized_end_utc=stamp(actual_end) if amount > 0 else None))
        realized_core = api.compute(deepcopy(timeline_snapshot), deepcopy(realized_blocks),
                                    start_utc=stamp(t0), end_utc=stamp(t_end), mode='forecast',
                                    config=physiology_config)
        realized_phase = PhaseTrack(realized_core['trace'])
        realized_trajectory = Trajectory(replay(mask + [interval(item) for item in realized_blocks],
                                                anchor, t_end, anchor_state=initial_state))
        view = RealizedSensitivity(
            per_block_diagnostics=realized_diagnostics,
            recovery_curve=_recovery_curve(realized_trajectory, t0, t_end, grid_step_hours),
            circadian_alignment=_circadian_alignment(realized_phase, t0, horizon_hours),
            waking_quality=waking_quality(realized_trajectory, realized_phase, start=t0, end=t_end,
                home_timezone=home_timezone, events=snapshot['events'], sleep_blocks=realized_blocks,
                habit_profile=profile, duty=duty, flexible_commitments=flexible,
                step_hours=grid_step_hours))

    return SleepPlanReport(
        reference_time_utc=stamp(t0), horizon_hours=float(horizon_hours),
        horizon_end_utc=stamp(t_end), timeline_identity=digest(snapshot),
        validity_gate=gate, per_block_diagnostics=diagnostics, recovery_curve=curve,
        circadian_alignment=alignment, waking_quality=quality,
        kernel=EVALUATOR_API_VERSION, api_version=core['api_version'],
        physiology_kernel=core['physiology_kernel'], realized_sensitivity=view)


def _last_habit_wake(profile, home_timezone, anchor):
    """The last habitual wake boundary at or before ``anchor`` (replay anchor)."""
    spans = habit_sleep_spans(profile, home_timezone,
                              anchor - timedelta(days=2), anchor + timedelta(days=1))
    wakes = [b for a, b in spans if b <= anchor]
    if not wakes:
        return anchor
    return max(wakes)


def _recovery_curve(trajectory, t0, t_end, step_hours):
    """Exact-per-segment causal D_bar curve over ``[t0 - 48h, t0 + horizon]``."""
    grid_start = t0 - timedelta(hours=CURVE_HISTORY_HOURS)
    span = (t_end - grid_start).total_seconds() / 3600.0
    count = int(math.floor(span / step_hours + 1e-9))
    times = [grid_start + timedelta(hours=step_hours * index) for index in range(count + 1)]
    if times[-1] < t_end - timedelta(seconds=1e-6):
        times.append(t_end)
    d_bar_values = [trajectory.d_bar(instant) for instant in times]
    scores = [reserve_score(value, D_4H) for value in d_bar_values]
    return RecoveryCurve(
        grid_start_utc=stamp(grid_start), grid_end_utc=stamp(times[-1]),
        step_hours=float(step_hours), times_utc=[stamp(instant) for instant in times],
        d_bar=d_bar_values, reserve_score=scores,
        d_bar_end=d_bar_values[-1],
        d_instant_end=trajectory.state_at(t_end)[1] - D0,
        d0=D0, d_4h=D_4H)


def _circadian_alignment(phase_track, t0, horizon_hours):
    """Internal-phase CPD over the horizon's complete internal 24 h days."""
    day_count = int(horizon_hours // 24.0)
    if day_count < 1:
        day_count = 1 if horizon_hours > 0 else 0
    days = composite_phase_deviation(phase_track, t0, day_count)
    day_reports = [CircadianDayDeviation(day_index=index, start_utc=stamp(day_start),
                                         end_utc=stamp(day_end), x_hours=x, y_hours=y,
                                         cpd_hours=cpd)
                   for index, (day_start, day_end, x, y, cpd) in enumerate(days)]
    cpds = [report.cpd_hours for report in day_reports]
    return CircadianAlignment(days=day_reports,
                              mean_cpd_hours=sum(cpds) / len(cpds) if cpds else 0.0,
                              max_cpd_hours=max(cpds) if cpds else 0.0)


def compare_sleep_plans(baseline_report, candidate_report):
    """Pairwise comparison of two Layer 2 reports (candidate - baseline).

    Enforces matching ``reference_time_utc``, ``horizon_hours`` and Timeline
    identity (``ValueError`` on mismatch), then returns the primary
    ``delta_w_eff``, the recovery endpoints ``delta_d_bar_end`` and
    ``delta_d_instant_end``, all raw waking-quality metric deltas, and the
    optional ``common_awake_delta_rt_ms`` diagnostic: the mean
    ``RT_candidate - RT_baseline`` over the common non-duty awake
    intersection of the two plans' piecewise-constant RT samplings, or
    ``None`` when the intersection is empty.
    """
    for name, report in (('baseline', baseline_report), ('candidate', candidate_report)):
        if not isinstance(report, SleepPlanReport):
            raise TypeError(f'{name}_report must be a SleepPlanReport')
    if baseline_report.reference_time_utc != candidate_report.reference_time_utc:
        raise ValueError('comparison requires matching reference_time_utc')
    if baseline_report.horizon_hours != candidate_report.horizon_hours:
        raise ValueError('comparison requires matching horizon_hours')
    if baseline_report.timeline_identity != candidate_report.timeline_identity:
        raise ValueError('comparison requires the same Timeline snapshot')

    baseline_quality = baseline_report.waking_quality
    candidate_quality = candidate_report.waking_quality
    raw_fields = ('non_duty_awake_hours', 'supra_exceedance_hours', 'supra_auc_ms_hours',
                  'pvt_mean_rt_ms', 'pvt_p95_rt_ms', 'pvt_max_rt_ms',
                  'mean_reciprocal_rt_per_s', 'flexible_commitment_overlap_hours',
                  'habit_deviation_hours', 'local_daytime_coverage_hours',
                  'local_daytime_coverage_fraction')
    deltas = {}
    for field_name in raw_fields:
        base = getattr(baseline_quality, field_name)
        candidate = getattr(candidate_quality, field_name)
        deltas[field_name] = None if base is None or candidate is None else candidate - base

    return PlanComparison(
        delta_w_eff=candidate_quality.w_eff - baseline_quality.w_eff,
        delta_d_bar_end=candidate_report.recovery_curve.d_bar_end
        - baseline_report.recovery_curve.d_bar_end,
        delta_d_instant_end=candidate_report.recovery_curve.d_instant_end
        - baseline_report.recovery_curve.d_instant_end,
        waking_quality_deltas=deltas,
        common_awake_delta_rt_ms=_common_awake_delta_rt(baseline_quality.awake_rt_samples,
                                                        candidate_quality.awake_rt_samples))


def _common_awake_delta_rt(baseline_samples, candidate_samples):
    """Mean RT difference over the common awake intersection (None if empty)."""
    weighted = 0.0
    total = 0.0
    for base in baseline_samples:
        for candidate in candidate_samples:
            base_a, base_b = dt(base.start_utc), dt(base.end_utc)
            cand_a, cand_b = dt(candidate.start_utc), dt(candidate.end_utc)
            if min(base_b, cand_b) <= max(base_a, cand_a):
                continue
            piece = (min(base_b, cand_b) - max(base_a, cand_a)).total_seconds() / 3600.0
            weighted += piece * (candidate.rt_ms - base.rt_ms)
            total += piece
    if total <= 0.0:
        return None
    return weighted / total
