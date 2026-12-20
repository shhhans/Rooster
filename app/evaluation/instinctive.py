"""Threshold-driven offline baseline and fallback schedule."""
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
import math
import random

from app.contracts.time import dt, interval, merge, stamp
from app.sleep_model import api
from app.sleep_model.literature import (MODE_BPRIME, local_clock_hours, sleep_latency_minutes,
                                        spontaneous_sleep_duration_hours)

from .constants import GRID_STEP_HOURS, SOL_HARD_GATE_MINUTES, WARMUP_REQUIREMENT_HOURS
from .facade import (REPLAY_HISTORY_HOURS, _last_habit_wake, _validate_horizon,
                     evaluate_sleep_plan)
from .gate import duty_spans, fixed_commitment_spans
from .trajectory import (PhaseTrack, Trajectory, habit_fixed_point, history_sleep_mask,
                         replay, subtract_spans)


@dataclass(frozen=True)
class InstinctiveScheduleResult:
    sleep_blocks: list
    sol_trigger_minutes: float
    seed: int | None
    is_feasible: bool
    re_failed: bool
    failure_reasons: list


def simulate_instinctive_schedule(timeline_snapshot, *, reference_time_utc,
                                 horizon_hours=120.0, sol_trigger_minutes=SOL_HARD_GATE_MINUTES,
                                 seed=None):
    """Generate a schedule on a five-minute decision grid; jitter is at most five minutes."""
    _validate_horizon(horizon_hours, GRID_STEP_HOURS)
    if not isinstance(sol_trigger_minutes, (int, float)) or isinstance(sol_trigger_minutes, bool) \
            or not math.isfinite(sol_trigger_minutes) or sol_trigger_minutes <= 0:
        raise ValueError('sol_trigger_minutes must be positive and finite')
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError('seed must be an integer or None')
    t0 = dt(reference_time_utc)
    if t0 < dt(timeline_snapshot['now_utc']):
        raise ValueError('reference_time_utc precedes the snapshot knowledge cutoff')
    end = t0 + timedelta(hours=horizon_hours)
    core = api.compute(deepcopy(timeline_snapshot), [], start_utc=stamp(t0),
                       end_utc=stamp(end), mode='forecast')
    snapshot = core['normalized']['snapshot']
    profile = snapshot['profile']
    zone = profile.get('home_timezone', 'UTC')
    observed = core['actual_sleep']
    if not observed or min(interval(record)[0] for record in observed) > t0 - timedelta(hours=WARMUP_REQUIREMENT_HOURS):
        raise ValueError('insufficient pre-reference history')
    anchor = _last_habit_wake(profile, zone, t0 - timedelta(hours=REPLAY_HISTORY_HOURS))
    mask = history_sleep_mask(snapshot['events'], observed, profile, zone, anchor, t0)
    sleep_hours = (float(profile['_wake']) - float(profile['_bed'])) % 24.0
    initial = habit_fixed_point(24.0 - sleep_hours, sleep_hours)
    free = subtract_spans([(t0, end)], merge(duty_spans(snapshot['events'])
                                             + fixed_commitment_spans(snapshot['events'])))
    phase = PhaseTrack(core['trace'])
    blocks = []
    rng = random.Random(seed) if seed is not None else None
    step = timedelta(minutes=5)
    for free_start, free_end in free:
        cursor = free_start
        while cursor < free_end:
            trajectory = Trajectory(replay(mask + [interval(block) for block in blocks],
                                           anchor, end, anchor_state=initial))
            clock = local_clock_hours(cursor, home_timezone=zone)
            state = trajectory.state_at(cursor)
            sol = sleep_latency_minutes(state, clock_hours=clock, phase_offset_hours=phase.at(cursor))
            if sol > sol_trigger_minutes:
                cursor += step
                continue
            onset = cursor + timedelta(minutes=rng.uniform(0, 5) if rng else 0)
            if onset >= free_end:
                break
            state = trajectory.state_at(onset)
            clock = local_clock_hours(onset, home_timezone=zone)
            sol = sleep_latency_minutes(state, clock_hours=clock, phase_offset_hours=phase.at(onset))
            natural = spontaneous_sleep_duration_hours(state, onset_clock_hours=clock,
                phase_offset_hours=phase.at(onset), mode=MODE_BPRIME,
                max_hours=max(18.0, (free_end - onset).total_seconds() / 3600.0))
            if sol > sol_trigger_minutes or natural == 0:
                cursor += step
                continue
            wake = free_end if natural is None else min(free_end, onset + timedelta(hours=natural))
            if rng:
                wake -= timedelta(minutes=rng.uniform(0, 5))
            duration = (wake - onset).total_seconds() / 3600
            if duration < 1:
                cursor += step
                continue
            blocks.append({'id': f'instinctive-{len(blocks)}', 'start_utc': stamp(onset),
                           'end_utc': stamp(wake), 'timezone': zone})
            core = api.compute(deepcopy(timeline_snapshot), deepcopy(blocks), start_utc=stamp(t0),
                               end_utc=stamp(end), mode='forecast')
            phase = PhaseTrack(core['trace'])
            cursor = wake + step
    report = evaluate_sleep_plan(timeline_snapshot, blocks, reference_time_utc=stamp(t0),
                                 horizon_hours=horizon_hours)
    reasons = [reason.code for reason in report.validity_gate.failure_reasons]
    if not blocks:
        reasons.append('no_valid_sleep_placement')
    feasible = bool(blocks) and report.validity_gate.passed
    return InstinctiveScheduleResult(blocks, float(sol_trigger_minutes), seed, feasible,
                                     not feasible, reasons)
