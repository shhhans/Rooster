"""Threshold-driven offline baseline and fallback schedule."""
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum
import math
import random

from app.contracts.time import dt, merge, stamp
from app.sleep_model import api
from app.sleep_model.literature import (BIFURCATION_LONG_HOURS, MODE_BPRIME, local_clock_hours, sleep_latency_minutes,
                                        spontaneous_sleep_duration_hours)

from .constants import (EQ18_MIN_PLAN_HOURS, EQ18_SOL_MINUTES, GRID_STEP_HOURS,
                        INSTINCTIVE_JITTER_MINUTES, INSTINCTIVE_STEP_MINUTES,
                        natural_search_hours, SOL_HARD_GATE_MINUTES)
from .facade import evaluate_sleep_plan
from .gate import duty_spans, fixed_commitment_spans
from .replay_context import ReplayContext, validate_horizon
from .trajectory import PhaseTrack, subtract_spans


class FailureKind(str, Enum):
    """Why the Instinctive Sleeper failed to produce a feasible plan.

    A ``str`` enum so members serialize as their plain values in JSON/dict
    payloads and compare equal to the bare strings. The vocabulary is layered
    (Issue #18): the *kind* explains why the run failed, while
    ``InstinctiveScheduleResult.failure_reasons`` carries the unique
    :class:`ValidityGate` failure codes and is populated only for
    ``GATE_FAILURE`` -- the kind itself is never a reason code.

    - ``GATE_FAILURE``: sleep blocks were generated but the strict validity
      gate rejected the plan; ``failure_reasons`` lists the gate codes.
    - ``NO_VALID_SLEEP_PLACEMENT``: no eligible sleep onset existed in the
      free window, so no block was generated and ``failure_reasons`` is empty.
    """

    GATE_FAILURE = 'gate_failure'
    NO_VALID_SLEEP_PLACEMENT = 'no_valid_sleep_placement'


@dataclass(frozen=True)
class InstinctiveScheduleResult:
    """Generated opportunity blocks and a distinct placement or gate failure.

    ``failure_kind`` is ``None`` exactly when the run is feasible; otherwise
    it is a :class:`FailureKind` member and ``failure_reasons`` holds the
    unique validity-gate failure codes (empty for
    ``FailureKind.NO_VALID_SLEEP_PLACEMENT``)."""
    sleep_blocks: list[dict]
    sol_trigger_minutes: float
    seed: int | None
    is_feasible: bool
    re_failed: bool
    failure_reasons: list[str]
    failure_kind: FailureKind | None = None


def simulate_instinctive_schedule(timeline_snapshot, *, reference_time_utc,
                                 horizon_hours=120.0, sol_trigger_minutes=SOL_HARD_GATE_MINUTES,
                                 seed=None, enable_sleep_inertia=True):
    """Generate a schedule on a five-minute decision grid; jitter is at most five minutes.

    ``enable_sleep_inertia`` defaults to ``True`` (calibrated McCauley et al.
    2024 overlay) and can be set explicitly to ``False`` to disable it.
    Work-adjacent non-sleepable spans (Duty / flight / commute) and locked
    fixed Commitments are subtracted from the free windows; generated blocks
    are judged by the single-track Layer 2 gate with zero sleep buffer.
    """
    validate_horizon(horizon_hours, GRID_STEP_HOURS)
    if not isinstance(sol_trigger_minutes, (int, float)) or isinstance(sol_trigger_minutes, bool) \
            or not math.isfinite(sol_trigger_minutes) or sol_trigger_minutes <= 0:
        raise ValueError('sol_trigger_minutes must be positive and finite')
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError('seed must be an integer or None')
    if not isinstance(enable_sleep_inertia, bool):
        raise ValueError('enable_sleep_inertia must be boolean')
    t0 = dt(reference_time_utc)
    if t0 < dt(timeline_snapshot['now_utc']):
        raise ValueError('reference_time_utc precedes the snapshot knowledge cutoff')
    end = t0 + timedelta(hours=horizon_hours)
    core = api.compute(deepcopy(timeline_snapshot), [], start_utc=stamp(t0),
                       end_utc=stamp(end), mode='forecast',
                       enable_sleep_inertia=enable_sleep_inertia)
    snapshot = core['normalized']['snapshot']
    profile = snapshot['profile']
    zone = profile.get('home_timezone', 'UTC')
    replay_context = ReplayContext(snapshot, core['actual_sleep'], t0, end)
    free = subtract_spans([(t0, end)], merge(duty_spans(snapshot['events'])
                                             + fixed_commitment_spans(snapshot['events'])))
    phase = PhaseTrack(core['trace'])
    blocks = []
    rng = random.Random(seed) if seed is not None else None
    step = timedelta(minutes=INSTINCTIVE_STEP_MINUTES)
    for free_start, free_end in free:
        cursor = free_start
        while cursor < free_end:
            trajectory = replay_context.trajectory(blocks)
            clock = local_clock_hours(cursor, home_timezone=zone)
            state = trajectory.state_at(cursor)
            sol = sleep_latency_minutes(state, clock_hours=clock, phase_offset_hours=phase.at(cursor))
            if sol > sol_trigger_minutes:
                cursor += step
                continue
            onset = cursor + timedelta(minutes=rng.uniform(0, INSTINCTIVE_JITTER_MINUTES) if rng else 0)
            if onset >= free_end:
                break
            state = trajectory.state_at(onset)
            clock = local_clock_hours(onset, home_timezone=zone)
            sol = sleep_latency_minutes(state, clock_hours=clock, phase_offset_hours=phase.at(onset))
            natural = spontaneous_sleep_duration_hours(state, onset_clock_hours=clock,
                phase_offset_hours=phase.at(onset), mode=MODE_BPRIME,
                max_hours=natural_search_hours((free_end - onset).total_seconds() / 3600.0))
            if sol > sol_trigger_minutes or (natural is not None and natural <= BIFURCATION_LONG_HOURS):
                cursor += step
                continue
            wake = free_end if natural is None else min(free_end, onset + timedelta(hours=natural))
            if rng:
                wake -= timedelta(minutes=rng.uniform(0, INSTINCTIVE_JITTER_MINUTES))
            duration = (wake - onset).total_seconds() / 3600
            # Single-track physical feasibility: Eq 18 only binds at SOL >= 15 min.
            if sol >= EQ18_SOL_MINUTES and duration < EQ18_MIN_PLAN_HOURS:
                cursor += step
                continue
            blocks.append({'id': f'instinctive-{len(blocks)}', 'start_utc': stamp(onset),
                           'end_utc': stamp(wake), 'timezone': zone})
            core = api.compute(deepcopy(timeline_snapshot), deepcopy(blocks), start_utc=stamp(t0),
                               end_utc=stamp(end), mode='forecast',
                               enable_sleep_inertia=enable_sleep_inertia)
            phase = PhaseTrack(core['trace'])
            cursor = wake + step
    report = evaluate_sleep_plan(timeline_snapshot, blocks, reference_time_utc=stamp(t0),
                                 horizon_hours=horizon_hours,
                                 enable_sleep_inertia=enable_sleep_inertia)
    reasons = list(dict.fromkeys(reason.code for reason in report.validity_gate.failure_reasons))
    if not blocks:
        kind = FailureKind.NO_VALID_SLEEP_PLACEMENT
    elif not report.validity_gate.passed:
        kind = FailureKind.GATE_FAILURE
    else:
        kind = None
    return InstinctiveScheduleResult(blocks, float(sol_trigger_minutes), seed, kind is None,
                                     kind is not None, reasons, kind)
