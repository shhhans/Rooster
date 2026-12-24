"""Strict Validity Gate with per-block diagnostics (Layer 2, ADR-0002).

Single-track physical feasibility, all evaluated through the locked Layer 1
kernel:

- hard constraints: zero overlap between candidate sleep blocks and the
  work-adjacent non-sleepable spans -- Duty / flight / commute -- or fixed
  Commitments (zsab144's operational separability premise);
- SOL hard gate 30 min / optimal band 15 min (Ohayon et al. 2017 NSF) and
  zsab144 Eq 18 (SOL >= 15 min requires planned >= 1.0 h);
- zsab144 Eq 17 (planned <= predicted spontaneous duration plus the one-minute
  rounding tolerance) for every Sleep Block.

The former 40 min hard track split, the NSF SE >= 85% hard rejection and the
15 min post-wake inertia buffer are gone from the gate: ``track``, duration
split, sleep efficiency and inertia-buffer flags remain in
:class:`BlockDiagnostics` as backward-compatible pure diagnostics. Post-wake
sleep inertia is Layer 1's continuous McCauley et al. (2024) dynamics, while
pre-duty preparation/commute buffer belongs to fixed Commitments on the
Timeline (ADR-0001 / ADR-0002).

Every block is evaluated in the profile's home frame against Layer 1's
entrained baseline (the frame of the evaluator's ``delta_phi`` track), so
relocated crew are judged by their internal phase, not a destination clock.
"""
from datetime import timedelta
from zoneinfo import ZoneInfo

from app.contracts.time import interval, overlap, stamp
from app.sleep_model.literature import (MODE_BPRIME, cliff_analysis,
                                        local_clock_hours, sleep_latency_minutes,
                                        spontaneous_sleep_duration_hours)

from .constants import (DUTY_EVENT_KINDS, EQ17_ROUNDING_TOLERANCE_HOURS,
                        EQ18_MIN_PLAN_HOURS, EQ18_SOL_MINUTES, INERTIA_BUFFER_HOURS,
                        NAP_MAX_HOURS, natural_search_hours, SOL_HARD_GATE_MINUTES,
                        SOL_OPTIMAL_BAND_MINUTES)
from .report import BlockDiagnostics, GateFailure, ValidityGate
from .sleep_math import realized_sleep_hours

TRACK_MAIN_SLEEP = 'main_sleep'
TRACK_STRATEGIC_NAP = 'strategic_nap'


def track_for(planned_hours):
    """Diagnostics-only duration label split at the NASA 40 min rest bound.

    Never a hard gate split: every Sleep Block is judged by the same
    single-track physical feasibility rules.
    """
    return TRACK_STRATEGIC_NAP if planned_hours <= NAP_MAX_HOURS else TRACK_MAIN_SLEEP


def fixed_commitment_spans(events):
    """Fixed (immovable) Commitment intervals: locked by explicit flag, with
    the legacy default of locked when the flag is absent."""
    return [interval(event) for event in events
            if event.get('kind') == 'commitment' and event.get('locked', True)]


def flexible_commitment_spans(events):
    """Flexible (negotiable) Commitment intervals for the life-compatibility
    metrics (never part of the hard constraints)."""
    return [interval(event) for event in events
            if event.get('kind') == 'commitment' and event.get('locked') is False]


def duty_spans(events):
    """Work-adjacent non-sleepable spans: Duty, flight and commute."""
    return [interval(event) for event in events
            if event.get('kind') in DUTY_EVENT_KINDS]


def _failure(code, block_id, detail):
    return GateFailure(code=code, block_id=block_id, detail=detail)


def assess_block(block, onset_state, onset_clock, phase_offset, *, wake_state, wake_clock, elapsed_wake,
                 duty, fixed_commitments):
    """One block's diagnostics: Layer 1 expectation + single-track gate."""
    start, end = interval(block)
    planned_hours = (end - start).total_seconds() / 3600.0
    track = track_for(planned_hours)
    reasons = []

    sol_minutes = sleep_latency_minutes(onset_state, clock_hours=onset_clock,
                                        phase_offset_hours=phase_offset)

    # Eq 3 search window shared with the Instinctive Sleeper (no explicit
    # longer window here, so the gate resolves against the same 18 h floor
    # the generator uses; ADR-0002 engineering boundaries).
    natural = spontaneous_sleep_duration_hours(onset_state, onset_clock_hours=onset_clock,
                                               phase_offset_hours=phase_offset,
                                               mode=MODE_BPRIME,
                                               max_hours=natural_search_hours())

    sol_optimal = sol_minutes <= SOL_OPTIMAL_BAND_MINUTES
    realized = realized_sleep_hours(planned_hours, sol_minutes, natural)
    efficiency = realized / planned_hours if planned_hours > 0 else 0.0
    unfilled = max(0.0, planned_hours - natural) if natural is not None else 0.0
    truncation = max(0.0, natural - planned_hours) if natural is not None else None

    cliff_margin = None
    if track == TRACK_MAIN_SLEEP:
        cliff = cliff_analysis(wake_state, state_clock_hours=wake_clock,
                               planned_onset_clock_hours=wake_clock + elapsed_wake,
                               search_hours=max(24.0, elapsed_wake + 2.0),
                               phase_offset_hours=phase_offset, mode=MODE_BPRIME)
        cliff_margin = cliff['cliff_margin_hours']

    # Hard constraints: work-adjacent spans and fixed commitments.
    for a, b in duty:
        if overlap((start, end), (a, b)):
            reasons.append(_failure('duty_overlap', block.get('id'),
                                    f'overlaps duty span {stamp(a)}..{stamp(b)}'))
    for a, b in fixed_commitments:
        if overlap((start, end), (a, b)):
            reasons.append(_failure('fixed_commitment_overlap', block.get('id'),
                                    f'overlaps fixed commitment {stamp(a)}..{stamp(b)}'))

    # Single-track SOL and duration rules for every Sleep Block.
    if sol_minutes > SOL_HARD_GATE_MINUTES:
        reasons.append(_failure('sol_above_hard_gate', block.get('id'),
                                f'SOL {sol_minutes:.1f} min exceeds the {SOL_HARD_GATE_MINUTES:g} min gate '
                                '(Ohayon 2017 NSF adult boundary)'))
    if sol_minutes >= EQ18_SOL_MINUTES and planned_hours < EQ18_MIN_PLAN_HOURS:
        reasons.append(_failure('sol_eq18_min_duration', block.get('id'),
                                f'SOL {sol_minutes:.1f} min >= {EQ18_SOL_MINUTES:g} min requires '
                                f'planned >= {EQ18_MIN_PLAN_HOURS:g} h (zsab144 Eq 18)'))
    if natural is not None and planned_hours > natural + EQ17_ROUNDING_TOLERANCE_HOURS:
        reasons.append(_failure('eq17_planned_exceeds_spontaneous', block.get('id'),
                                f'planned {planned_hours:.2f} h exceeds predicted spontaneous '
                                f'duration {natural:.2f} h (zsab144 Eq 17)'))

    # Legacy post-wake buffer flag kept as pure diagnostics (single-track gate
    # enforces no hard sleep buffer; 0 min).
    buffer_end = end + timedelta(hours=INERTIA_BUFFER_HOURS)
    inertia_ok = True
    for a, b in duty + fixed_commitments:
        if overlap((end, buffer_end), (a, b)):
            inertia_ok = False
            break
    return BlockDiagnostics(
        block_id=str(block.get('id')), start_utc=stamp(start), end_utc=stamp(end), track=track,
        planned_hours=planned_hours, sol_minutes=sol_minutes, sol_optimal=sol_optimal,
        spontaneous_duration_hours=natural, realized_sleep_hours=realized,
        sleep_efficiency=efficiency, unfilled_plan_hours=unfilled,
        truncation_deficit_hours=truncation, cliff_margin_hours=cliff_margin,
        inertia_buffer_ok=inertia_ok, passed=not reasons, failure_reasons=reasons)


def assess_validity(blocks, trajectories, phase_track, home_timezone, *, duty,
                    fixed_commitments):
    """Gate a candidate plan: per-block diagnostics + per-criterion flags."""
    diagnostics = []
    all_reasons = []
    for block in blocks:
        start, _ = interval(block)
        onset_clock = local_clock_hours(start, home_timezone=home_timezone)
        preceding = [segment for segment in trajectories.segments
                     if not segment[2] and segment[0] < start <= segment[1]]
        wake_start = preceding[-1][0] if preceding else start
        # Use the onset's fixed UTC offset for both clocks: this preserves
        # physical elapsed time across DST while matching the onset wall clock.
        # Hours since midnight in that fixed frame is the UTC wall clock
        # shifted by the offset (mod 24), so reuse the kernel's shared
        # hours-since-midnight arithmetic instead of a private copy (#16).
        onset_local = start.astimezone(ZoneInfo(home_timezone))
        offset_hours = onset_local.utcoffset().total_seconds() / 3600.0
        wake_clock = (local_clock_hours(wake_start, home_timezone='UTC')
                      + offset_hours) % 24.0
        elapsed_wake = (start - wake_start).total_seconds() / 3600.0
        diagnostics.append(assess_block(block, trajectories.state_at(start), onset_clock,
                                        phase_track.at(start),
                                        wake_state=trajectories.state_at(wake_start),
                                        wake_clock=wake_clock, elapsed_wake=elapsed_wake,
                                        duty=duty, fixed_commitments=fixed_commitments))
        all_reasons.extend(diagnostics[-1].failure_reasons)

    def criterion(code):
        return not any(reason.code == code for reason in all_reasons)

    criteria = {
        'hard_constraints': criterion('duty_overlap') and criterion('fixed_commitment_overlap'),
        'sol_hard_gate': criterion('sol_above_hard_gate'),
        'sol_eq18_min_duration': criterion('sol_eq18_min_duration'),
        'main_sleep_eq17_spontaneous': criterion('eq17_planned_exceeds_spontaneous'),
        # Backward-compatible diagnostic criterion keys: the single-track gate
        # no longer hard-rejects on SE >= 85% or the 15 min nap buffer.
        'main_sleep_sleep_efficiency': True,
        'nap_inertia_buffer': True,
    }
    return ValidityGate(passed=all(criteria.values()), criteria=criteria,
                        failure_reasons=all_reasons), diagnostics
