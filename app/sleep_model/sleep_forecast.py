"""Opportunities, forecasts, and observations never share a semantic label."""
import math
from datetime import timedelta
from .normalize import dt, interval, stamp, merge
from .ump import (MODE_BPRIME, advance_ump, alertness_impairment, cliff_analysis,
                  initial_ump_state, kernel_label, latency_band, local_clock_hours,
                  sleep_latency_minutes, soft_feasibility_score,
                  spontaneous_sleep_duration_hours, wrap_pm12)


def forecast_sleep(blocks, config):
    result = []
    for b in blocks:
        a, end = interval(b)
        start = a + timedelta(minutes=config['latency_minutes'])
        end -= timedelta(minutes=config['early_minutes'])
        if end > start:
            result.append({'id': b['id']+'-predicted', 'opportunity_id': b['id'],
                           'start_utc': stamp(start), 'end_utc': stamp(end),
                           'role': b.get('role', 'main'), 'source': 'predicted',
                           'episode_id': b.get('parent_sleep_episode_id', b['id'])})
    # Adjacent sleep without a wake interval is one physiological sleep episode.
    return result


def sleep_hours(records, start, end):
    return sum((b-a).total_seconds()/3600 for a,b in merge(
        (max(start,a),min(end,b)) for e in records for a,b in [interval(e)] if a < end and b > start))


def soft_metrics_row(state, *, onset_utc, end_utc, phase_offset_hours, home_timezone,
                     mode=MODE_BPRIME, with_alertness=True, melatonin_phase_shift_hours=0.0):
    """Single shared builder for the continuous UMP/Vital-Lopez soft metrics.

    Both :func:`sleep_expectation` (one planned block) and the planning-layer
    ordered-proposal soft-feasibility assessment build their rows here, so the
    two surfaces cannot drift apart.

    ``state`` is an ``(S_ms, d)`` UMP kernel state at ``onset_utc``;
    ``phase_offset_hours`` is the internal circadian offset delta_phi in the
    ``home_timezone`` evaluation frame (the caller matches oscillator state
    and clock instant). ``melatonin_phase_shift_hours`` is the exogenous-
    melatonin chronobiotic contribution to delta_phi at the evaluated onset
    (the dose-channel phase shift the pipeline/planning computed from the
    supplied ``melatonin_doses``); the two offsets combine into the single
    circadian phase that drives SOL, natural duration, truncation gap and the
    bifurcation margins. Field semantics:

    - ``unfilled_plan_hours``: planned window longer than the predicted natural
      sleep -- plan time that natural sleep cannot fill;
    - ``truncation_deficit_hours``: natural sleep lost because duty/wake
      truncates it (``natural > planned``); the sleep-science "truncation
      deficit" (the pre-rework ``lost_natural_sleep_hours`` value, renamed so
      the two gaps cannot be confused);
    - ``cliff_*``: distance and side of the Eq (3) short-nap/long-sleep
      bifurcation around the planned onset (state-dependent local time;
      15:00-17:00 for the published V12 sleep-deprived anchor state).
    """
    start = dt(onset_utc)
    end = dt(end_utc)
    if end <= start:
        raise ValueError('invalid sleep block interval')
    if not isinstance(melatonin_phase_shift_hours, (int, float)) or \
            isinstance(melatonin_phase_shift_hours, bool) or \
            not math.isfinite(melatonin_phase_shift_hours):
        raise ValueError('melatonin_phase_shift_hours must be a finite number')
    melatonin_phase_shift_hours = float(melatonin_phase_shift_hours)
    if melatonin_phase_shift_hours == 0.0:
        combined_phase = phase_offset_hours
    else:
        combined_phase = wrap_pm12(phase_offset_hours + melatonin_phase_shift_hours)
    onset_clock = local_clock_hours(start, home_timezone=home_timezone)
    planned_hours = (end - start).total_seconds() / 3600.0
    latency = sleep_latency_minutes(state, clock_hours=onset_clock,
                                    phase_offset_hours=combined_phase)
    natural = spontaneous_sleep_duration_hours(state, onset_clock_hours=onset_clock,
                                               phase_offset_hours=combined_phase,
                                               mode=mode)
    cliff = cliff_analysis(state, state_clock_hours=onset_clock,
                           planned_onset_clock_hours=onset_clock,
                           phase_offset_hours=combined_phase, mode=mode)
    row = {
        'sleep_latency_minutes': latency,
        'latency_band': latency_band(latency),
        'soft_score': soft_feasibility_score(latency),
        'alertness_ms': alertness_impairment(state[0], state[1], onset_clock,
                                             phase_offset_hours=combined_phase),
        'spontaneous_sleep_duration_hours': natural,
        'planned_hours': planned_hours,
        'unfilled_plan_hours': (max(0.0, planned_hours - natural)
                                if natural is not None else 0.0),
        'truncation_deficit_hours': (max(0.0, natural - planned_hours)
                                     if natural is not None else None),
        'critical_onset_clock_hours': cliff['critical_onset_clock_hours'],
        'cliff_margin_hours': cliff['cliff_margin_hours'],
        'cliff_side': cliff['cliff_side'],
        'onset_clock_hours': onset_clock,
        'phase_offset_hours': phase_offset_hours,
        'melatonin_phase_shift_hours': melatonin_phase_shift_hours,
        'kernel': kernel_label(mode),
    }
    if not with_alertness:
        del row['alertness_ms']
    return row


def sleep_expectation(block_start_utc, block_end_utc, *, state=None, phase_offset_hours=0.0,
                      home_timezone='UTC', mode=MODE_BPRIME, melatonin_phase_shift_hours=0.0):
    """UMP/Vital-Lopez physiological expectation for one planned sleep block.

    Continuous, serializable counterpart of the legacy latency/early-minute
    engineering forecast: predicted onset latency (Eq 2, minutes) with its
    band and soft score, spontaneous duration (Eq 3, hours), the unfilled-plan
    and truncation-deficit gaps against the planned window, and the
    bifurcation (cliff) margin around the planned onset. ``state`` is an
    ``(S_ms, d)`` UMP kernel state and defaults to the well-rested prior.
    ``melatonin_phase_shift_hours`` folds the exogenous-melatonin chronobiotic
    phase contribution (computed for the supplied oral doses by the pipeline
    phase channel) into the circadian phase of every evaluation; the row
    reports it separately.
    """
    if state is None:
        state = initial_ump_state()
    return soft_metrics_row(tuple(state), onset_utc=block_start_utc, end_utc=block_end_utc,
                            phase_offset_hours=phase_offset_hours,
                            home_timezone=home_timezone, mode=mode, with_alertness=False,
                            melatonin_phase_shift_hours=melatonin_phase_shift_hours)
