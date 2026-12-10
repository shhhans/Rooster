"""Opportunities, forecasts, and observations never share a semantic label."""
from datetime import timedelta
from .normalize import dt, interval, stamp, merge
from .ump import (advance_ump, cliff_analysis, latency_band, local_clock_hours,
                  sleep_latency_minutes, soft_feasibility_score,
                  spontaneous_sleep_duration_hours)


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


def sleep_expectation(block_start_utc, block_end_utc, *, state=None, phase_offset_hours=0.0,
                      home_timezone='UTC', mode='bprime'):
    """UMP/Vital-Lopez physiological expectation for one planned sleep block.

    Continuous, serializable counterpart of the legacy latency/early-minute
    engineering forecast: predicted onset latency (Eq 2, minutes) with its
    band and soft score, spontaneous duration (Eq 3, hours), and the
    truncation/lost-sleep gaps against the planned window, plus the
    bifurcation (cliff) margin around the planned onset. ``state`` is an
    ``(S_ms, d)`` UMP kernel state and defaults to the well-rested prior.
    """
    start, end = dt(block_start_utc), dt(block_end_utc)
    if end <= start:
        raise ValueError('invalid sleep block interval')
    if state is None:
        from .ump import initial_ump_state
        state = initial_ump_state()
    current = tuple(state)
    onset_clock = local_clock_hours(start, home_timezone=home_timezone)
    planned_hours = (end - start).total_seconds() / 3600.0
    latency = sleep_latency_minutes(current, clock_hours=onset_clock,
                                    phase_offset_hours=phase_offset_hours)
    natural = spontaneous_sleep_duration_hours(current, onset_clock_hours=onset_clock,
                                               phase_offset_hours=phase_offset_hours,
                                               mode=mode)
    cliff = cliff_analysis(current, state_clock_hours=onset_clock,
                           planned_onset_clock_hours=onset_clock,
                           phase_offset_hours=phase_offset_hours, mode=mode)
    return {
        'sleep_latency_minutes': latency,
        'latency_band': latency_band(latency),
        'soft_score': soft_feasibility_score(latency),
        'spontaneous_sleep_duration_hours': natural,
        'planned_hours': planned_hours,
        'truncation_deficit_hours': max(0.0, planned_hours - natural) if natural is not None else 0.0,
        'lost_natural_sleep_hours': max(0.0, natural - planned_hours) if natural is not None else None,
        'critical_onset_clock_hours': cliff['critical_onset_clock_hours'],
        'cliff_margin_hours': cliff['cliff_margin_hours'],
        'cliff_side': cliff['cliff_side'],
        'onset_clock_hours': onset_clock,
        'phase_offset_hours': phase_offset_hours,
        'kernel': 'ump-vl2021-' + mode,
    }
