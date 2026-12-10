"""Deterministic issue report for a complete planned sleep timeline."""
from math import isfinite
import hashlib
import json
from pathlib import Path

from app.contracts.time import dt, interval, stamp
from app.sleep_model.api import advance_pressure
from app.sleep_model.contracts import VERSION as MODEL_VERSION, physiological_configuration
from app.sleep_model.literature import (MODE_BPRIME, advance_ump, alertness_impairment,
                                        cliff_analysis, initial_ump_state, latency_band,
                                        local_clock_hours, sleep_latency_minutes,
                                        soft_feasibility_score,
                                        spontaneous_sleep_duration_hours,
                                        state_from_sleep_history)

PRESSURE_THRESHOLDS = {'onset_threshold': .4, 'maintenance_threshold': .05}
CALIBRATION_DIR = Path(__file__).resolve().parents[2] / 'fixtures' / 'sleep-feasibility-review'


def pressure_thresholds(config):
    """Use frozen thresholds only after a matching holdout report passes."""
    try:
        frozen_raw = (CALIBRATION_DIR / 'frozen-calibration.json').read_bytes()
        frozen = json.loads(frozen_raw)
        report = json.loads((CALIBRATION_DIR / 'holdout-report.json').read_bytes())
        cases = (CALIBRATION_DIR / 'cases.jsonl').read_bytes()
        onset, maintenance = frozen['onset_threshold'], frozen['maintenance_threshold']
        if (report['matches_all'] is True and report['coverage_complete'] is True and report['observations']
                and all(row.get('match') is True for row in report['observations'])
                and report['frozen_sha256'] == hashlib.sha256(frozen_raw).hexdigest()
                and frozen['cases_sha256'] == hashlib.sha256(cases).hexdigest()
                and frozen['model_version'] == MODEL_VERSION
                and all(config[key] == frozen['pressure_config'][key] for key in ('tau_w', 'tau_s'))
                and isinstance(onset, (int, float)) and isinstance(maintenance, (int, float))
                and 0 <= maintenance < onset <= 1):
            return {'onset_threshold': onset, 'maintenance_threshold': maintenance}, 'human_calibrated'
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return dict(PRESSURE_THRESHOLDS), 'v1'


def check_sleep_feasibility(proposals, *, anchor_utc, initial_s,
                            onset_threshold=None, maintenance_threshold=None, pressure_config=None):
    """Evaluate ordered proposals from a fixed, awake pressure anchor.

    Each proposal contains id, start_utc and end_utc. Planned sleep is
    assumed to occur in full, including when it produces an issue.
    """
    if onset_threshold is None and maintenance_threshold is None:
        thresholds, threshold_status = pressure_thresholds(physiological_configuration(pressure_config))
        onset_threshold = thresholds['onset_threshold']
        maintenance_threshold = thresholds['maintenance_threshold']
    else:
        threshold_status = 'provided'
    values = (initial_s, onset_threshold, maintenance_threshold)
    if any(not isinstance(v, (float, int)) or not isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError('pressure and thresholds must be finite values in [0, 1]')
    if onset_threshold <= maintenance_threshold:
        raise ValueError('onset threshold must exceed maintenance threshold')

    cursor = dt(anchor_utc)
    pressure = initial_s
    previous = None
    seen = set()
    issues = []
    checks = []
    for proposal in proposals:
        identifier = proposal['id']
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError('proposal IDs must be unique nonempty strings')
        seen.add(identifier)
        start, end = dt(proposal['start_utc']), dt(proposal['end_utc'])
        if start < cursor or end <= start:
            raise ValueError('proposals must be ordered, non-overlapping and after anchor')
        gap = (start - cursor).total_seconds() / 3600
        pressure = advance_pressure(pressure, gap, asleep=False, config=pressure_config)
        context = {'proposal_id': identifier}
        if previous is not None:
            context.update(previous_proposal_id=previous, awake_gap_hours=gap)
        onset = dict(context, type='sleep_onset_pressure_low', time_utc=stamp(start),
                     pressure=pressure, threshold=onset_threshold)
        checks.append(dict(onset, status='fail' if pressure < onset_threshold else 'pass'))
        if pressure < onset_threshold:
            issues.append(onset)
        pressure = advance_pressure(pressure, (end - start).total_seconds() / 3600, asleep=True, config=pressure_config)
        maintenance = dict(context, type='sleep_maintenance_pressure_low', time_utc=stamp(end),
                           pressure=pressure, threshold=maintenance_threshold)
        checks.append(dict(maintenance, status='fail' if pressure < maintenance_threshold else 'pass'))
        if pressure < maintenance_threshold:
            issues.append(maintenance)
        previous, cursor = identifier, end
    return {'issues': issues, 'checks': checks, 'threshold_status': threshold_status,
            'model_version': MODEL_VERSION, 'onset_threshold': onset_threshold,
            'maintenance_threshold': maintenance_threshold}


def assess_soft_feasibility(proposals, *, anchor_utc, observed_sleep=(), initial_state=None,
                            phase_offset_hours=0.0, home_timezone='UTC', mode=MODE_BPRIME,
                            lookback_days=4.0):
    """UMP/Vital-Lopez soft feasibility over ordered sleep proposals.

    Complements (never replaces) :func:`check_sleep_feasibility`: the legacy
    hard-threshold issue report keeps its semantics, while this layer adds the
    continuous published-equation metrics per proposal -- predicted onset
    latency in minutes with band and soft score (Eq 2), spontaneous sleep
    duration (Eq 3), the truncation deficit against the planned window, the
    lost natural sleep when duty cuts a longer spontaneous sleep short, and
    the bifurcation (cliff) margin around each onset.

    The UMP kernel carries its own state ``(S ms, d)``: it replays
    ``observed_sleep`` (event dicts or (start, end) pairs) from the well-rested
    Vital-Lopez prior over ``lookback_days``, then advances through the same
    wake gaps and planned sleep windows as the hard checks (planned sleep is
    assumed to occur in full). ``phase_offset_hours`` is the injected internal
    circadian offset delta_phi(t) from the Forger99/Breslow13 oscillator.
    Invalid orderings raise ``ValueError`` like the hard checks.
    """
    anchor = dt(anchor_utc)
    pairs = []
    for record in observed_sleep:
        if isinstance(record, dict):
            a, b = interval(record)
        else:
            a, b = record
        if b > anchor:
            b = anchor
        if a < b:
            pairs.append((a, b))
    state = state_from_sleep_history(pairs, anchor_utc=anchor, initial=initial_state,
                                     lookback_days=lookback_days, mode=mode)
    cursor = anchor
    seen = set()
    rows = []
    for proposal in proposals:
        identifier = proposal['id']
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError('proposal IDs must be unique nonempty strings')
        seen.add(identifier)
        start, end = dt(proposal['start_utc']), dt(proposal['end_utc'])
        if start < cursor or end <= start:
            raise ValueError('proposals must be ordered, non-overlapping and after anchor')
        gap_hours = (start - cursor).total_seconds() / 3600.0
        state = advance_ump(state, gap_hours, asleep=False, mode=mode)
        onset_clock = local_clock_hours(start, home_timezone=home_timezone)
        planned_hours = (end - start).total_seconds() / 3600.0
        latency = sleep_latency_minutes(state, clock_hours=onset_clock,
                                        phase_offset_hours=phase_offset_hours)
        natural = spontaneous_sleep_duration_hours(state, onset_clock_hours=onset_clock,
                                                   phase_offset_hours=phase_offset_hours,
                                                   mode=mode)
        cliff = cliff_analysis(state, state_clock_hours=onset_clock,
                               planned_onset_clock_hours=onset_clock,
                               phase_offset_hours=phase_offset_hours, mode=mode)
        rows.append({
            'proposal_id': identifier,
            'start_utc': stamp(start), 'end_utc': stamp(end),
            'sleep_latency_minutes': latency,
            'latency_band': latency_band(latency),
            'soft_score': soft_feasibility_score(latency),
            'alertness_ms': alertness_impairment(state[0], state[1], onset_clock,
                                                 phase_offset_hours=phase_offset_hours),
            'spontaneous_sleep_duration_hours': natural,
            'planned_hours': planned_hours,
            'truncation_deficit_hours': (max(0.0, planned_hours - natural)
                                         if natural is not None else 0.0),
            'lost_natural_sleep_hours': (max(0.0, natural - planned_hours)
                                         if natural is not None else None),
            'critical_onset_clock_hours': cliff['critical_onset_clock_hours'],
            'cliff_margin_hours': cliff['cliff_margin_hours'],
            'cliff_side': cliff['cliff_side'],
            'onset_clock_hours': onset_clock,
        })
        state = advance_ump(state, planned_hours, asleep=True, mode=mode)
        cursor = end
    return {
        'kernel': 'ump-vl2021-' + mode,
        'model_version': MODEL_VERSION,
        'anchor_utc': stamp(anchor),
        'phase_offset_hours': phase_offset_hours,
        'home_timezone': home_timezone,
        'proposals': rows,
        'assumptions': [
            'UMP soft metrics replay observed sleep history from the well-rested '
            'Vital-Lopez prior over a %g-day lookback' % lookback_days,
            'planned sleep is assumed to occur in full after the forecast cutoff',
            'model outputs are model calculations, not clinical fatigue or fitness judgments',
        ],
    }
