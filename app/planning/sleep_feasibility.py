"""Deterministic issue report for a complete planned sleep timeline."""
from math import isfinite
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from app.contracts.time import dt, interval, stamp
from app.sleep_model.api import advance_pressure, soft_metrics_row
from app.sleep_model.contracts import VERSION as MODEL_VERSION, physiological_configuration
from app.sleep_model.literature import (MODE_BPRIME, advance_ump, initial_ump_state,
                                        kernel_label, state_from_sleep_history)

PRESSURE_THRESHOLDS = {'onset_threshold': .4, 'maintenance_threshold': .05}
CALIBRATION_DIR = Path(__file__).resolve().parents[2] / 'fixtures' / 'sleep-feasibility-review'

#: Soft-risk and physiological-feasibility thresholds of the UMP/Vital-Lopez
#: layer. Advisory thresholds flag caution; severe thresholds grade a proposal
#: as physiologically ``infeasible`` and drive the reactive review verdict,
#: replacing/softening legacy DBB84 hard pressure cutoffs.
SOFT_LATENCY_RESISTED_MINUTES = 15.0    # 'resisted' latency-band advisory boundary
SOFT_LATENCY_INFEASIBLE_MINUTES = 30.0  # severe onset-latency infeasibility boundary
SOFT_TRUNCATION_HOURS = 1.0             # natural-sleep truncation advisory threshold
SOFT_SEVERE_TRUNCATION_HOURS = 3.0      # severe natural-sleep truncation infeasibility threshold
SOFT_CLIFF_MARGIN_HOURS = 1.0           # proximity to the short-nap/long-sleep bifurcation
SOFT_MIN_SPONTANEOUS_HOURS = 0.25       # minimum viable spontaneous sleep for >=1 h plans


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


def _finite_offset(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(name + ' must be a finite number')
    return float(value)


def _resolve_phase_offsets(proposals, phase_offset_hours, proposal_phase_offsets):
    """Effective per-proposal delta_phi values (validated, keyed by id)."""
    scalar = _finite_offset(phase_offset_hours, 'phase_offset_hours')
    identifiers = [p['id'] for p in proposals]
    if proposal_phase_offsets is None:
        return {identifier: scalar for identifier in identifiers}
    if isinstance(proposal_phase_offsets, dict):
        unknown = sorted(set(proposal_phase_offsets) - set(identifiers))
        missing = [identifier for identifier in identifiers
                   if identifier not in proposal_phase_offsets]
        if unknown or missing:
            raise ValueError('proposal_phase_offsets must cover exactly the proposal ids')
        return {identifier: _finite_offset(proposal_phase_offsets[identifier],
                                           'proposal_phase_offsets[%s]' % identifier)
                for identifier in identifiers}
    values = list(proposal_phase_offsets)
    if len(values) != len(proposals):
        raise ValueError('proposal_phase_offsets sequence must match the proposal count')
    return {identifier: _finite_offset(value, 'proposal_phase_offsets')
            for identifier, value in zip(identifiers, values)}


def _resolve_proposal_timezones(proposals, home_timezone, proposal_timezones):
    """Effective per-proposal evaluation timezone (validated, keyed by id)."""
    ZoneInfo(home_timezone)
    identifiers = [p['id'] for p in proposals]
    if proposal_timezones is None:
        resolved = {p['id']: p.get('timezone') or home_timezone for p in proposals}
    elif isinstance(proposal_timezones, dict):
        unknown = sorted(set(proposal_timezones) - set(identifiers))
        missing = [identifier for identifier in identifiers
                   if identifier not in proposal_timezones]
        if unknown or missing:
            raise ValueError('proposal_timezones must cover exactly the proposal ids')
        resolved = {p['id']: p.get('timezone') or proposal_timezones[p['id']] or home_timezone
                    for p in proposals}
    else:
        values = list(proposal_timezones)
        if len(values) != len(proposals):
            raise ValueError('proposal_timezones sequence must match the proposal count')
        resolved = {p['id']: p.get('timezone') or tz or home_timezone
                    for p, tz in zip(proposals, values)}
    for zone in resolved.values():
        ZoneInfo(zone)
    return resolved


def _proposal_soft_grade(row):
    """Classify a proposal's UMP continuous metrics as feasible / caution / infeasible."""
    latency = row['sleep_latency_minutes']
    deficit = row['truncation_deficit_hours'] or 0.0
    natural = row['spontaneous_sleep_duration_hours']
    if (latency > SOFT_LATENCY_INFEASIBLE_MINUTES
            or deficit >= SOFT_SEVERE_TRUNCATION_HOURS
            or (natural is not None and natural < SOFT_MIN_SPONTANEOUS_HOURS
                and row['planned_hours'] >= 1.0)):
        return 'infeasible'
    if (latency > SOFT_LATENCY_RESISTED_MINUTES
            or deficit > SOFT_TRUNCATION_HOURS
            or (row['critical_onset_clock_hours'] is not None
                and row['cliff_margin_hours'] is not None
                and -SOFT_CLIFF_MARGIN_HOURS <= row['cliff_margin_hours'] < 0.0)):
        return 'caution'
    return 'feasible'


def _soft_issues(rows):
    """Structured soft issues and advisories read directly off continuous metrics."""
    issues = []
    for row in rows:
        context = {
            'proposal_id': row['proposal_id'],
            'start_utc': row['start_utc'],
            'end_utc': row['end_utc'],
            'sol_minutes': row['sleep_latency_minutes'],
            'spontaneous_duration_hours': row['spontaneous_sleep_duration_hours'],
            'truncation_deficit_hours': row['truncation_deficit_hours'],
            'cliff_margin_hours': row['cliff_margin_hours'],
            'soft_grade': row['soft_grade'],
        }
        if row['sleep_latency_minutes'] > SOFT_LATENCY_INFEASIBLE_MINUTES:
            issues.append({**context,
                'type': 'soft_onset_latency', 'severity': 'infeasible',
                'metric': 'sleep_latency_minutes', 'value': row['sleep_latency_minutes'],
                'threshold': SOFT_LATENCY_INFEASIBLE_MINUTES,
                'message': 'predicted sleep-onset latency exceeds the physiological '
                           'feasibility threshold (severe wake-maintenance-zone SOL)'})
        elif row['sleep_latency_minutes'] > SOFT_LATENCY_RESISTED_MINUTES:
            issues.append({**context,
                'type': 'soft_onset_latency', 'severity': 'advisory',
                'metric': 'sleep_latency_minutes', 'value': row['sleep_latency_minutes'],
                'threshold': SOFT_LATENCY_RESISTED_MINUTES,
                'message': 'predicted sleep-onset latency is in the resisted band '
                           '(wake-maintenance-zone SOL risk)'})
        deficit = row['truncation_deficit_hours'] or 0.0
        if deficit >= SOFT_SEVERE_TRUNCATION_HOURS:
            issues.append({**context,
                'type': 'soft_truncation_deficit', 'severity': 'infeasible',
                'metric': 'truncation_deficit_hours', 'value': deficit,
                'threshold': SOFT_SEVERE_TRUNCATION_HOURS,
                'message': 'duty truncates the predicted natural sleep beyond the '
                           'severe physiological infeasibility threshold'})
        elif deficit > SOFT_TRUNCATION_HOURS:
            issues.append({**context,
                'type': 'soft_truncation_deficit', 'severity': 'advisory',
                'metric': 'truncation_deficit_hours', 'value': deficit,
                'threshold': SOFT_TRUNCATION_HOURS,
                'message': 'duty truncates the predicted natural sleep by more than '
                           'the flagging threshold'})
        natural = row['spontaneous_sleep_duration_hours']
        if natural is not None and natural < SOFT_MIN_SPONTANEOUS_HOURS and row['planned_hours'] >= 1.0:
            issues.append({**context,
                'type': 'soft_spontaneous_duration', 'severity': 'infeasible',
                'metric': 'spontaneous_sleep_duration_hours', 'value': natural,
                'threshold': SOFT_MIN_SPONTANEOUS_HOURS,
                'message': 'predicted spontaneous sleep duration cannot sustain the '
                           'planned sleep window'})
        if row['critical_onset_clock_hours'] is not None \
                and row['cliff_margin_hours'] is not None \
                and -SOFT_CLIFF_MARGIN_HOURS <= row['cliff_margin_hours'] < 0.0:
            issues.append({**context,
                'type': 'soft_cliff_margin', 'severity': 'advisory',
                'metric': 'cliff_margin_hours', 'value': row['cliff_margin_hours'],
                'threshold': SOFT_CLIFF_MARGIN_HOURS,
                'message': 'planned onset sits on the short-nap side within the flagging '
                           'margin of the short-nap/long-sleep bifurcation boundary'})
    return issues


def assess_soft_feasibility(proposals, *, anchor_utc, observed_sleep=(), initial_state=None,
                            phase_offset_hours=0.0, proposal_phase_offsets=None,
                            proposal_timezones=None, home_timezone='UTC',
                            mode=MODE_BPRIME, lookback_days=4.0):
    """UMP/Vital-Lopez soft feasibility over ordered sleep proposals.

    Evaluates the continuous published-equation metrics per proposal (built by
    the shared ``soft_metrics_row`` builder), assigns a per-proposal
    ``soft_grade`` ('feasible', 'caution', or 'infeasible'), and derives
    structured ``soft_issues`` with ``severity`` ('advisory' or 'infeasible'),
    along with composite ``soft_grade``, ``soft_feasible``, and ``soft_status``
    ('ok' or 'risk').

    The UMP kernel carries its own state ``(S ms, d)``: it replays
    ``observed_sleep`` (event dicts or (start, end) pairs) from the well-rested
    Vital-Lopez prior over ``lookback_days``, then advances through the same
    wake gaps and planned sleep windows as the legacy checks (planned sleep is
    assumed to occur in full).

    Each proposal is evaluated in its own resolved timezone frame: the
    proposal's ``timezone`` when present, else ``proposal_timezones[id]`` when
    provided, else ``home_timezone``. Callers that infer a destination frame
    for ``proposal_phase_offsets`` must pass the same frame via
    ``proposal_timezones`` so ``onset_clock_hours`` and ``phase_offset_hours``
    always share one timezone frame.
    """
    anchor = dt(anchor_utc)
    offsets = _resolve_phase_offsets(proposals, phase_offset_hours, proposal_phase_offsets)
    timezones = _resolve_proposal_timezones(proposals, home_timezone, proposal_timezones)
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
        zone = timezones[identifier]
        row = soft_metrics_row(state, onset_utc=start, end_utc=end,
                               phase_offset_hours=offsets[identifier],
                               home_timezone=zone, mode=mode)
        row['proposal_id'] = identifier
        row['start_utc'] = stamp(start)
        row['end_utc'] = stamp(end)
        row['evaluation_timezone'] = zone
        row['soft_grade'] = _proposal_soft_grade(row)
        rows.append(row)
        state = advance_ump(state, row['planned_hours'], asleep=True, mode=mode)
        cursor = end
    issues = _soft_issues(rows)
    any_infeasible = any(row['soft_grade'] == 'infeasible' for row in rows)
    report_grade = 'infeasible' if any_infeasible else ('caution' if issues else 'feasible')
    return {
        'kernel': kernel_label(mode),
        'model_version': MODEL_VERSION,
        'anchor_utc': stamp(anchor),
        'phase_offset_hours': _finite_offset(phase_offset_hours, 'phase_offset_hours'),
        'home_timezone': home_timezone,
        'proposals': rows,
        'soft_issues': issues,
        'soft_status': 'ok' if not issues else 'risk',
        'soft_grade': report_grade,
        'soft_feasible': not any_infeasible,
        'assumptions': [
            'UMP soft metrics replay observed sleep history from the well-rested '
            'Vital-Lopez prior over a %g-day lookback' % lookback_days,
            'planned sleep is assumed to occur in full after the forecast cutoff',
            'UMP soft feasibility grades continuous SOL, spontaneous duration, '
            'truncation deficit, and cliff margin to soften legacy pressure thresholds',
            'model outputs are model calculations, not clinical fatigue or fitness judgments',
        ],
    }
