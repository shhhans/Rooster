"""Compare a local repair against the effective plan on the same facts."""
from datetime import timedelta

from app.contracts.time import dt, interval, overlap, stamp
from app.planning.engine import check_plan
from app.planning.sleep_deficit import check_sleep_deficit
from app.planning.sleep_feasibility import (assess_soft_feasibility, check_sleep_feasibility,
                                            pressure_thresholds)
from app.planning.metrics import measure
from app.planning.policy import planning_configuration
from app.planning.scoring import burden
from app.sleep_model.api import compute
from app.sleep_model.contracts import VERSION as MODEL_VERSION
from app.sleep_model.literature import entrained_baseline, sample_row_phase_offset
from app.sleep_model.ump import wrap_pm12

PRESSURE_ISSUES = {'sleep_onset_pressure_low', 'sleep_maintenance_pressure_low'}
SOFT_INFEASIBLE_ISSUES = {
    'soft_onset_latency', 'soft_truncation_deficit', 'soft_spontaneous_duration',
}


def _local_frame_at(events, at, fallback):
    """Timezone of the single location/environment span active at ``at``.

    The evaluation frame is where the person is, so a relocation mid-window
    evaluates its spans in the destination frame (the classic jet-lag
    reference). Ambiguous or absent location data falls back to the profile's
    ``home_timezone``.
    """
    zones = {e.get('timezone') for e in events
             if e.get('kind') in ('location', 'environment')
             and dt(e['start_utc']) <= at < dt(e['end_utc']) and e.get('timezone')}
    return zones.pop() if len(zones) == 1 else fallback


def _nearest_phase_offset(sampled_rows, at, *, eval_tz, baseline):
    """delta_phi at the trajectory row closest to ``at`` in ``eval_tz``."""
    if not sampled_rows:
        return 0.0
    instant, row = min(sampled_rows, key=lambda pair: abs((pair[0] - at).total_seconds()))
    return sample_row_phase_offset(
        row, instant, home_timezone=eval_tz, baseline=baseline, default=0.0)


def _nearest_melatonin_shift(sampled_rows, at):
    """Exogenous-melatonin chronobiotic shift at the row closest to ``at``.

    Rows carry ``melatonin_phase_shift_hours`` only when the evaluation ran
    with oral melatonin doses; without doses every row reads as 0.0 so the
    combined offset degenerates to the Forger99-only value.
    """
    if not sampled_rows:
        return 0.0
    _instant, row = min(sampled_rows, key=lambda pair: abs((pair[0] - at).total_seconds()))
    shift = row.get('melatonin_phase_shift_hours')
    return float(shift) if isinstance(shift, (int, float)) else 0.0


def _soft_feasibility(model, proposals, anchor):
    """Assess the UMP/Vital-Lopez soft layer with oscillator-matched deltas.

    Resolves one unified evaluation timezone ``eval_tz`` per proposal
    (``proposal.timezone`` -> active ``location``/``environment`` timezone ->
    ``home_timezone``) and passes that exact frame to both ``delta_phi``
    sampling and ``assess_soft_feasibility``, guaranteeing
    ``t_circ = t_local(eval_tz) + delta_phi(eval_tz)`` is strictly consistent.
    """
    snapshot = model['normalized']['snapshot']
    profile = snapshot['profile']
    home_timezone = profile.get('home_timezone', 'UTC')
    baseline = entrained_baseline(profile, model['provenance']['configuration'])
    rows = [(dt(row['time_utc']), row) for row in (model.get('full_trace') or model.get('trace') or [])
            if row.get('x') is not None and row.get('xc') is not None]
    anchor_frame = _local_frame_at(snapshot['events'], anchor, home_timezone)
    anchor_forger = _nearest_phase_offset(rows, anchor, eval_tz=anchor_frame, baseline=baseline)
    anchor_mel = _nearest_melatonin_shift(rows, anchor)
    # Without doses (or where the shift is zero) the offset stays exactly the
    # pre-dose value; the combined offset is wrapped only when a shift applies.
    anchor_offset = anchor_forger if anchor_mel == 0.0 else wrap_pm12(anchor_forger + anchor_mel)
    offsets = {}
    proposal_timezones = {}
    for proposal in proposals:
        eval_tz = proposal.get('timezone') or _local_frame_at(
            snapshot['events'], dt(proposal['start_utc']), home_timezone)
        proposal_timezones[proposal['id']] = eval_tz
        forger = _nearest_phase_offset(rows, dt(proposal['start_utc']), eval_tz=eval_tz,
                                       baseline=baseline)
        mel = _nearest_melatonin_shift(rows, dt(proposal['start_utc']))
        offsets[proposal['id']] = forger if mel == 0.0 else wrap_pm12(forger + mel)
    report = assess_soft_feasibility(
        proposals, anchor_utc=anchor, observed_sleep=model['actual_sleep'],
        phase_offset_hours=anchor_offset, proposal_phase_offsets=offsets,
        proposal_timezones=proposal_timezones, home_timezone=home_timezone)
    report['anchor_frame_timezone'] = anchor_frame
    return report


def _clamped_proposals(future, anchor):
    """Ordered future proposals with pre-anchor onsets clamped to the anchor."""
    return [dict(b, start_utc=stamp(max(anchor, dt(b['start_utc']))))
            for b in sorted(future, key=lambda b: dt(b['start_utc']))]


def review(snapshot, blocks, window, melatonin_doses=None):
    """Reactive review over ``window`` with an optional oral-melatonin dose list.

    ``melatonin_doses`` (``[{'time_utc', 'dose_mg'}, ...]``) is passed through
    to the physiological evaluation untouched: the dose-induced chronobiotic
    phase shift drives the UMP soft-feasibility metrics (SOL, spontaneous
    duration, truncation deficit, cliff margins) exactly as in the pipeline.
    The review never generates, recommends, or optimizes doses, and no
    timeline schema or Track is touched.
    """
    start, end = map(dt, window)
    events = [e for e in snapshot['events'] if e.get('end_utc')]
    future = [b for b in blocks if dt(b['end_utc']) > dt(snapshot['now_utc'])]
    facts = {e['id']: e for e in events + future}
    issues = []
    # Keep the whole context for constraint checks, then select local evidence.
    for check in check_plan(dict(snapshot, events=events), future):
        if check['status'] != 'fail' or check['id'] == 'block_horizon':
            continue
        ids = [check[k] for k in ('block_id', 'event_id', 'other_id') if check.get(k)]
        spans = [interval(facts[i]) for i in ids if i in facts]
        left = max(a for a, _ in spans) if spans else start
        right = min(b for _, b in spans) if spans else end
        if check['id'] == 'crew_rest_authorization' and check.get('block_id') in facts:
            left, right = interval(facts[check['block_id']])
        if left >= right or not overlap((left, right), (start, end)):
            continue
        issues.append({'type': 'hard_overlap' if check['id'].endswith('overlap') else 'hard_constraint',
                       'rule': check['id'], 'event_ids': ids, 'start_utc': stamp(left),
                       'end_utc': stamp(right), 'evidence': check,
                       'event_bounds': [{'event_id': i, 'start_utc': facts[i]['start_utc'], 'end_utc': facts[i]['end_utc']} for i in ids if i in facts]})
    result = {'issues': issues, 'feasible': not issues,
              'start_utc': stamp(start), 'end_utc': stamp(end), 'physiological_loss': None}
    if any(i['rule'] == 'sleep_overlap' for i in issues):
        result['model_unavailable'] = 'overlapping sleep opportunities'
        return result
    anchor = dt(snapshot['now_utc'])
    model = None
    legacy_pressure_issues = []
    try:
        model = compute(snapshot, future, start_utc=stamp(start), end_utc=stamp(end),
                        melatonin_doses=melatonin_doses)
        thresholds, threshold_status = pressure_thresholds(model['provenance']['configuration'])
        clamped = _clamped_proposals(future, anchor)
        pressure = check_sleep_feasibility(clamped,
            anchor_utc=anchor, initial_s=model['initial_state']['S'],
            pressure_config=model['provenance']['configuration'], **thresholds,
        )
        for issue in pressure['issues']:
            block = facts[issue['proposal_id']]
            if not overlap(interval(block), (start, end)):
                continue
            if issue['type'] == 'sleep_onset_pressure_low' and dt(block['start_utc']) < anchor:
                continue
            ids = [issue['proposal_id']]
            if issue.get('previous_proposal_id'):
                ids.append(issue['previous_proposal_id'])
            legacy_pressure_issues.append({
                'type': issue['type'], 'rule': issue['type'], 'event_ids': ids,
                'start_utc': block['start_utc'], 'end_utc': block['end_utc'], 'evidence': issue,
            })
        issues.extend(legacy_pressure_issues)
        result.update(feasible=not issues, legacy_hard_issues=list(legacy_pressure_issues),
                      sleep_pressure={
            'anchor_utc': stamp(anchor), 'initial_s': model['initial_state']['S'],
            'assumption': 'planned sleep occurs in full after the forecast cutoff',
            'threshold_status': threshold_status, 'model_version': MODEL_VERSION,
            'checks': [dict(check, status='not_evaluated') if
                       check['type'] == 'sleep_onset_pressure_low' and
                       dt(facts[check['proposal_id']]['start_utc']) < anchor else check
                       for check in pressure['checks']
                       if overlap(interval(facts[check['proposal_id']]), (start, end))],
            **thresholds,
        })
        duties = [e for e in model['normalized']['snapshot']['events'] if e['kind'] == 'duty']
        flights = [e for e in events if e['kind'] == 'flight']
        issues.extend(check_sleep_deficit(model['actual_sleep'], future, duties=duties, flights=flights,
                                         cutoff_utc=snapshot['now_utc'], start_utc=stamp(start),
                                         end_utc=stamp(end),
                                         config=model['provenance']['configuration'])['issues'])
        _, policy, full = planning_configuration(model['provenance']['configuration'])
        trace = [dict(row, burden=burden(row['S'], row['C'], row['inertia'], policy))
                 for row in model['trace']]
        metrics, loss = measure(trace, model['normalized']['snapshot'], model['effective_sleep'],
                                start, end, full, model['initial_state'])
        result.update(physiological_loss=loss if model['status'] == 'complete' else None,
                      assumptions=model['assumptions'],
                      task_burden=metrics['task_markers'])
    except ValueError as exc:
        result['model_unavailable'] = str(exc)
        # A successful hard-conflict check alone cannot establish that sleep
        # pressure is sufficient. Preserve any confirmed hard failures.
        if result['feasible']:
            result['feasible'] = None
    if model is not None:
        # Route 1 soft feasibility (UMP + Vital-Lopez 2021): continuous SOL,
        # spontaneous duration, truncation deficit, and cliff margin soften
        # legacy DBB84 hard pressure thresholds when UMP metrics are acceptable
        # and drive ``feasible = False`` on severe physiological infeasibility.
        # Guarded independently so a soft-layer ValueError falls back cleanly
        # to the legacy hard report without truncating it.
        try:
            soft = _soft_feasibility(model, _clamped_proposals(future, anchor), anchor)
            soft_by_id = {row['proposal_id']: row for row in soft['proposals']}
            soft_advisories = list(soft['soft_issues'])
            ump_infeasible_issues = []
            ump_infeasible_ids = set()
            for soft_issue in soft['soft_issues']:
                if soft_issue.get('severity') != 'infeasible':
                    continue
                pid = soft_issue['proposal_id']
                block = facts[pid]
                if not overlap(interval(block), (start, end)):
                    continue
                if soft_issue['type'] == 'soft_onset_latency' and dt(block['start_utc']) < anchor:
                    continue
                ump_infeasible_ids.add(pid)
                ump_infeasible_issues.append({
                    'type': soft_issue['type'], 'rule': soft_issue['type'],
                    'event_ids': [pid],
                    'start_utc': block['start_utc'], 'end_utc': block['end_utc'],
                    'sol_minutes': soft_issue['sol_minutes'],
                    'spontaneous_duration_hours': soft_issue['spontaneous_duration_hours'],
                    'truncation_deficit_hours': soft_issue['truncation_deficit_hours'],
                    'cliff_margin_hours': soft_issue['cliff_margin_hours'],
                    'soft_grade': soft_issue['soft_grade'],
                    'evidence': soft_issue,
                })
            # Reconcile legacy DBB84 pressure issues against UMP soft grading:
            # acceptable UMP metrics soften the hard failure into an advisory;
            # UMP-infeasible proposals are represented by UMP's own issues.
            reconciled = []
            for item in issues:
                if item['type'] not in PRESSURE_ISSUES:
                    reconciled.append(item)
                    continue
                pid = item['evidence']['proposal_id']
                soft_row = soft_by_id.get(pid)
                if soft_row is None:
                    reconciled.append(item)
                    continue
                if soft_row['soft_grade'] != 'infeasible':
                    soft_advisories.append({
                        'proposal_id': pid,
                        'start_utc': item['start_utc'],
                        'end_utc': item['end_utc'],
                        'type': 'softened_pressure_threshold',
                        'legacy_rule': item['type'],
                        'severity': 'advisory',
                        'sol_minutes': soft_row['sleep_latency_minutes'],
                        'spontaneous_duration_hours': soft_row['spontaneous_sleep_duration_hours'],
                        'truncation_deficit_hours': soft_row['truncation_deficit_hours'],
                        'cliff_margin_hours': soft_row['cliff_margin_hours'],
                        'soft_grade': soft_row['soft_grade'],
                        'message': 'legacy DBB84 pressure threshold exceeded, softened by '
                                   'acceptable UMP SOL and spontaneous sleep duration',
                    })
                elif pid not in ump_infeasible_ids:
                    reconciled.append(item)
            reconciled.extend(ump_infeasible_issues)
            issues[:] = reconciled
            has_hard_failure = any(i['type'] != 'sleep_deficit' for i in issues)
            if has_hard_failure:
                result['feasible'] = False
            elif 'model_unavailable' in result:
                result['feasible'] = None
            else:
                result['feasible'] = True
            result['soft_feasibility'] = soft
            result['soft_advisories'] = soft_advisories
        except ValueError as exc:
            result['soft_feasibility_unavailable'] = str(exc)
    return result


def matches(a, b):
    if a['type'] != b['type']:
        return False
    if a['type'] == 'sleep_deficit':
        return overlap(interval(a), interval(b))
    if a['type'] in PRESSURE_ISSUES or a['type'] in SOFT_INFEASIBLE_ISSUES:
        return a['evidence']['proposal_id'] == b['evidence']['proposal_id']
    return a['rule'] == b['rule'] and set(a['event_ids']) == set(b['event_ids'])


def compare(effective, candidate):
    before, after = effective['issues'], candidate['issues']
    previous, current = effective['physiological_loss'], candidate['physiological_loss']
    return {
        'effective': effective, 'candidate': candidate,
        'added': [b for b in after if not any(matches(a, b) for a in before)],
        'resolved_in_candidate': [a for a in before if not any(matches(a, b) for b in after)
                                  and (a['type'] not in PRESSURE_ISSUES or 'sleep_pressure' in candidate)
                                  and (a['type'] not in SOFT_INFEASIBLE_ISSUES or 'soft_feasibility' in candidate)
                                  and (a['type'] != 'sleep_deficit' or 'assumptions' in candidate)],
        'remaining': [b for b in after if any(matches(a, b) for a in before)],
        'physiological_improvement': previous - current if None not in (previous, current) else None,
    }
