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
from app.sleep_model.literature import circadian_phase_offset_hours, entrained_baseline

PRESSURE_ISSUES = {'sleep_onset_pressure_low', 'sleep_maintenance_pressure_low'}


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


def _row_phase_offset(sampled_rows, at, *, home_timezone, baseline):
    """delta_phi at the trajectory row closest to ``at``.

    ``(x, xc)`` and ``at_utc`` passed to ``circadian_phase_offset_hours`` are
    always the same row's state and its own ``time_utc``, so an oscillator
    state can never be interpreted against another instant's clock -- the
    R1 defect (a window-start row read against the anchor clock) is structurally
    impossible here. Rows are pre-sampled ``(instant, row)`` pairs from the
    unclipped trajectory, measured against the profile's entrained baseline
    orbit. Phase-unavailable rows report 0.0 (the nominal anchor), matching
    the soft layer's fallback.
    """
    if not sampled_rows:
        return 0.0
    instant, row = min(sampled_rows, key=lambda pair: abs((pair[0] - at).total_seconds()))
    if row.get('x') is None or row.get('xc') is None:
        return 0.0
    try:
        return circadian_phase_offset_hours(row['x'], row['xc'], instant,
                                            home_timezone=home_timezone,
                                            baseline=baseline)
    except ValueError:
        return 0.0


def _soft_feasibility(model, proposals, anchor):
    """Assess the UMP/Vital-Lopez soft layer with oscillator-matched deltas.

    Returns the ``assess_soft_feasibility`` report with per-proposal
    ``delta_phi`` matched to each proposal's own start instant (in the
    proposal's local frame) and an anchor-level delta_phi matched to the
    anchor instant (in the frame the person is in at the anchor).
    """
    snapshot = model['normalized']['snapshot']
    profile = snapshot['profile']
    home_timezone = profile.get('home_timezone', 'UTC')
    baseline = entrained_baseline(profile, model['provenance']['configuration'])
    rows = [(dt(row['time_utc']), row) for row in (model.get('full_trace') or model.get('trace') or [])
            if row.get('x') is not None and row.get('xc') is not None]
    anchor_frame = _local_frame_at(snapshot['events'], anchor, home_timezone)
    anchor_offset = _row_phase_offset(rows, anchor, home_timezone=anchor_frame, baseline=baseline)
    offsets = {}
    for proposal in proposals:
        frame = proposal.get('timezone') or _local_frame_at(
            snapshot['events'], dt(proposal['start_utc']), home_timezone)
        offsets[proposal['id']] = _row_phase_offset(
            rows, dt(proposal['start_utc']), home_timezone=frame, baseline=baseline)
    report = assess_soft_feasibility(
        proposals, anchor_utc=anchor, observed_sleep=model['actual_sleep'],
        phase_offset_hours=anchor_offset, proposal_phase_offsets=offsets,
        home_timezone=home_timezone)
    report['anchor_frame_timezone'] = anchor_frame
    return report


def _clamped_proposals(future, anchor):
    """Ordered future proposals with pre-anchor onsets clamped to the anchor."""
    return [dict(b, start_utc=stamp(max(anchor, dt(b['start_utc']))))
            for b in sorted(future, key=lambda b: dt(b['start_utc']))]


def review(snapshot, blocks, window):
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
    try:
        model = compute(snapshot, future, start_utc=stamp(start), end_utc=stamp(end))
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
            issues.append({
                'type': issue['type'], 'rule': issue['type'], 'event_ids': ids,
                'start_utc': block['start_utc'], 'end_utc': block['end_utc'], 'evidence': issue,
            })
        result.update(feasible=not issues, sleep_pressure={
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
        # Route 1 soft feasibility (UMP + Vital-Lopez 2021): continuous SOL /
        # duration / truncation / cliff metrics as NEW fields, with structured
        # advisories the review result really carries (top-level
        # ``soft_advisories``). The layer is guarded independently of the
        # legacy hard report above: a soft-layer ValueError must never
        # truncate the legacy issue list or flip ``feasible``.
        try:
            soft = _soft_feasibility(model, _clamped_proposals(future, anchor), anchor)
            result['soft_feasibility'] = soft
            result['soft_advisories'] = soft['soft_issues']
        except ValueError as exc:
            result['soft_feasibility_unavailable'] = str(exc)
    return result


def matches(a, b):
    if a['type'] != b['type']:
        return False
    if a['type'] == 'sleep_deficit':
        return overlap(interval(a), interval(b))
    if a['type'] in PRESSURE_ISSUES:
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
                                  and (a['type'] != 'sleep_deficit' or 'assumptions' in candidate)],
        'remaining': [b for b in after if any(matches(a, b) for a in before)],
        'physiological_improvement': previous - current if None not in (previous, current) else None,
    }
