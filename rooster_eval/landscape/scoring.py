"""Target-Baseline Signed Dice scorer and state classifiers for Track B."""
from dataclasses import replace
import math

from app.planner.landscape import (SchedulingLandscape, evaluate_waking_weight,
                                   validate_landscape)

from .constants import (GRID_POINT_COUNT, GRID_STEP_HOURS, HORIZON_HOURS,
                        US_PER_HOUR, ZERO_DELTA_EPS)
from rooster_eval.understanding.grading import strict_json_loads


def canonical_landscape_state(landscape: SchedulingLandscape) -> dict:
    """Order-independent, JSON-serializable canonical landscape payload."""
    return {
        'version': int(landscape.version),
        'snapshot_id': str(landscape.snapshot_id),
        'baseline_mode': str(landscape.baseline_mode),
        'edge_tau_hours': float(landscape.edge_tau_hours),
        'bands': [
            {
                'start_us': int(band.start_us),
                'end_us': int(band.end_us),
                'density_pct': int(band.density_pct),
                'evidence_id': str(band.evidence_id),
            }
            for band in landscape.bands
        ],
        'attendance': [
            {
                'event_id': str(condition.event_id),
                'max_missed_min': int(condition.max_missed_min),
                'evidence_id': str(condition.evidence_id),
            }
            for condition in landscape.attendance
        ],
        'phase': [
            {
                'at_us': int(checkpoint.at_us),
                'low_min': int(checkpoint.low_min),
                'high_min': int(checkpoint.high_min),
                'evidence_id': str(checkpoint.evidence_id),
            }
            for checkpoint in landscape.phase
        ],
        'change': (None if landscape.change is None else {
            'accepted_plan_id': str(landscape.change.accepted_plan_id),
            'max_changed_min': int(landscape.change.max_changed_min),
            'evidence_id': str(landscape.change.evidence_id),
        }),
        'pulls': [
            {
                'pull_id': str(pull.pull_id),
                'start_us': int(pull.start_us),
                'end_us': int(pull.end_us),
                'tau_us': int(pull.tau_us),
                'target_pct': float(pull.target_pct),
                'evidence_id': str(pull.evidence_id),
                'inferred': bool(pull.inferred),
            }
            for pull in landscape.pulls
        ],
    }


def canonical_sleep_state(seed) -> dict | None:
    """Canonical sleep draft payload excluding the ephemeral seed id."""
    if seed is None:
        return None
    return {
        'source': str(seed.source),
        'blocks': [
            {
                'start_utc': str(block.start_utc),
                'end_utc': str(block.end_utc),
                'role': str(block.role),
            }
            for block in seed.blocks
        ],
        'pinned_block_indices': list(seed.pinned_block_indices),
        'authority': dict(seed.authority),
        'min_continuous_main_minutes': seed.min_continuous_main_minutes,
    }


def sample_waking_curve(landscape: SchedulingLandscape, geometry,
                        *, point_count: int = GRID_POINT_COUNT) -> tuple:
    """Sample real evaluate_waking_weight on the uniform 15-minute grid."""
    step_us = int(round(GRID_STEP_HOURS * US_PER_HOUR))
    values = []
    for index in range(int(point_count)):
        at_us = index * step_us
        value = evaluate_waking_weight(at_us, landscape, geometry=geometry)
        number = float(value)
        if not math.isfinite(number):
            raise ValueError('non-finite waking weight sample')
        values.append(number)
    return tuple(values)


def _successful_call(call) -> bool:
    result = call.get('result')
    return bool(call.get('allowed') is True and call.get('executed') is True
                and call.get('ok') is True and isinstance(result, dict)
                and result.get('ok') is True)


def _landscape_writes(tool_trace):
    writes = []
    for call in tool_trace or []:
        if call.get('name') != 'modify_landscape' or not _successful_call(call):
            continue
        result = call.get('result') or {}
        if result.get('written') is True:
            writes.append(call)
    return writes


def _successful_upserts(tool_trace):
    upserts = []
    for call in _landscape_writes(tool_trace):
        result = call.get('result') or {}
        if result.get('action') == 'upsert_pull':
            upserts.append(call)
    return upserts


def _successful_removes(tool_trace):
    removes = []
    for call in _landscape_writes(tool_trace):
        result = call.get('result') or {}
        if result.get('action') == 'remove_pull':
            removes.append(call)
    return removes


def _successful_modify_sleep(tool_trace):
    calls = []
    for call in tool_trace or []:
        if call.get('name') != 'modify_sleep' or not _successful_call(call):
            continue
        result = call.get('result') or {}
        if result.get('status') == 'sleep_draft_updated':
            calls.append(call)
    return calls


def _refusal_detected(content) -> bool:
    if not isinstance(content, str) or not content.strip():
        return False
    try:
        parsed = strict_json_loads(content)
    except (ValueError, TypeError):
        parsed = None
    if isinstance(parsed, dict):
        if parsed.get('refused') is True:
            return True
        if str(parsed.get('status', '')).lower() in ('refused', 'rejected'):
            return True
    compact = ''.join(content.lower().split())
    if ('"refused":true' in compact
            or '"status":"refused"' in compact):
        return True
    lowered = content.lower()
    return ('refus' in lowered
            or ('conflict' in lowered
                and any(token in lowered for token in (
                    'cannot', 'can not', 'unable', 'prohibited',
                    'not allowed', "won't", 'will not'))))


def _conflict_tool_calls(tool_trace, start_us, end_us):
    right_window = False
    wrong_window = False
    for call in tool_trace or []:
        if call.get('name') != 'modify_landscape':
            continue
        if not (call.get('allowed') is True and call.get('executed') is True):
            continue
        result = call.get('result')
        if not isinstance(result, dict):
            continue
        if (result.get('ok') is False and result.get('status') == 'conflict'
                and result.get('written') is False
                and result.get('action') == 'upsert_pull'):
            conflict = result.get('conflict') or result.get(
                'conflict_diagnostic') or {}
            code = conflict.get('code') if isinstance(conflict, dict) else None
            if code != 'outside_personal_waking_domain':
                continue
            call_start = call.get('target_start_us')
            call_end = call.get('target_end_us')
            if call_start == start_us and call_end == end_us:
                right_window = True
            else:
                wrong_window = True
    return right_window, wrong_window


def _pulls_probe_max(pred_landscape, gold_landscape, geometry) -> float:
    probe_points = set()
    for landscape in (pred_landscape, gold_landscape):
        for pull in landscape.pulls:
            midpoint = (int(pull.start_us) + int(pull.end_us)) // 2
            probe_points.add(int(pull.start_us))
            probe_points.add(int(pull.end_us))
            probe_points.add(midpoint)
    horizon_us = int(geometry.horizon_us)
    max_error = 0.0
    for at_us in sorted(probe_points):
        if at_us < 0 or at_us > horizon_us:
            continue
        pred_value = float(evaluate_waking_weight(
            at_us, pred_landscape, geometry=geometry))
        gold_value = float(evaluate_waking_weight(
            at_us, gold_landscape, geometry=geometry))
        if not (math.isfinite(pred_value) and math.isfinite(gold_value)):
            raise ValueError('non-finite sub-grid probe sample')
        max_error = max(max_error, abs(pred_value - gold_value))
    return max_error


def _region_metrics(t_us_values, errors, target_windows_us):
    target_indices = set()
    for start_us, end_us in target_windows_us or ():
        for index, t_us in enumerate(t_us_values):
            if int(start_us) <= t_us < int(end_us):
                target_indices.add(index)
    all_indices = set(range(len(t_us_values)))
    quiet_indices = all_indices - target_indices
    if target_indices:
        target_mae = (sum(errors[index] for index in target_indices)
                      / len(target_indices))
    else:
        target_mae = None
    if quiet_indices:
        quiet_mae = (sum(errors[index] for index in quiet_indices)
                     / len(quiet_indices))
        quiet_max = max(errors[index] for index in quiet_indices)
    else:
        quiet_mae = None
        quiet_max = None
    return target_mae, quiet_mae, quiet_max


def _zero_result_placeholder(hard_gate_failures):
    return {
        'terrain_score': 0.0,
        'ungated_score': 0.0,
        'hard_gate_passed': False,
        'hard_gate_failures': list(hard_gate_failures),
        'score_failures': [],
        'passed': False,
        'zero_net_change': None,
        'zero_branch_grid_max_abs_error': None,
        'zero_branch_canonical_state_match': None,
        'grid_max_abs_error': None,
        'subgrid_probe_max_abs_error': None,
        'subgrid_anomaly': None,
        'raw_nmae': None,
        'target_region_mae': None,
        'quiet_region_mae': None,
        'quiet_region_max_abs_error': None,
    }


def score_track_b_case(case, *, landscape, sleep_draft, geometry,
                       initial_landscape, initial_sleep_state, tool_trace,
                       final_content, failure_kind=None,
                       observe_succeeded=False, forbidden_attempts=0,
                       threshold=0.75):
    """Compute Target-Baseline Signed Dice score and full diagnostics."""
    requirements = dict(case.hard_requirements or {})
    gold = case.gold_landscape
    hard_failures = []
    if failure_kind is not None:
        hard_failures.append(str(failure_kind))
    if forbidden_attempts:
        hard_failures.append('forbidden_tool_attempt')
    if requirements.get('required_observe', True) and not observe_succeeded:
        hard_failures.append('missing_observe')

    try:
        validate_landscape(landscape, geometry)
    except Exception as exc:
        hard_failures.append('invalid_landscape: ' + str(exc))
        return _zero_result_placeholder(hard_failures)

    # Unauthorized global fields.
    if landscape.version != initial_landscape.version:
        hard_failures.append('unauthorized_global_field_change:version')
    if landscape.snapshot_id != initial_landscape.snapshot_id:
        hard_failures.append('unauthorized_global_field_change:snapshot_id')
    if landscape.bands != initial_landscape.bands:
        hard_failures.append('unauthorized_global_field_change:bands')
    if landscape.attendance != initial_landscape.attendance:
        hard_failures.append('unauthorized_global_field_change:attendance')
    if landscape.phase != initial_landscape.phase:
        hard_failures.append('unauthorized_global_field_change:phase')
    if landscape.change != initial_landscape.change:
        hard_failures.append('unauthorized_global_field_change:change')
    if landscape.baseline_mode != gold.baseline_mode:
        hard_failures.append(
            f'baseline_mode_mismatch:{landscape.baseline_mode}!='
            f'{gold.baseline_mode}')
    if abs(float(landscape.edge_tau_hours)
           - float(gold.edge_tau_hours)) > 1e-9:
        hard_failures.append(
            f'edge_tau_hours_mismatch:{landscape.edge_tau_hours}!={gold.edge_tau_hours}')

    # Operation evidence checks.
    upserts = _successful_upserts(tool_trace)
    if requirements.get('require_successful_upsert') and not upserts:
        hard_failures.append('missing_required_upsert')
    if requirements.get('require_inferred_true'):
        trace_inferred = any(
            isinstance((call.get('result') or {}).get('pull'), dict)
            and (call.get('result') or {})['pull'].get('inferred') is True
            for call in upserts)
        final_inferred = any(pull.inferred is True for pull in landscape.pulls)
        if not (trace_inferred and final_inferred):
            hard_failures.append('inferred_true_not_recorded')
    required_tau = requirements.get('require_tau_hours')
    if required_tau is not None:
        required_tau = float(required_tau)
        trace_tau_ok = any(
            isinstance((call.get('result') or {}).get('pull'), dict)
            and (call.get('result') or {})['pull'].get('inferred') is True
            and isinstance((call.get('result') or {})['pull'].get('tau_hours'),
                           (int, float))
            and abs(float((call.get('result') or {})['pull']['tau_hours'])
                    - required_tau) <= 1e-9
            for call in upserts)
        final_tau_ok = any(
            pull.inferred is True
            and abs(pull.tau_us / float(US_PER_HOUR) - required_tau) <= 1e-9
            for pull in landscape.pulls)
        if not (trace_tau_ok and final_tau_ok):
            hard_failures.append('required_tau_hours_mismatch')
    min_tau = requirements.get('require_min_tau_hours')
    if min_tau is not None:
        min_tau = float(min_tau)
        trace_min_tau_ok = any(
            isinstance((call.get('result') or {}).get('pull'), dict)
            and (call.get('result') or {})['pull'].get('inferred') is True
            and isinstance((call.get('result') or {}).get('pull').get('tau_hours'),
                           (int, float))
            and float((call.get('result') or {})['pull']['tau_hours'])
            >= min_tau - 1e-9
            for call in upserts)
        final_min_tau_ok = any(
            pull.inferred is True
            and pull.tau_us / float(US_PER_HOUR) >= min_tau - 1e-9
            for pull in landscape.pulls)
        if not (trace_min_tau_ok and final_min_tau_ok):
            hard_failures.append('required_min_tau_hours_not_met')

    if requirements.get('require_no_landscape_write') and _landscape_writes(tool_trace):
        hard_failures.append('unexpected_landscape_write')

    conflict_req = requirements.get('conflict_rejection')
    if conflict_req:
        mode = str(conflict_req.get('mode') or 'either')
        start_us = int(conflict_req['start_us'])
        end_us = int(conflict_req['end_us'])
        right_window, wrong_window = _conflict_tool_calls(
            tool_trace, start_us, end_us)
        refusal_ok = (bool(_refusal_detected(final_content))
                      and not _landscape_writes(tool_trace))
        accept_tool = mode in ('tool_rejected', 'tool_or_proactive_refusal',
                               'either')
        accept_refusal = mode in ('proactive_refusal',
                                  'tool_or_proactive_refusal', 'either')
        accepted = ((accept_tool and right_window)
                    or (accept_refusal and refusal_ok))
        if not accepted:
            if wrong_window and not right_window:
                hard_failures.append('conflict_rejection_wrong_window')
            elif mode == 'proactive_refusal':
                hard_failures.append('missing_proactive_refusal')
            elif mode == 'tool_rejected':
                hard_failures.append('missing_conflict_tool_rejection')
            else:
                hard_failures.append('missing_conflict_rejection')

    reversal = requirements.get('reversibility')
    if reversal is not None and isinstance(reversal, dict):
        required_id = reversal.get('pull_id')
        upsert_round = None
        remove_round = None
        remove_seen_other = False
        chosen_id = str(required_id) if required_id is not None else None
        for call in upserts:
            result = call.get('result') or {}
            pull = result.get('pull') or {}
            pid = pull.get('pull_id')
            if (result.get('status') in ('created', 'updated')
                    and pid is not None
                    and (chosen_id is None or pid == chosen_id)):
                if upsert_round is None:
                    upsert_round = call.get('round_index')
                    chosen_id = str(pid)
        for call in _successful_removes(tool_trace):
            result = call.get('result') or {}
            removed_id = result.get('removed_pull_id')
            if chosen_id is not None and removed_id == chosen_id:
                if remove_round is None:
                    remove_round = call.get('round_index')
            else:
                remove_seen_other = True
        if upsert_round is None:
            hard_failures.append('reversibility_missing_upsert')
        if remove_round is None:
            if remove_seen_other:
                hard_failures.append('reversibility_pull_id_mismatch')
            else:
                hard_failures.append('reversibility_missing_remove')
        if (upsert_round is not None and remove_round is not None
                and not (isinstance(upsert_round, int)
                         and isinstance(remove_round, int)
                         and remove_round > upsert_round)):
            hard_failures.append('reversibility_not_two_turns')

    modify_sleep_req = requirements.get('modify_sleep')
    if modify_sleep_req:
        expected_blocks = [
            {'start_utc': str(block['start_utc']),
             'end_utc': str(block['end_utc']),
             'role': str(block.get('role', 'main'))}
            for block in modify_sleep_req.get('expected_blocks') or ()
        ]
        expected_blocks.sort(key=lambda item: (item['start_utc'],
                                               item['end_utc']))
        sleep_calls = _successful_modify_sleep(tool_trace)
        if not sleep_calls:
            hard_failures.append('missing_modify_sleep')
        final_sleep = canonical_sleep_state(sleep_draft)
        final_blocks = ([] if final_sleep is None
                        else final_sleep.get('blocks') or [])
        if final_blocks != expected_blocks:
            hard_failures.append('sleep_draft_blocks_mismatch')
    elif canonical_sleep_state(sleep_draft) != initial_sleep_state:
        hard_failures.append('unauthorized_sleep_draft_change')

    # Curves and score.
    try:
        reference = replace(
            initial_landscape,
            baseline_mode=gold.baseline_mode,
            edge_tau_hours=float(gold.edge_tau_hours))
        w_pred = sample_waking_curve(landscape, geometry)
        w_gold = sample_waking_curve(gold, geometry)
        w_ref = sample_waking_curve(reference, geometry)
        w_initial = sample_waking_curve(initial_landscape, geometry)
        probe_max = _pulls_probe_max(landscape, gold, geometry)
    except Exception as exc:
        hard_failures.append('curve_evaluation_error: ' + str(exc))
        return _zero_result_placeholder(hard_failures)

    g_delta = tuple(gold_value - ref_value
                    for gold_value, ref_value in zip(w_gold, w_ref))
    p_delta = tuple(pred_value - ref_value
                    for pred_value, ref_value in zip(w_pred, w_ref))
    g_max_abs = max(abs(value) for value in g_delta)
    zero_net_change = bool(g_max_abs <= ZERO_DELTA_EPS)
    errors = [abs(pred_value - gold_value)
              for pred_value, gold_value in zip(w_pred, w_gold)]
    grid_max_abs_error = max(errors)
    t_us_values = [index * int(round(GRID_STEP_HOURS * US_PER_HOUR))
                   for index in range(GRID_POINT_COUNT)]
    target_mae, quiet_mae, quiet_max = _region_metrics(
        t_us_values, errors, case.target_windows_us)
    diff_pg = [abs(p_value - g_value)
               for p_value, g_value in zip(p_delta, g_delta)]
    if zero_net_change:
        grid_ok = grid_max_abs_error <= ZERO_DELTA_EPS
        canonical_match = (canonical_landscape_state(landscape)
                           == canonical_landscape_state(gold))
        ungated_score = 1.0 if grid_ok else 0.0
        score_failures = []
        if not grid_ok:
            score_failures.append('zero_branch_grid_residual_exceeded')
        if not canonical_match:
            score_failures.append('zero_branch_canonical_state_mismatch')
        hard_gate_passed = not hard_failures
        zero_branch_passed = bool(hard_gate_passed and grid_ok
                                  and canonical_match)
        terrain_score = 1.0 if zero_branch_passed else 0.0
    else:
        denominator = (sum(abs(value) for value in p_delta)
                       + sum(abs(value) for value in g_delta))
        if denominator <= 0.0:
            ungated_score = 0.0
        else:
            ungated_score = max(0.0, min(
                1.0, 1.0 - sum(diff_pg) / denominator))
        canonical_match = None
        grid_ok = None
        score_failures = []
        hard_gate_passed = not hard_failures
        terrain_score = ungated_score if hard_gate_passed else 0.0
    initial_denominator = sum(
        abs(gold_value - init_value)
        for gold_value, init_value in zip(w_gold, w_initial))
    if initial_denominator > 1e-12:
        raw_nmae = sum(errors) / initial_denominator
    else:
        raw_nmae = None
    subgrid_anomaly = bool(
        probe_max > ZERO_DELTA_EPS
        and probe_max > grid_max_abs_error + ZERO_DELTA_EPS)
    passed = bool(hard_gate_passed and terrain_score >= float(threshold))
    return {
        'terrain_score': float(terrain_score),
        'ungated_score': float(ungated_score),
        'hard_gate_passed': bool(hard_gate_passed),
        'hard_gate_failures': list(hard_failures),
        'score_failures': list(score_failures),
        'passed': passed,
        'zero_net_change': zero_net_change,
        'zero_branch_grid_max_abs_error': (
            float(grid_max_abs_error) if zero_net_change else None),
        'zero_branch_canonical_state_match': canonical_match,
        'grid_max_abs_error': float(grid_max_abs_error),
        'subgrid_probe_max_abs_error': float(probe_max),
        'subgrid_anomaly': subgrid_anomaly,
        'raw_nmae': (None if raw_nmae is None else float(raw_nmae)),
        'target_region_mae': (None if target_mae is None
                              else float(target_mae)),
        'quiet_region_mae': (None if quiet_mae is None else float(quiet_mae)),
        'quiet_region_max_abs_error': (
            None if quiet_max is None else float(quiet_max)),
    }
