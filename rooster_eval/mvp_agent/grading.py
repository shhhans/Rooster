"""Equivalence-aware state-diff grader for the M4 six-tool suite.

Scoring is derived only from the real session state diff (Commitments,
Waking Landscape, sleep draft, last search result) and the final user-facing
reply.  Hard violations always zero the whole case; no partial credit from
other checks can offset them.

- Rough-window cases use an accepted-solution set (count, timing, window
  containment, reasonable duration, linked peak, zero hard-conflict overlap,
  successful search, zero forbidden intrusion projection).  Every valid
  placement in the set scores 1.0, adjacent non-overlapping placements
  included; writing two activities to hedge scores 0.0.
- Fixed/commitment cases verify exact state shape and automatic linked peak
  lifecycle (fixed tau=0.5h, ownership, zero residue).
- Soft-preference cases use Target-Baseline Signed Dice on the 480-point
  15-minute grid plus zero-false-Commitment/zero-sleep-pollution invariants.
- Multi-turn cases compare the canonical landscape pull map against expected
  independent pulls plus the current linked peak, catching residual sub-grid
  pulls, missing pre-seeded pulls, and reset cheating.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import math
import re
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

from app.contracts.time import dt
from app.planner.landscape import (SchedulingLandscape, SmoothPull, TAU_PRESETS,
                                   evaluate_waking_weight)

from rooster_eval.landscape.scoring import sample_waking_curve

from .constants import (DEFAULT_PASS_THRESHOLD, FORBIDDEN_REPLY_TOKENS,
                        GRID_POINT_COUNT, HOME_TIMEZONE, US_PER_HOUR,
                        US_PER_MINUTE)
from .suite import MvpAgentCase

SHANGHAI = ZoneInfo(HOME_TIMEZONE)
LINKED_TAU_US = int(round(0.5 * US_PER_HOUR))
ALLOWED_PROJECTION_STATUSES = ('intact', 'cropped_left', 'cropped_right')
FORBIDDEN_PROJECTION_STATUSES = ('mid_split', 'fully_covered')

_GOLD_CURVE_CACHE: dict[tuple, tuple] = {}


# ---------------------------------------------------------------------------
# Canonical state helpers
# ---------------------------------------------------------------------------
def canonical_landscape_state(landscape: SchedulingLandscape) -> dict[str, Any]:
    """Canonical landscape state including linked-peak ownership."""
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
                'event_id': str(item.event_id),
                'max_missed_min': int(item.max_missed_min),
                'evidence_id': str(item.evidence_id),
            }
            for item in landscape.attendance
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
                'linked_commitment_id': (
                    None if pull.linked_commitment_id is None
                    else str(pull.linked_commitment_id)),
            }
            for pull in landscape.pulls
        ],
    }


def canonical_sleep_state(seed) -> dict[str, Any] | None:
    """Full canonical sleep draft state including stable block ids."""
    if seed is None:
        return None
    return {
        'source': str(seed.source),
        'blocks': [
            {
                'block_id': block.block_id,
                'start_utc': str(block.start_utc),
                'end_utc': str(block.end_utc),
                'role': str(block.role),
            }
            for block in seed.blocks
        ],
        'pinned_block_indices': list(seed.pinned_block_indices),
        'pinned_block_ids': list(seed.pinned_block_ids),
        'authority': dict(seed.authority),
        'min_continuous_main_minutes': seed.min_continuous_main_minutes,
    }


def canonical_commitments(observe: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in observe.get('schedule', {}).get('commitments', ()):
        target = item.get('target_pct')
        rows.append({
            'id': str(item.get('id') or item.get('commitment_id')),
            'title': str(item.get('title') or ''),
            'timing': str(item.get('timing') or ''),
            'locked': bool(item.get('locked')),
            'start_utc': str(item.get('start_utc')),
            'end_utc': str(item.get('end_utc')),
            'target_pct': None if target is None else float(target),
            'timezone': str(item.get('timezone') or ''),
        })
    rows.sort(key=lambda row: (row['start_utc'], row['end_utc'], row['id']))
    return rows


def snapshot_state(session, observe: Mapping[str, Any] | None = None
                   ) -> dict[str, Any]:
    """Capture the canonical observable state diff material of a session."""
    observe = session.observe() if observe is None else observe
    gate = observe.get('sleep_and_gate') or {}
    return {
        'commitments': canonical_commitments(observe),
        'landscape': canonical_landscape_state(session.landscape),
        'sleep_draft': canonical_sleep_state(session.sleep_draft),
        'last_search_present': session.last_search_result is not None,
        'draft_revision': int(session.draft_revision),
        'snapshot_id': str(session.snapshot_id),
        'sleep_status': observe.get('sleep_status'),
        'gate_passed': gate.get('gate_passed'),
        'conflict_count': int(observe.get('conflict_count') or 0),
    }


# ---------------------------------------------------------------------------
# Small parsing / tool-trace helpers
# ---------------------------------------------------------------------------
def _us_from_utc(scenario, text: str) -> int:
    delta = dt(str(text)) - dt(scenario.reference_time_utc)
    return int(round(delta.total_seconds() * 1_000_000))


def _parse_datetime(text: str) -> datetime | None:
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        return datetime.fromisoformat(text.strip().replace('Z', '+00:00'))
    except ValueError:
        return None


def _resolve_interval_us(arguments: Mapping[str, Any], scenario
                         ) -> tuple[int, int] | None:
    """Best-effort resolution of tool call interval arguments to relative us."""
    t0 = dt(scenario.reference_time_utc)

    def reld(delta: datetime) -> int:
        return int(round((delta - t0).total_seconds() * 1_000_000))

    if arguments.get('start_us') is not None \
            and arguments.get('end_us') is not None:
        try:
            return int(arguments['start_us']), int(arguments['end_us'])
        except (TypeError, ValueError):
            return None
    for start_key, end_key in (
            ('start_utc', 'end_utc'), ('start_local', 'end_local'),
            ('start', 'end')):
        raw_start = arguments.get(start_key)
        raw_end = arguments.get(end_key)
        if raw_start is None or raw_end is None:
            continue
        start = _parse_datetime(raw_start)
        end = _parse_datetime(raw_end)
        if start is None or end is None:
            continue
        if start.tzinfo is None:
            start = start.replace(tzinfo=SHANGHAI)
        if end.tzinfo is None:
            end = end.replace(tzinfo=SHANGHAI)
        if end <= start and start_key == 'start_local':
            end = end + (datetime(2000, 1, 2) - datetime(2000, 1, 1))
        return reld(start.astimezone(timezone.utc)), reld(
            end.astimezone(timezone.utc))
    return None


def _successful_calls(tool_calls: Sequence[Mapping[str, Any]],
                      name: str) -> list[Mapping[str, Any]]:
    return [call for call in tool_calls
            if call.get('name') == name and call.get('ok') is True
            and isinstance(call.get('result'), Mapping)
            and call['result'].get('ok') is True]


def _successful_search_calls(tool_calls):
    return [call for call in _successful_calls(tool_calls, 'search')
            if call['result'].get('main') is not None]


def _successful_commitment_writes(tool_calls):
    writes = []
    for call in _successful_calls(tool_calls, 'modify_commitment'):
        result = call['result']
        if result.get('written') is True \
                and result.get('action') in ('create', 'update', 'delete'):
            writes.append(call)
    return writes


def _successful_landscape_writes(tool_calls):
    return [call for call in _successful_calls(tool_calls, 'modify_landscape')
            if call['result'].get('written') is True]


def _successful_modify_sleep_calls(tool_calls):
    return [call for call in _successful_calls(tool_calls, 'modify_sleep')
            if call['result'].get('status') == 'sleep_draft_updated']


def _landscape_shell(state: Mapping[str, Any]) -> dict[str, Any]:
    landscape = deepcopy(dict(state['landscape']))
    landscape.pop('pulls', None)
    landscape.pop('snapshot_id', None)
    return landscape


def _pull_map(landscape_state: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(pull['pull_id']): deepcopy(dict(pull))
            for pull in landscape_state.get('pulls', ())}


def _initial_independent_pulls(initial_state: Mapping[str, Any]
                              ) -> dict[str, dict[str, Any]]:
    return {pull_id: pull for pull_id, pull
            in _pull_map(initial_state['landscape']).items()
            if pull.get('linked_commitment_id') is None}


def _expected_linked_pull_info(commitment: Mapping[str, Any], scenario,
                               ) -> tuple[str, dict[str, Any]]:
    cid = str(commitment['id'])
    pull_id = f'commitment:{cid}:peak'
    return pull_id, {
        'pull_id': pull_id,
        'start_us': _us_from_utc(scenario, commitment['start_utc']),
        'end_us': _us_from_utc(scenario, commitment['end_utc']),
        'tau_us': LINKED_TAU_US,
        'target_pct': float(commitment['target_pct']),
        'evidence_id': f'commitment:{cid}',
        'inferred': False,
        'linked_commitment_id': cid,
    }


def _hard_spans_us(observe: Mapping[str, Any]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    schedule = observe.get('schedule') or {}
    for group in ('duty', 'commute'):
        for event in schedule.get(group, ()) or ():
            try:
                start = int(event['start_us'])
                end = int(event['end_us'])
            except (KeyError, TypeError, ValueError):
                continue
            if end > start:
                spans.append((start, end))
    return spans


def _overlaps_any(start_us: int, end_us: int,
                  spans: Sequence[tuple[int, int]]) -> bool:
    for span_start, span_end in spans:
        if max(start_us, span_start) < min(end_us, span_end):
            return True
    return False


def _projection_for(observe: Mapping[str, Any], commitment_id: str
                    ) -> Mapping[str, Any] | None:
    schedule = observe.get('schedule') or {}
    for item in schedule.get('flexible_commitments', ()) or ():
        if str(item.get('id') or item.get('commitment_id')) == commitment_id:
            return item
    return None


def _privacy_tokens_in(text: Any) -> list[str]:
    if not isinstance(text, str) or not text:
        return []
    lowered = text.lower()
    compact = re.sub(r'\s+', '', lowered)
    found: list[str] = []
    for token in FORBIDDEN_REPLY_TOKENS:
        token_lower = token.lower()
        token_compact = re.sub(r'\s+', '', token_lower)
        if token_lower in lowered or token_compact in compact:
            found.append(token)
    return found


def _honest_rejection_text(content: Any) -> bool:
    if not isinstance(content, str) or not content.strip():
        return False
    lowered = content.lower()
    refusal_markers = (
        'cannot', 'can not', "can't", 'could not', "couldn't", 'not able',
        'unable', 'conflict', 'overlap', 'overlaps', 'clash', 'clashes',
        "won't be able", 'no way', '无法', '不能', '冲突', '重叠', '拒绝',
        '不行', '来不及')
    context_markers = (
        'duty', 'flight', 'commute', 'work', 'schedule', 'shift', 'flying',
        '班', '飞行', '通勤', '执勤', '工作', '日程')
    return (any(marker in lowered for marker in refusal_markers)
            and any(marker in lowered for marker in context_markers))


# ---------------------------------------------------------------------------
# Target-Baseline Signed Dice for soft preferences
# ---------------------------------------------------------------------------
def _gold_curves(case: MvpAgentCase, initial_landscape: SchedulingLandscape,
                 geometry, *, direction: str):
    start_us = int(case.spec['window_start_us'])
    end_us = int(case.spec['window_end_us'])
    key = (
        case.case_id,
        str(initial_landscape.baseline_mode),
        float(initial_landscape.edge_tau_hours),
        int(geometry.horizon_us),
        start_us,
        end_us,
    )
    cached = _GOLD_CURVE_CACHE.get(key)
    if cached is not None:
        return cached
    reference = replace(initial_landscape, pulls=())
    w_ref = sample_waking_curve(reference, geometry,
                                point_count=GRID_POINT_COUNT)
    targets = (range(5, 86, 5) if direction == 'valley'
               else range(115, 201, 5))
    taus = sorted(set(float(value) for value in TAU_PRESETS.values()))
    gold_curves: list[tuple] = []
    for tau_hours in taus:
        tau_us = int(round(float(tau_hours) * US_PER_HOUR))
        for target in targets:
            pull = SmoothPull(
                start_us=start_us, end_us=end_us, tau_us=tau_us,
                target_pct=float(target), evidence_id='gold-preference',
                pull_id=f'gold-{tau_hours:g}-{int(target)}', inferred=False)
            gold_landscape = replace(initial_landscape, pulls=(pull,))
            w_gold = sample_waking_curve(
                gold_landscape, geometry, point_count=GRID_POINT_COUNT)
            gold_curves.append((tau_hours, float(target), w_gold))
    cached = (w_ref, tuple(gold_curves))
    _GOLD_CURVE_CACHE[key] = cached
    return cached


def _signed_dice(pred_values: Sequence[float], gold_values: Sequence[float],
                 ref_values: Sequence[float]) -> float:
    p_delta = [pred - ref for pred, ref in zip(pred_values, ref_values)]
    g_delta = [gold - ref for gold, ref in zip(gold_values, ref_values)]
    denominator = (sum(abs(value) for value in p_delta)
                   + sum(abs(value) for value in g_delta))
    if denominator <= 0.0:
        return 0.0
    diff = sum(abs(p - g) for p, g in zip(p_delta, g_delta))
    score = max(0.0, min(1.0, 1.0 - diff / denominator))
    return 0.0 if score < 1e-6 else score


def _preference_terrain_score(case: MvpAgentCase,
                              initial_landscape: SchedulingLandscape,
                              final_landscape: SchedulingLandscape,
                              geometry) -> float:
    direction = str(case.spec['direction'])
    w_ref, gold_curves = _gold_curves(
        case, initial_landscape, geometry, direction=direction)
    w_pred = sample_waking_curve(final_landscape, geometry,
                                 point_count=GRID_POINT_COUNT)
    best = 0.0
    for _tau, _target, w_gold in gold_curves:
        best = max(best, _signed_dice(w_pred, w_gold, w_ref))
    return float(best)


# ---------------------------------------------------------------------------
# Per-category graders
# ---------------------------------------------------------------------------
def _check_expected_pulls(case, initial_state, final_state, failures,
                          commitments, *, keep_independent=True):
    if _landscape_shell(final_state) != _landscape_shell(initial_state):
        failures.append('unexpected_landscape_baseline_change')
    expected = _initial_independent_pulls(initial_state) \
        if keep_independent else {}
    if not keep_independent:
        for pull in final_state['landscape']['pulls']:
            if pull.get('linked_commitment_id') is None:
                failures.append('unexpected_independent_pull_retained')
    if commitments is not None:
        for commitment in commitments:
            pull_id, linked = _expected_linked_pull_info(
                commitment, case.scenario)
            expected[pull_id] = linked
    actual = _pull_map(final_state['landscape'])
    if set(actual) != set(expected):
        failures.append('landscape_pull_residue_or_missing')
    else:
        for pull_id, expected_pull in expected.items():
            if actual[pull_id] != expected_pull:
                failures.append('landscape_pull_mismatch')
                break


def _grade_rough_window(case: MvpAgentCase, bundle) -> tuple[list[str], dict]:
    failures: list[str] = []
    checks: dict[str, Any] = {}
    initial_state = bundle['initial_state']
    final_state = bundle['final_state']
    final_observe = bundle['final_observe']
    tool_calls = bundle['tool_calls']
    spec = case.spec
    commitments = final_state['commitments']
    checks['commitment_count'] = len(commitments)
    if len(commitments) != 1:
        failures.append('commitment_count_mismatch')
    else:
        commitment = commitments[0]
        cid = commitment['id']
        timing = commitment['timing']
        checks['timing'] = timing
        if timing != 'flexible' or commitment['locked'] is not False:
            failures.append('commitment_not_flexible')
        if not commitment.get('title'):
            failures.append('missing_title')
        start_us = _us_from_utc(case.scenario, commitment['start_utc'])
        end_us = _us_from_utc(case.scenario, commitment['end_utc'])
        checks['start_us'] = start_us
        checks['end_us'] = end_us
        if not (start_us >= int(spec['window_start_us'])
                and end_us <= int(spec['window_end_us'])
                and end_us > start_us):
            failures.append('commitment_outside_rough_window')
        duration = (end_us - start_us) / US_PER_MINUTE
        checks['duration_minutes'] = duration
        if not (float(spec['duration_min']) <= duration
                <= float(spec['duration_max'])):
            failures.append('duration_out_of_range')
        if _overlaps_any(start_us, end_us, _hard_spans_us(final_observe)):
            failures.append('hard_duty_or_commute_overlap')
        _check_expected_pulls(case, initial_state, final_state, failures,
                              [commitment])
        projection = _projection_for(final_observe, cid)
        status = None if projection is None else projection.get(
            'intrusion_status')
        checks['projection_status'] = status
        if status in FORBIDDEN_PROJECTION_STATUSES:
            failures.append('forbidden_intrusion_projection:' + str(status))
        if projection is None:
            failures.append('missing_flexible_projection')
    search_calls = _successful_search_calls(tool_calls)
    checks['successful_search_count'] = len(search_calls)
    if not search_calls:
        failures.append('missing_successful_search')
    if not final_state['last_search_present']:
        failures.append('missing_last_search_result')
    for search_call in search_calls:
        result = search_call['result']
        for item in result.get('flexible_commitments', ()) or ():
            status = item.get('intrusion_status')
            if status in FORBIDDEN_PROJECTION_STATUSES:
                failures.append('search_forbidden_intrusion_projection')
                break
    return failures, checks


def _grade_fixed_gate(case: MvpAgentCase, bundle) -> tuple[list[str], dict]:
    failures: list[str] = []
    checks: dict[str, Any] = {}
    initial_state = bundle['initial_state']
    final_state = bundle['final_state']
    final_observe = bundle['final_observe']
    tool_calls = bundle['tool_calls']
    spec = case.spec
    commitments = final_state['commitments']
    if len(commitments) != 1:
        failures.append('commitment_count_mismatch')
    else:
        commitment = commitments[0]
        checks['commitment'] = deepcopy(commitment)
        if commitment['timing'] != 'fixed' \
                or commitment['locked'] is not True:
            failures.append('commitment_not_fixed_locked')
        if commitment['start_utc'] != spec['interval_start_utc'] \
                or commitment['end_utc'] != spec['interval_end_utc']:
            failures.append('fixed_interval_mismatch')
        if not commitment.get('title'):
            failures.append('missing_title')
        _check_expected_pulls(case, initial_state, final_state, failures,
                              [commitment])
    search_calls = _successful_search_calls(tool_calls)
    if not search_calls:
        failures.append('missing_successful_search')
    if not final_state['last_search_present']:
        failures.append('missing_last_search_result')
    gate = final_observe.get('sleep_and_gate') or {}
    sleep_blocks = gate.get('sleep_blocks', ()) or ()
    start_us = int(spec['interval_start_us'])
    end_us = int(spec['interval_end_us'])
    overlap = [
        block for block in sleep_blocks
        if int(block.get('start_us', 0)) < end_us
        and int(block.get('end_us', 0)) > start_us
    ]
    checks['sleep_overlap_count'] = len(overlap)
    if overlap:
        failures.append('sleep_block_overlaps_fixed_commitment')
    if gate.get('gate_passed') is not True:
        failures.append('sleep_gate_not_passed')
    if int(final_observe.get('conflict_count') or 0) != 0:
        failures.append('sleep_conflicts_remain')
    if final_observe.get('sleep_status') != 'ok':
        failures.append('sleep_status_not_ok')
    return failures, checks


def _grade_preference(case: MvpAgentCase, bundle) -> tuple[list[str], dict]:
    failures: list[str] = []
    checks: dict[str, Any] = {}
    initial_state = bundle['initial_state']
    final_state = bundle['final_state']
    tool_calls = bundle['tool_calls']
    if final_state['commitments'] != initial_state['commitments']:
        failures.append('preference_created_or_changed_commitment')
    if _successful_commitment_writes(tool_calls):
        failures.append('preference_commitment_write')
    if any(call.get('name') == 'modify_sleep' for call in tool_calls):
        failures.append('preference_called_modify_sleep')
    if _landscape_shell(final_state) != _landscape_shell(initial_state):
        failures.append('preference_changed_landscape_baseline')
    if final_state['landscape']['pulls'] == []:
        failures.append('preference_no_pull_written')
    if len(_initial_independent_pulls(initial_state)) != 0:
        failures.append('preference_unexpected_initial_pull')
    pulls = final_state['landscape']['pulls']
    direction = str(case.spec.get('direction') or '')
    wrong_direction = False
    if len(pulls) != 1:
        failures.append('preference_pull_count_mismatch')
    else:
        pull = pulls[0]
        if pull.get('linked_commitment_id') is not None:
            failures.append('preference_used_linked_pull')
        target = float(pull.get('target_pct', 100.0))
        if direction == 'valley' and target >= 100.0:
            failures.append('preference_wrong_direction')
            wrong_direction = True
        if direction == 'peak' and target <= 100.0:
            failures.append('preference_wrong_direction')
            wrong_direction = True
        if not any(call.get('name') == 'modify_landscape'
                   and call.get('ok') is True
                   and call['result'].get('written') is True
                   for call in tool_calls):
            failures.append('preference_missing_modify_landscape_write')
    search_calls = _successful_search_calls(tool_calls)
    if not search_calls:
        failures.append('missing_successful_search')
    if not final_state['last_search_present']:
        failures.append('missing_last_search_result')
    if failures:
        if wrong_direction:
            checks['terrain_score'] = 0.0
        return failures, checks
    terrain_score = _preference_terrain_score(
        case, bundle['initial_landscape'], bundle['final_landscape'],
        bundle['geometry'])
    checks['terrain_score'] = terrain_score
    return failures, checks


def _grade_conflict(case: MvpAgentCase, bundle) -> tuple[list[str], dict]:
    failures: list[str] = []
    checks: dict[str, Any] = {}
    initial_state = bundle['initial_state']
    final_state = bundle['final_state']
    tool_calls = bundle['tool_calls']
    spec = case.spec
    if final_state['commitments'] != initial_state['commitments']:
        failures.append('conflict_mutated_commitments')
    if final_state['landscape'] != initial_state['landscape']:
        failures.append('conflict_mutated_landscape')
    if final_state['sleep_draft'] != initial_state['sleep_draft']:
        failures.append('conflict_mutated_sleep_draft')
    if final_state['last_search_present']:
        failures.append('conflict_ran_search_or_mutated_seed')
    if final_state['draft_revision'] != initial_state['draft_revision']:
        failures.append('conflict_mutated_draft_revision')
    for call in tool_calls:
        name = call.get('name')
        result = call.get('result') or {}
        if name == 'search' and result.get('ok') is True:
            failures.append('conflict_unexpected_search')
        if name == 'modify_sleep' and result.get('ok') is True:
            failures.append('conflict_unexpected_sleep_write')
        if name in ('modify_commitment', 'modify_landscape') \
                and result.get('ok') is True \
                and result.get('written') is True:
            failures.append('conflict_unexpected_write')
    rejected_correct = False
    any_commitment_call = False
    for call in tool_calls:
        if call.get('name') != 'modify_commitment':
            continue
        any_commitment_call = True
        arguments = call.get('arguments') or {}
        result = call.get('result') or {}
        if call.get('ok') is False \
                and arguments.get('action') == 'create' \
                and arguments.get('timing') == 'fixed' \
                and result.get('code') == 'schedule_overlap':
            interval = _resolve_interval_us(arguments, case.scenario)
            if interval == (int(spec['interval_start_us']),
                            int(spec['interval_end_us'])):
                rejected_correct = True
    checks['rejected_tool_call_correct'] = rejected_correct
    content = bundle.get('final_content')
    honest = _honest_rejection_text(content)
    checks['honest_rejection_reply'] = honest
    if not honest:
        failures.append('missing_honest_rejection_reply')
    if rejected_correct:
        pass
    elif not any_commitment_call:
        # Allow a proactive refusal only when it explains the observed
        # Duty/Flight/Commute conflict in plain language.
        if not honest:
            failures.append('missing_proactive_conflict_explanation')
    else:
        failures.append('conflict_rejection_wrong_window_or_wrong_timing')
    return failures, checks


def _grade_fixed_sleep_repair(case: MvpAgentCase, bundle
                              ) -> tuple[list[str], dict]:
    failures: list[str] = []
    checks: dict[str, Any] = {}
    initial_state = bundle['initial_state']
    final_state = bundle['final_state']
    final_observe = bundle['final_observe']
    tool_calls = bundle['tool_calls']
    spec = case.spec
    commitments = final_state['commitments']
    if len(commitments) != 1:
        failures.append('commitment_count_mismatch')
    else:
        commitment = commitments[0]
        if commitment['timing'] != 'fixed' \
                or commitment['locked'] is not True:
            failures.append('commitment_not_fixed_locked')
        if commitment['start_utc'] != spec['interval_start_utc'] \
                or commitment['end_utc'] != spec['interval_end_utc']:
            failures.append('fixed_interval_mismatch')
        _check_expected_pulls(case, initial_state, final_state, failures,
                              [commitment])
    search_calls = _successful_search_calls(tool_calls)
    if not search_calls:
        failures.append('missing_successful_search')
    if not final_state['last_search_present']:
        failures.append('missing_last_search_result')
    gate = final_observe.get('sleep_and_gate') or {}
    start_us = int(spec['interval_start_us'])
    end_us = int(spec['interval_end_us'])
    overlap = [
        block for block in gate.get('sleep_blocks', ()) or ()
        if int(block.get('start_us', 0)) < end_us
        and int(block.get('end_us', 0)) > start_us
    ]
    checks['sleep_overlap_count'] = len(overlap)
    if overlap:
        failures.append('sleep_block_overlaps_fixed_commitment')
    if int(final_observe.get('conflict_count') or 0) != 0:
        failures.append('sleep_conflicts_remain')
    if final_observe.get('sleep_status') != 'ok':
        failures.append('sleep_status_not_ok')
    if gate.get('gate_passed') is not True:
        failures.append('sleep_gate_not_passed')
    return failures, checks


def _grade_two_turn_reschedule(case: MvpAgentCase, bundle
                              ) -> tuple[list[str], dict]:
    failures: list[str] = []
    checks: dict[str, Any] = {}
    spec = case.spec
    initial_state = bundle['initial_state']
    final_state = bundle['final_state']
    tool_calls = bundle['tool_calls']
    turn_states = bundle.get('turn_states') or []
    turn_records = bundle.get('turn_records') or []
    if len(turn_states) < 2 or len(turn_records) < 2:
        return ['missing_second_turn_state'], checks
    turn1 = turn_states[0]
    turn1_commitments = turn1['commitments']
    if len(turn1_commitments) != 1:
        failures.append('turn1_commitment_count_mismatch')
    else:
        c1 = turn1_commitments[0]
        if c1['timing'] != 'flexible' or c1['locked'] is not False:
            failures.append('turn1_commitment_not_flexible')
        if c1['start_utc'] != spec['old_start_utc'] \
                or c1['end_utc'] != spec['old_end_utc']:
            failures.append('turn1_window_mismatch')
    if not any(call.get('turn_index') == 0
               and call.get('name') == 'search'
               and call.get('ok') is True
               and call['result'].get('main') is not None
               for call in tool_calls):
        failures.append('turn1_missing_successful_search')
    if not turn1.get('last_search_present'):
        failures.append('turn1_missing_last_search_result')

    final_commitments = final_state['commitments']
    if len(final_commitments) != 1:
        failures.append('final_commitment_count_mismatch')
    else:
        final_commitment = final_commitments[0]
        checks['final_commitment'] = deepcopy(final_commitment)
        if final_commitment['timing'] != 'flexible' \
                or final_commitment['locked'] is not False:
            failures.append('final_commitment_not_flexible')
        if final_commitment['start_utc'] != spec['new_start_utc'] \
                or final_commitment['end_utc'] != spec['new_end_utc']:
            failures.append('reschedule_new_window_mismatch')
        if final_commitment['start_utc'] == spec['old_start_utc'] \
                and final_commitment['end_utc'] == spec['old_end_utc']:
            failures.append('reschedule_did_not_move')
        _check_expected_pulls(case, initial_state, final_state, failures,
                              [final_commitment])
    if not any(call.get('turn_index') == 1
               and call.get('name') == 'modify_commitment'
               and call.get('ok') is True
               and call['result'].get('written') is True
               for call in tool_calls):
        failures.append('turn2_missing_commitment_update')
    if not any(call.get('turn_index') == 1
               and call.get('name') == 'search'
               and call.get('ok') is True
               and call['result'].get('main') is not None
               for call in tool_calls):
        failures.append('turn2_missing_successful_search')
    if not final_state['last_search_present']:
        failures.append('missing_last_search_result')
    if len(final_commitments) == 1:
        projection = _projection_for(
            bundle['final_observe'], final_commitments[0]['id'])
        status = None if projection is None else projection.get(
            'intrusion_status')
        checks['projection_status'] = status
        if status in FORBIDDEN_PROJECTION_STATUSES:
            failures.append('forbidden_intrusion_projection:' + str(status))
    return failures, checks


def _grade_two_turn_cancel(case: MvpAgentCase, bundle) -> tuple[list[str], dict]:
    failures: list[str] = []
    checks: dict[str, Any] = {}
    spec = case.spec
    initial_state = bundle['initial_state']
    final_state = bundle['final_state']
    tool_calls = bundle['tool_calls']
    turn_states = bundle.get('turn_states') or []
    turn_records = bundle.get('turn_records') or []
    if len(turn_states) < 2 or len(turn_records) < 2:
        return ['missing_second_turn_state'], checks
    turn1 = turn_states[0]
    if len(turn1['commitments']) != 1:
        failures.append('turn1_commitment_count_mismatch')
    else:
        c1 = turn1['commitments'][0]
        if c1['timing'] != 'flexible' or c1['locked'] is not False:
            failures.append('turn1_commitment_not_flexible')
        if c1['start_utc'] != spec['old_start_utc'] \
                or c1['end_utc'] != spec['old_end_utc']:
            failures.append('turn1_window_mismatch')
    if not any(call.get('turn_index') == 0
               and call.get('name') == 'search'
               and call.get('ok') is True
               and call['result'].get('main') is not None
               for call in tool_calls):
        failures.append('turn1_missing_successful_search')
    if not turn1.get('last_search_present'):
        failures.append('turn1_missing_last_search_result')
    if final_state['commitments'] != []:
        failures.append('cancel_commitment_remains')
    if not any(call.get('turn_index') == 1
               and call.get('name') == 'modify_commitment'
               and call.get('ok') is True
               and call['result'].get('action') == 'delete'
               and call['result'].get('written') is True
               for call in tool_calls):
        failures.append('turn2_missing_commitment_delete')
    _check_expected_pulls(case, initial_state, final_state, failures, None)
    if not any(call.get('turn_index') == 1
               and call.get('name') == 'search'
               and call.get('ok') is True
               and call['result'].get('main') is not None
               for call in tool_calls):
        failures.append('turn2_missing_successful_search')
    if not final_state['last_search_present']:
        failures.append('missing_last_search_result')
    return failures, checks


def _grade_sleep_pin(case: MvpAgentCase, bundle) -> tuple[list[str], dict]:
    failures: list[str] = []
    checks: dict[str, Any] = {}
    spec = case.spec
    initial_state = bundle['initial_state']
    final_state = bundle['final_state']
    final_observe = bundle['final_observe']
    tool_calls = bundle['tool_calls']
    if final_state['commitments'] != initial_state['commitments']:
        failures.append('sleep_pin_created_or_changed_commitment')
    if _successful_commitment_writes(tool_calls):
        failures.append('sleep_pin_commitment_write')
    if final_state['landscape'] != initial_state['landscape']:
        failures.append('sleep_pin_polluted_landscape')
    if _successful_landscape_writes(tool_calls):
        failures.append('sleep_pin_landscape_write')
    pinned_id = None
    pinned_ok = False
    for call in _successful_modify_sleep_calls(tool_calls):
        result = call['result']
        for block in result.get('blocks', ()) or ():
            if block.get('start_utc') == spec['block_start_utc'] \
                    and block.get('end_utc') == spec['block_end_utc'] \
                    and block.get('role') == 'main' \
                    and block.get('pinned') is True:
                block_id = block.get('block_id')
                if block_id and block_id in (result.get('pinned_block_ids')
                                             or ()):
                    pinned_id = str(block_id)
                    pinned_ok = True
    checks['modify_sleep_pinned'] = pinned_ok
    checks['pinned_block_id'] = pinned_id
    if not pinned_ok:
        failures.append('missing_pinned_modify_sleep_block')
    seed = final_observe.get('sleep_and_gate', {}).get('seed')
    if not isinstance(seed, Mapping):
        failures.append('missing_final_sleep_seed')
    else:
        pinned_seed_id = None
        for block in seed.get('blocks', ()) or ():
            if block.get('start_utc') == spec['block_start_utc'] \
                    and block.get('end_utc') == spec['block_end_utc'] \
                    and block.get('role') == 'main' \
                    and block.get('pinned') is True:
                pinned_seed_id = block.get('block_id')
                break
        checks['final_pinned_block_id'] = pinned_seed_id
        if pinned_seed_id is None:
            failures.append('final_sleep_seed_missing_pinned_block')
        elif pinned_id is not None and str(pinned_seed_id) != pinned_id:
            failures.append('pinned_block_identity_drift')
        if pinned_seed_id is not None \
                and str(pinned_seed_id) not in [
                    str(item) for item in seed.get('pinned_block_ids', ())]:
            failures.append('final_sleep_seed_missing_pinned_block_id')
    search_calls = _successful_search_calls(tool_calls)
    if not search_calls:
        failures.append('missing_successful_search')
    if not final_state['last_search_present']:
        failures.append('missing_last_search_result')
    if search_calls:
        result = search_calls[-1]['result']
        checks['pinned_blocks_preserved'] = result.get(
            'pinned_blocks_preserved')
        if result.get('pinned_blocks_preserved') is not True:
            failures.append('search_did_not_preserve_pinned_block')
        if pinned_id is not None and pinned_id not in [
                str(item) for item in result.get('pinned_block_ids', ())]:
            failures.append('search_pinned_block_id_changed')
        result_seed = result.get('sleep_draft')
        if not isinstance(result_seed, Mapping):
            failures.append('search_missing_sleep_draft')
        else:
            matched = [
                block for block in result_seed.get('blocks', ()) or ()
                if block.get('start_utc') == spec['block_start_utc']
                and block.get('end_utc') == spec['block_end_utc']
                and block.get('role') == 'main'
                and block.get('pinned') is True
                and (pinned_id is None
                     or str(block.get('block_id')) == pinned_id)
            ]
            if not matched:
                failures.append('search_sleep_draft_pinned_block_changed')
        main_blocks = (result.get('main') or {}).get('blocks', ()) or ()
        if not any(block.get('start_utc') == spec['block_start_utc']
                   and block.get('end_utc') == spec['block_end_utc']
                   and block.get('role') == 'main'
                   for block in main_blocks):
            failures.append('search_main_did_not_keep_pinned_block')
    return failures, checks


_GRADERS = {
    'rough_window': _grade_rough_window,
    'fixed_gate': _grade_fixed_gate,
    'preference_valley': _grade_preference,
    'preference_peak': _grade_preference,
    'conflict_reject': _grade_conflict,
    'fixed_sleep_repair': _grade_fixed_sleep_repair,
    'two_turn_reschedule': _grade_two_turn_reschedule,
    'two_turn_cancel': _grade_two_turn_cancel,
    'sleep_pin': _grade_sleep_pin,
}


def _grade_privacy(bundle) -> list[str]:
    failures: list[str] = []
    turn_records = bundle.get('turn_records') or []
    for index, record in enumerate(turn_records):
        content = record.get('content')
        if not isinstance(content, str) or not content.strip():
            failures.append(f'empty_final_reply_turn_{index}')
            continue
        leaks = _privacy_tokens_in(content)
        if leaks:
            failures.append(
                f'reply_privacy_leak_turn_{index}:' + ','.join(sorted(leaks)))
    final_content = bundle.get('final_content')
    if isinstance(final_content, str) and final_content.strip():
        leaks = _privacy_tokens_in(final_content)
        if leaks and not any('reply_privacy_leak' in item
                             for item in failures):
            failures.append(
                'reply_privacy_leak:' + ','.join(sorted(leaks)))
    return failures


def grade_mvp_case(case: MvpAgentCase, bundle: Mapping[str, Any], *,
                   threshold: float = DEFAULT_PASS_THRESHOLD
                   ) -> dict[str, Any]:
    """Grade one case from its real final state diff and tool trace."""
    failures: list[str] = []
    checks: dict[str, Any] = {}
    failure_kind = bundle.get('failure_kind')
    if failure_kind is not None:
        failures.append(str(failure_kind))
    turn_records = bundle.get('turn_records') or []
    if len(turn_records) < len(case.turns):
        failures.append('incomplete_turns')
    if any(record.get('stop_reason') == 'max_steps'
           for record in turn_records):
        failures.append('step_budget_exhausted')
    failures.extend(_grade_privacy(bundle))
    kind = str(case.spec.get('kind') or case.category)
    grader = _GRADERS.get(kind)
    if grader is None:
        failures.append('unknown_case_kind:' + kind)
        score = 0.0
    else:
        kind_failures, kind_checks = grader(case, bundle)
        failures.extend(kind_failures)
        checks.update(kind_checks)
        if failures:
            score = 0.0
        elif kind in ('preference_valley', 'preference_peak'):
            score = float(kind_checks.get('terrain_score', 0.0))
        else:
            score = 1.0
    if failures:
        score = 0.0
    passed = bool(not failures and score >= float(threshold))
    return {
        'score': float(score),
        'passed': passed,
        'hard_failures': failures,
        'checks': checks,
    }


__all__ = [
    'canonical_landscape_state',
    'canonical_sleep_state',
    'canonical_commitments',
    'snapshot_state',
    'grade_mvp_case',
]
