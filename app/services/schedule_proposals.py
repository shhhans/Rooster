"""Direct-commit cross-track ``POST /api/v1/schedule/propose`` service.

Runs the bounded 6-tool SchedulingAgent on one session draft and commits the
turn atomically in a single ``EventStore.transaction()`` with
``input_revision`` optimistic concurrency, idempotency key and final
hard-conflict verification (zero writes on failure).  Agent-determined
``Fixed`` Commitments persist as ``fixed``; ``Flexible`` Commitments and
proposed Sleep Block changes persist as ``flexible``.  Legacy whole-proposal
accept/reject staging is removed.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import uuid
from typing import Any, Dict, List, Mapping, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.contracts.time import dt, stamp
from app.domain.timeline.models import ScheduleEvent
from app.domain.timeline.store import _iso_z
from app.evaluation.constants import DUTY_EVENT_KINDS
from app.planner.agent import DEFAULT_MAX_STEPS, SchedulingAgent, build_default_provider
from app.planner.tools import PlannerToolSession
from app.services.public_privacy import sanitize_public
from app.services.schedule_snapshot import (
    ScheduleApiError,
    build_timeline_context,
    effective_event_rows,
    schedule_span_from_row,
    sleep_row_span,
)
from app.services.write_state import begin_write, finish_write

__all__ = ['sanitize_public', 'propose_schedule_commit']


def _row_payload(row: Mapping[str, Any]) -> Dict[str, Any]:
    raw = row.get('payload')
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
            return loaded if isinstance(loaded, dict) else {}
        except ValueError:
            return {}
    return {}


def _final_sleep_blocks(session: PlannerToolSession) -> List[Dict[str, Any]]:
    seed = session.sleep_draft
    if seed is None:
        return []
    pinned_indices = set(seed.pinned_block_indices)
    pinned_ids = set(seed.pinned_block_ids)
    blocks: List[Dict[str, Any]] = []
    for index, block in enumerate(seed.blocks):
        start = dt(block.start_utc)
        end = dt(block.end_utc)
        blocks.append({
            'block_id': block.block_id,
            'start_utc': stamp(start),
            'end_utc': stamp(end),
            'role': block.role,
            'pinned': (index in pinned_indices
                       or (block.block_id is not None
                           and block.block_id in pinned_ids)),
            'duration_minutes': (end - start).total_seconds() / 60.0,
        })
    blocks.sort(key=lambda item: (item['start_utc'], item['end_utc'],
                                  str(item.get('block_id') or '')))
    return blocks


def _public_sleep_block(block: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        'block_id': block.get('block_id'),
        'start_utc': block.get('start_utc'),
        'end_utc': block.get('end_utc'),
        'role': block.get('role', 'main'),
        'pinned': bool(block.get('pinned', False)),
        'timing': 'flexible',
        'locked': False,
        'flexible': True,
        'duration_minutes': block.get('duration_minutes'),
    }


def _sleep_signature(block: Mapping[str, Any]) -> Tuple[str, str, str]:
    return (str(block.get('start_utc')), str(block.get('end_utc')),
            str(block.get('role', 'main')))


def _pair_sleep_blocks(original: List[Dict[str, Any]],
                       final: List[Dict[str, Any]]
                       ) -> Tuple[List[Tuple[int, int]],
                                  List[Dict[str, Any]],
                                  List[Dict[str, Any]]]:
    """Pair original/final sleep blocks by signature multiset.

    Exact ``block_id`` + signature matches are preferred first, then remaining
    blocks are paired by signature alone.  Returns ``(pairs, added, removed)``
    where ``pairs`` are ``(original_index, final_index)`` unchanged blocks.
    """
    remaining_original: List[Optional[int]] = list(range(len(original)))
    final_by_id: Dict[str, List[int]] = {}
    for index, block in enumerate(final):
        block_id = block.get('block_id')
        if block_id is not None:
            final_by_id.setdefault(str(block_id), []).append(index)
    matched_final: set[int] = set()
    pairs: List[Tuple[int, int]] = []
    for o_index, block in enumerate(original):
        block_id = block.get('block_id')
        if block_id is None:
            continue
        for f_index in final_by_id.get(str(block_id), []):
            if f_index in matched_final:
                continue
            if _sleep_signature(block) == _sleep_signature(final[f_index]):
                pairs.append((o_index, f_index))
                remaining_original[o_index] = None
                matched_final.add(f_index)
                break
    original_by_signature: Dict[Tuple[str, str, str], List[int]] = {}
    for o_index, block in enumerate(original):
        if remaining_original[o_index] is None:
            continue
        original_by_signature.setdefault(
            _sleep_signature(block), []).append(o_index)
    unmatched_final: List[int] = []
    for f_index, block in enumerate(final):
        if f_index in matched_final:
            continue
        signature = _sleep_signature(block)
        candidates = original_by_signature.get(signature)
        if candidates:
            o_index = candidates.pop(0)
            remaining_original[o_index] = None
            matched_final.add(f_index)
            pairs.append((o_index, f_index))
        else:
            unmatched_final.append(f_index)
    added = [final[index] for index in unmatched_final]
    removed = [
        original[index] for index, value in enumerate(remaining_original)
        if value is not None
    ]
    return pairs, added, removed


def _sleep_row_protected(row: Any, block: Mapping[str, Any]) -> bool:
    if bool(block.get('pinned', False)):
        return True
    raw = getattr(row, 'payload', None)
    payload = _row_payload({'payload': raw})
    timing = payload.get('timing')
    return (str(timing or '') == 'fixed'
            or bool(payload.get('locked'))
            or bool(payload.get('pinned')))


def _sleep_diff(original: List[Dict[str, Any]],
                final: List[Dict[str, Any]]) -> Dict[str, Any]:
    _pairs, added, removed = _pair_sleep_blocks(original, final)
    changed: List[Dict[str, Any]] = []
    original_by_id = {
        str(block.get('block_id')): block for block in original
        if block.get('block_id') is not None
    }
    for block in final:
        block_id = block.get('block_id')
        if block_id is None or str(block_id) not in original_by_id:
            continue
        old = original_by_id[str(block_id)]
        if _sleep_signature(old) != _sleep_signature(block):
            changed.append({
                'block_id': block_id,
                'before': _public_sleep_block(old),
                'after': _public_sleep_block(block),
            })
    added_public = [_public_sleep_block(block) for block in added]
    removed_public = [_public_sleep_block(block) for block in removed]
    has_changes = bool(added_public or removed_public or changed)
    return {
        'added': added_public,
        'removed': removed_public,
        'changed': changed,
        'has_changes': has_changes,
    }


def _sleep_change_ids(original: List[Dict[str, Any]],
                      final: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    original_by_id = {
        str(block['block_id']): block for block in original
        if block.get('block_id') is not None
    }
    original_signatures = {_sleep_signature(block) for block in original}
    matched_signatures: set[Tuple[str, str, str]] = set()
    changed_ids: List[str] = []
    unchanged_ids: List[str] = []
    for block in final:
        block_id = str(block.get('block_id') or '')
        signature = _sleep_signature(block)
        old = original_by_id.get(block_id)
        if old is not None and _sleep_signature(old) == signature:
            unchanged_ids.append(block_id)
            matched_signatures.add(signature)
        elif signature in original_signatures and signature not in matched_signatures:
            unchanged_ids.append(block_id)
            matched_signatures.add(signature)
        else:
            changed_ids.append(block_id)
    final_ids = set(changed_ids) | set(unchanged_ids)
    removed_ids = [
        str(block['block_id']) for block in original
        if block.get('block_id') is not None
        and str(block['block_id']) not in final_ids
    ]
    return {
        'changed_sleep_ids': changed_ids,
        'unchanged_sleep_ids': unchanged_ids,
        'removed_sleep_ids': removed_ids,
    }


def _extract_objective_metrics(tool_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    for item in reversed(tool_results):
        if item.get('tool') != 'search':
            continue
        result = item.get('result') or {}
        if not result.get('ok') or not isinstance(result.get('main'), Mapping):
            continue
        main = result['main']
        objective = dict(main.get('objective') or {})
        intent = dict(main.get('intent') or {})
        summary = {
            'w_eff': objective.get('w_eff'),
            'exceedance_hours': objective.get('exceedance_hours'),
            'reserve_score_end': objective.get('reserve_score_end'),
            'intended_waking_hours': intent.get('intent_weighted_waking_hours'),
        }
        return {
            **summary,
            'objective': objective,
            'intent': intent,
            'raw_metrics': dict(main.get('raw_metrics') or objective),
        }
    return {}


def _local_text(instant: datetime, timezone_name: str) -> str:
    try:
        zone = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError):
        zone = ZoneInfo('UTC')
    return instant.astimezone(zone).replace(tzinfo=None).isoformat()


def _overlap(a_start: datetime, a_end: datetime, b_start: datetime,
             b_end: datetime) -> Optional[Tuple[datetime, datetime]]:
    start = max(a_start, b_start)
    end = min(a_end, b_end)
    if start < end:
        return start, end
    return None


def _conflict_payload(overlap: Tuple[datetime, datetime],
                      **fields: Any) -> Dict[str, Any]:
    return {
        **fields,
        'overlap_start_utc': stamp(overlap[0]),
        'overlap_end_utc': stamp(overlap[1]),
        'overlap_minutes': (overlap[1] - overlap[0]).total_seconds() / 60.0,
    }


def _validate_combined_state(rows: List[Dict[str, Any]],
                             final_commitments: List[Dict[str, Any]],
                             final_sleep_blocks: List[Dict[str, Any]],
                             excluded_commitment_ids: set[str],
                             excluded_sleep_ids: set[str]
                             ) -> List[Dict[str, Any]]:
    conflicts: List[Dict[str, Any]] = []
    duties: List[Dict[str, Any]] = []
    remaining_sleep: List[Dict[str, Any]] = []
    for row in rows:
        event_id = str(row['event_id'])
        payload = _row_payload(row)
        if row.get('track') == 'schedule':
            title = str(row.get('title') or '')
            if title in DUTY_EVENT_KINDS or payload.get('kind') in DUTY_EVENT_KINDS:
                span = schedule_span_from_row(row)
                if span is None:
                    continue
                kind = title if title in DUTY_EVENT_KINDS else str(payload.get('kind'))
                duties.append({
                    'id': event_id, 'kind': kind,
                    'start': span[0], 'end': span[1],
                    'start_utc': stamp(span[0]), 'end_utc': stamp(span[1]),
                })
            elif event_id in excluded_commitment_ids:
                continue
        elif row.get('track') == 'sleep':
            if str(row.get('realization') or 'planned') != 'planned':
                continue
            if event_id in excluded_sleep_ids:
                continue
            span = sleep_row_span(row)
            if span is None:
                continue
            remaining_sleep.append({
                'id': event_id,
                'block_id': payload.get('block_id') or f'sleep-{event_id}',
                'role': payload.get('role', 'main'),
                'start': span[0], 'end': span[1],
                'start_utc': stamp(span[0]), 'end_utc': stamp(span[1]),
            })

    commitment_spans = []
    for item in final_commitments:
        if item.get('forbidden_projection'):
            conflicts.append({
                'kind': 'commitment_projection',
                'type': 'forbidden_flexible_intrusion',
                'id': item.get('id'),
                'commitment_id': item.get('id'),
                'intrusion_status': item.get('intrusion_status'),
                'message': 'flexible commitment projection is mid-split or fully covered',
            })
            continue
        if not item.get('start_utc') or not item.get('end_utc'):
            conflicts.append({
                'kind': 'invalid_interval', 'id': item.get('id'),
                'message': 'commitment has no persistable visible window',
            })
            continue
        try:
            start = dt(item['start_utc'])
            end = dt(item['end_utc'])
        except Exception:
            conflicts.append({
                'kind': 'invalid_interval', 'id': item.get('id'),
                'message': 'commitment has an invalid interval',
            })
            continue
        if end <= start:
            conflicts.append({
                'kind': 'invalid_interval', 'id': item.get('id'),
                'message': 'commitment requires start before end',
            })
            continue
        commitment_spans.append({
            'id': item.get('id'),
            'title': item.get('title'),
            'timing': item.get('timing'),
            'start': start, 'end': end,
            'start_utc': stamp(start), 'end_utc': stamp(end),
        })

    sleep_spans = []
    for item in final_sleep_blocks:
        try:
            start = dt(item['start_utc'])
            end = dt(item['end_utc'])
        except Exception:
            conflicts.append({
                'kind': 'invalid_interval', 'id': item.get('block_id'),
                'message': 'sleep block has an invalid interval',
            })
            continue
        if end <= start:
            conflicts.append({
                'kind': 'invalid_interval', 'id': item.get('block_id'),
                'message': 'sleep block requires start before end',
            })
            continue
        sleep_spans.append({
            'id': item.get('block_id'), 'block_id': item.get('block_id'),
            'role': item.get('role', 'main'),
            'start': start, 'end': end,
            'start_utc': stamp(start), 'end_utc': stamp(end),
        })
    sleep_spans.extend(remaining_sleep)

    fixed_spans = [item for item in commitment_spans if item['timing'] == 'fixed']
    for fixed in fixed_spans:
        for duty in duties:
            overlap = _overlap(fixed['start'], fixed['end'], duty['start'], duty['end'])
            if overlap is not None:
                conflicts.append(_conflict_payload(
                    overlap, kind=duty['kind'], type=duty['kind'],
                    id=duty['id'], event_id=duty['id'],
                    commitment_id=fixed['id'],
                    start_utc=duty['start_utc'], end_utc=duty['end_utc']))
        for sleep in sleep_spans:
            overlap = _overlap(fixed['start'], fixed['end'], sleep['start'], sleep['end'])
            if overlap is not None:
                conflicts.append(_conflict_payload(
                    overlap, kind='sleep_block', type='sleep_block',
                    id=sleep.get('id'), block_id=sleep.get('block_id'),
                    commitment_id=fixed['id'],
                    start_utc=sleep['start_utc'], end_utc=sleep['end_utc']))
    for index, first in enumerate(fixed_spans):
        for second in fixed_spans[index + 1:]:
            overlap = _overlap(first['start'], first['end'], second['start'], second['end'])
            if overlap is not None:
                conflicts.append(_conflict_payload(
                    overlap, kind='fixed_commitment',
                    type='existing_fixed_commitment', id=second['id'],
                    commitment_id=first['id'],
                    start_utc=second['start_utc'], end_utc=second['end_utc']))
    for sleep in sleep_spans:
        for duty in duties:
            overlap = _overlap(sleep['start'], sleep['end'], duty['start'], duty['end'])
            if overlap is not None:
                conflicts.append(_conflict_payload(
                    overlap, kind=duty['kind'], type=duty['kind'],
                    id=duty['id'], event_id=duty['id'],
                    block_id=sleep.get('block_id'),
                    start_utc=duty['start_utc'], end_utc=duty['end_utc']))
    for index, first in enumerate(sleep_spans):
        for second in sleep_spans[index + 1:]:
            overlap = _overlap(first['start'], first['end'], second['start'], second['end'])
            if overlap is not None:
                conflicts.append(_conflict_payload(
                    overlap, kind='sleep_overlap', type='overlapping_sleep_blocks',
                    id=second.get('block_id'), block_id=first.get('block_id'),
                    start_utc=second['start_utc'], end_utc=second['end_utc']))
    return conflicts


def propose_schedule_commit(store, *, user_id: str, message: str,
                            input_revision: Any,
                            idempotency_key: Any,
                            reference_time_utc: Any = None,
                            horizon_hours: Optional[float] = None,
                            context: Any = None,
                            memory: Any = None,
                            provider: Any = None,
                            max_steps: int = DEFAULT_MAX_STEPS
                            ) -> Dict[str, Any]:
    if not isinstance(user_id, str) or not user_id.strip():
        raise ScheduleApiError(400, 'invalid_user', 'user_id is required')
    if not isinstance(message, str) or not message.strip():
        raise ScheduleApiError(400, 'invalid_message', 'message is required')
    fingerprint_payload = {
        'user_id': user_id, 'message': message,
        'reference_time_utc': (stamp(reference_time_utc)
                               if reference_time_utc is not None else None),
        'horizon_hours': horizon_hours,
        'context': context, 'memory': memory,
        'max_steps': max_steps,
        'input_revision': input_revision,
    }
    scope = 'POST /api/v1/schedule/propose'
    # Preflight revision/idempotency before paying for the LLM turn.
    with store.transaction():
        preflight = begin_write(
            store, user_id=user_id, scope=scope,
            idempotency_key=idempotency_key,
            input_revision=input_revision,
            fingerprint_payload=fingerprint_payload)
        if preflight.replay is not None:
            return preflight.replay

    timeline_context = build_timeline_context(
        store, user_id, reference_time_utc=reference_time_utc,
        horizon_hours=horizon_hours)
    initial_blocks = [
        {
            'block_id': block['block_id'],
            'start_utc': block['start_utc'],
            'end_utc': block['end_utc'],
            'role': block['role'],
        }
        for block in timeline_context['planned_sleep_blocks']
    ]
    session = PlannerToolSession(
        deepcopy(timeline_context['snapshot']),
        reference_time_utc=timeline_context['reference_time_utc'],
        horizon_hours=timeline_context['horizon_hours'],
        initial_sleep_blocks=initial_blocks if initial_blocks else None,
        timezone_name=timeline_context['timezone'],
    )
    active_provider = provider or build_default_provider()
    agent = SchedulingAgent(active_provider, max_steps=max_steps)
    agent_result = agent.run(session, message, context=context, memory=memory)

    observed = session.observe()
    schedule_block = observed['schedule']
    final_records: List[Dict[str, Any]] = []
    for raw in schedule_block['commitments']:
        record = deepcopy(raw)
        cid = str(record.get('id') or record.get('commitment_id'))
        record['id'] = cid
        record['commitment_id'] = cid
        final_records.append(record)
    projections = {
        str(item.get('id') or item.get('commitment_id')): item
        for item in schedule_block.get('flexible_commitment_projections', [])
    }
    original_commitments: Dict[str, Dict[str, Any]] = timeline_context['commitments']

    for record in final_records:
        cid = record['id']
        if cid in original_commitments:
            continue
        with store.lock:
            existing = store.get_by_id(cid)
        if existing is not None:
            new_id = 'commitment-' + uuid.uuid4().hex[:12]
            projection = projections.pop(cid, None)
            record['id'] = new_id
            record['commitment_id'] = new_id
            if projection is not None:
                projection['id'] = new_id
                projection['commitment_id'] = new_id
                projections[new_id] = projection
    final_by_id = {record['id']: record for record in final_records}

    commitment_diffs: List[Dict[str, Any]] = []
    commitment_changes_internal: List[Dict[str, Any]] = []
    final_commitments_internal: List[Dict[str, Any]] = []
    original_commitment_ids = list(original_commitments.keys())

    for record in sorted(final_records, key=lambda item: (
            item.get('start_utc') or '', item['id'])):
        cid = record['id']
        original = original_commitments.get(cid)
        timing = record.get('timing')
        if timing not in ('fixed', 'flexible'):
            timing = 'fixed' if bool(record.get('locked', True)) else 'flexible'
        flexible = timing == 'flexible'
        projection = projections.get(cid) if flexible else None
        intrusion_status = (projection or {}).get('intrusion_status', 'intact')
        raw_start = str(record.get('start_utc'))
        raw_end = str(record.get('end_utc'))
        visible_start, visible_end = raw_start, raw_end
        forbidden_projection = False
        if flexible and projection is not None:
            if intrusion_status in ('cropped_left', 'cropped_right'):
                if projection.get('effective_start_utc') and projection.get('effective_end_utc'):
                    visible_start = str(projection['effective_start_utc'])
                    visible_end = str(projection['effective_end_utc'])
            elif intrusion_status in ('mid_split', 'fully_covered'):
                forbidden_projection = True
                if projection.get('effective_start_utc') and projection.get('effective_end_utc'):
                    visible_start = str(projection['effective_start_utc'])
                    visible_end = str(projection['effective_end_utc'])
                else:
                    visible_start = None
                    visible_end = None
        duration_minutes = None
        if visible_start and visible_end:
            duration_minutes = (dt(visible_end) - dt(visible_start)).total_seconds() / 60.0
        raw_duration = (dt(raw_end) - dt(raw_start)).total_seconds() / 60.0
        target_pct = record.get('target_pct')
        if target_pct is None and original is not None:
            target_pct = original.get('target_pct')
        if target_pct is None:
            target_pct = 150.0
        title = str(record.get('title') or 'commitment')
        timezone_name = str(record.get('timezone') or timeline_context['timezone'])

        if original is None:
            action = 'create'
        else:
            changed = (
                original.get('title') != title
                or original.get('timing') != timing
                or original.get('start_utc') != raw_start
                or original.get('end_utc') != raw_end
                or (original.get('target_pct') is not None
                    and float(original['target_pct']) != float(target_pct))
                or (flexible and visible_start != original.get('start_utc'))
                or (flexible and visible_end != original.get('end_utc'))
                or forbidden_projection
            )
            action = 'update' if changed else 'unchanged'
        internal_record = {
            'id': cid,
            'commitment_id': cid,
            'title': title,
            'timing': timing,
            'locked': timing == 'fixed',
            'start_utc': visible_start,
            'end_utc': visible_end,
            'requested_start_utc': raw_start,
            'requested_end_utc': raw_end,
            'target_pct': float(target_pct),
            'timezone': timezone_name,
            'intrusion_status': intrusion_status,
            'forbidden_projection': forbidden_projection,
            'action': action,
        }
        final_commitments_internal.append(internal_record)
        if action == 'unchanged':
            continue
        diff = {
            'action': action,
            'id': cid,
            'commitment_id': cid,
            'title': title,
            'timing': timing,
            'proposed_timing': timing,
            'locked': timing == 'fixed',
            'flexible': flexible,
            'start_utc': visible_start,
            'end_utc': visible_end,
            'effective_start_utc': visible_start,
            'effective_end_utc': visible_end,
            'visible_start_utc': visible_start,
            'visible_end_utc': visible_end,
            'proposed_start_utc': visible_start,
            'proposed_end_utc': visible_end,
            'requested_start_utc': raw_start,
            'requested_end_utc': raw_end,
            'draft_start_utc': raw_start,
            'draft_end_utc': raw_end,
            'previous_start_utc': original.get('start_utc') if original else None,
            'previous_end_utc': original.get('end_utc') if original else None,
            'original_start_utc': (original.get('start_utc')
                                   if original else raw_start),
            'original_end_utc': (original.get('end_utc')
                                 if original else raw_end),
            'intrusion_status': intrusion_status,
            'remaining_minutes': ((projection or {}).get('remaining_minutes')
                                  if flexible else duration_minutes),
            'cropped_minutes': ((projection or {}).get('cropped_minutes')
                                if flexible else 0.0),
            'original_minutes': ((projection or {}).get('original_minutes')
                                 if flexible else raw_duration),
            'current_duration_minutes': duration_minutes,
            'duration_minutes': duration_minutes,
            'timezone': timezone_name,
        }
        commitment_diffs.append(diff)
        commitment_changes_internal.append(internal_record)

    for cid, original in original_commitments.items():
        if cid in final_by_id:
            continue
        diff = {
            'action': 'delete',
            'id': cid,
            'commitment_id': cid,
            'title': original.get('title'),
            'timing': original.get('timing'),
            'proposed_timing': original.get('timing'),
            'locked': original.get('timing') == 'fixed',
            'flexible': original.get('timing') == 'flexible',
            'start_utc': None,
            'end_utc': None,
            'proposed_start_utc': None,
            'proposed_end_utc': None,
            'requested_start_utc': None,
            'requested_end_utc': None,
            'previous_start_utc': original.get('start_utc'),
            'previous_end_utc': original.get('end_utc'),
            'original_start_utc': original.get('start_utc'),
            'original_end_utc': original.get('end_utc'),
            'intrusion_status': None,
            'timezone': original.get('timezone'),
        }
        commitment_diffs.append(diff)
        commitment_changes_internal.append({
            'id': cid,
            'commitment_id': cid,
            'action': 'delete',
            'title': original.get('title'),
            'timing': original.get('timing'),
            'start_utc': None,
            'end_utc': None,
            'previous_start_utc': original.get('start_utc'),
            'previous_end_utc': original.get('end_utc'),
            'timezone': original.get('timezone'),
            'target_pct': original.get('target_pct'),
            'forbidden_projection': False,
        })

    original_sleep_blocks = [
        _public_sleep_block(block)
        for block in timeline_context['planned_sleep_blocks']
    ]
    final_sleep_blocks = _final_sleep_blocks(session)
    if final_sleep_blocks:
        for index, block in enumerate(final_sleep_blocks):
            if not block.get('block_id'):
                block['block_id'] = f'sleep-block-{index + 1}-{uuid.uuid4().hex[:8]}'
    final_sleep_public = [_public_sleep_block(block) for block in final_sleep_blocks]
    sleep_changes = _sleep_diff(original_sleep_blocks, final_sleep_public)
    sleep_id_changes = _sleep_change_ids(original_sleep_blocks, final_sleep_public)
    sleep_plan_public = {
        'blocks': final_sleep_public,
        'previous_blocks': original_sleep_blocks,
        'current_blocks': original_sleep_blocks,
        'changes': sleep_changes,
        'added': sleep_changes['added'],
        'removed': sleep_changes['removed'],
        'changed': sleep_changes['changed'],
        'has_changes': sleep_changes['has_changes'],
    }
    metrics = _extract_objective_metrics(agent_result.tool_results)
    created_at = _iso_z(datetime.now(timezone.utc))
    assistant_message = agent_result.content or (
        'The schedule changes are committed.')

    with store.transaction() as conn:
        ctx = begin_write(
            store, user_id=user_id, scope=scope,
            idempotency_key=idempotency_key,
            input_revision=input_revision,
            fingerprint_payload=fingerprint_payload)
        if ctx.replay is not None:
            return ctx.replay
        rows = effective_event_rows(store, user_id)
        planned_sleep_ids = set(
            timeline_context.get('planned_sleep_event_ids', []))
        original_sleep_internal = list(
            timeline_context.get('planned_sleep_blocks') or [])
        sleep_pairs, added_sleep_blocks, removed_sleep_blocks = (
            _pair_sleep_blocks(original_sleep_internal, final_sleep_blocks))
        retained_sleep_block_ids: set[str] = set()
        for o_index, _f_index in sleep_pairs:
            block_id = original_sleep_internal[o_index].get('block_id')
            if block_id is not None:
                retained_sleep_block_ids.add(str(block_id))
        retract_sleep_event_ids: List[str] = []
        protected_sleep_event_ids: set[str] = set()
        for old_block in removed_sleep_blocks:
            old_event_id = old_block.get('event_id')
            if old_event_id is None:
                continue
            old_event_id = str(old_event_id)
            existing = store.get_by_id(old_event_id)
            if existing is None or existing.retracted:
                continue
            if _sleep_row_protected(existing, old_block):
                protected_sleep_event_ids.add(old_event_id)
                old_block_id = old_block.get('block_id')
                if old_block_id is not None:
                    retained_sleep_block_ids.add(str(old_block_id))
            else:
                retract_sleep_event_ids.append(old_event_id)
        conflicts = _validate_combined_state(
            rows,
            final_commitments_internal,
            final_sleep_blocks,
            excluded_commitment_ids=set(original_commitment_ids),
            excluded_sleep_ids=planned_sleep_ids - protected_sleep_event_ids,
        )
        if conflicts:
            raise ScheduleApiError(
                409, 'proposal_conflict',
                'the committed Commitment and Sleep Plan state still has hard conflicts',
                conflicts=conflicts,
                conflict_intervals=conflicts,
                conflict_count=len(conflicts),
                written=False)

        now = datetime.now(timezone.utc).replace(microsecond=0)
        now_iso = _iso_z(now)
        impacted_times: List[str] = []
        applied_commitments: List[Dict[str, Any]] = []
        for change in commitment_changes_internal:
            action = change.get('action')
            cid = change['id']
            if action == 'delete':
                existing = store.get_by_id(cid)
                if existing is not None and not existing.retracted:
                    conn.execute(
                        """UPDATE events
                           SET retracted=1, retracted_at=?, retracted_reason=?,
                               updated_at=?
                           WHERE event_id=?""",
                        (now_iso, 'schedule agent delete', now_iso, cid))
                    impacted_times.append(existing.local_time
                                          or _iso_z(existing.occurred_at_utc))
                applied_commitments.append({
                    'action': 'delete', 'id': cid, 'commitment_id': cid,
                    'deleted': True,
                })
                continue
            final_item = final_by_id.get(cid) or change
            timing = final_item.get('timing') or 'flexible'
            locked = timing == 'fixed'
            start_text = change.get('start_utc')
            end_text = change.get('end_utc')
            start_dt = dt(start_text)
            end_dt = dt(end_text)
            timezone_name = str(final_item.get('timezone')
                                or change.get('timezone')
                                or timeline_context['timezone'])
            local_time = _local_text(start_dt, timezone_name)
            title = str(final_item.get('title') or change.get('title')
                        or 'commitment')
            target_pct = change.get('target_pct')
            if target_pct is None:
                target_pct = 150.0
            commit_payload = {
                'title': title,
                'timing': timing,
                'locked': locked,
                'target_pct': float(target_pct),
                'end_utc': stamp(end_dt),
                'timezone': timezone_name,
            }
            linked_peak = {
                'peak_id': f'commitment:{cid}:peak',
                'pull_id': f'commitment:{cid}:peak',
                'start_utc': stamp(start_dt),
                'end_utc': stamp(end_dt),
                'target_pct': float(target_pct),
                'tau_hours': 0.5,
            }
            commit_payload['linked_peak'] = linked_peak
            if action == 'create':
                existing = store.get_by_id(cid)
                event_id = cid
                if existing is not None:
                    event_id = str(uuid.uuid4())
                event = ScheduleEvent(
                    event_id=event_id,
                    track='schedule',
                    user_id=user_id,
                    dedupe_key='schedule-agent-commitment:' + uuid.uuid4().hex,
                    occurred_at_utc=start_dt,
                    local_time=local_time,
                    timezone=timezone_name,
                    source='agent',
                    status='planned',
                    title='commitment',
                    payload=commit_payload,
                    confirmation='accepted',
                    realization='planned',
                    created_at=now,
                    updated_at=now,
                )
                store.insert(event, bump_revision=False)
                impacted_times.append(local_time)
                applied_commitments.append({
                    'action': 'create',
                    'id': event_id,
                    'commitment_id': event_id,
                    'title': title,
                    'timing': timing,
                    'locked': locked,
                    'start_utc': stamp(start_dt),
                    'end_utc': stamp(end_dt),
                    'timezone': timezone_name,
                    'duration_minutes': (end_dt - start_dt).total_seconds() / 60.0,
                    'linked_peak': linked_peak,
                })
            elif action == 'update':
                existing = store.get_by_id(cid)
                if existing is None:
                    raise ScheduleApiError(
                        409, 'proposal_conflict',
                        f'commitment {cid!r} no longer exists',
                        commitment_id=cid, written=False)
                existing_payload = {}
                if existing.payload:
                    try:
                        loaded = (json.loads(existing.payload)
                                  if isinstance(existing.payload, str)
                                  else dict(existing.payload))
                        if isinstance(loaded, dict):
                            existing_payload = loaded
                    except ValueError:
                        existing_payload = {}
                existing_payload.update(commit_payload)
                conn.execute(
                    """UPDATE events
                       SET occurred_at_utc=?, local_time=?, timezone=?,
                           title=?, payload=?, updated_at=?
                       WHERE event_id=?""",
                    (stamp(start_dt), local_time, timezone_name,
                     'commitment',
                     json.dumps(existing_payload, ensure_ascii=False),
                     now_iso, cid))
                conn.execute(
                    """INSERT INTO event_revisions(event_id, revision, updated_at)
                       VALUES (?, 2, ?)
                       ON CONFLICT(event_id) DO UPDATE SET
                           revision = revision + 1,
                           updated_at = excluded.updated_at""",
                    (cid, now_iso))
                impacted_times.append(local_time)
                applied_commitments.append({
                    'action': 'update',
                    'id': cid,
                    'commitment_id': cid,
                    'title': title,
                    'timing': timing,
                    'locked': locked,
                    'start_utc': stamp(start_dt),
                    'end_utc': stamp(end_dt),
                    'timezone': timezone_name,
                    'duration_minutes': (end_dt - start_dt).total_seconds() / 60.0,
                    'linked_peak': linked_peak,
                })

        if sleep_changes['has_changes']:
            for old_id in retract_sleep_event_ids:
                existing = store.get_by_id(old_id)
                if existing is None or existing.retracted:
                    continue
                conn.execute(
                    """UPDATE events
                       SET retracted=1, retracted_at=?, retracted_reason=?,
                           updated_at=?
                       WHERE event_id=?""",
                    (now_iso, 'replaced by schedule agent turn', now_iso,
                     old_id))
                impacted_times.append(existing.local_time
                                      or _iso_z(existing.occurred_at_utc))
            for block in added_sleep_blocks:
                block_id = block.get('block_id')
                if block_id is None or str(block_id) in retained_sleep_block_ids:
                    continue
                start_dt = dt(block['start_utc'])
                end_dt = dt(block['end_utc'])
                timezone_name = str(block.get('timezone')
                                    or timeline_context['timezone'] or 'UTC')
                local_start = _local_text(start_dt, timezone_name)
                local_end = _local_text(end_dt, timezone_name)
                event_id = str(uuid.uuid4())
                sleep_payload = {
                    'sleep_start': local_start,
                    'sleep_end': local_end,
                    'role': block.get('role', 'main'),
                    'block_id': block_id,
                    'pinned': bool(block.get('pinned', False)),
                    'timing': 'flexible',
                    'locked': False,
                }
                event = ScheduleEvent(
                    event_id=event_id,
                    track='sleep',
                    user_id=user_id,
                    dedupe_key=f'schedule-agent-sleep:{event_id}',
                    occurred_at_utc=start_dt,
                    local_time=local_start,
                    timezone=timezone_name,
                    source='agent',
                    status='planned',
                    title='sleep',
                    payload=sleep_payload,
                    confirmation='accepted',
                    realization='planned',
                    created_at=now,
                    updated_at=now,
                )
                store.insert(event, bump_revision=False)
                impacted_times.append(local_start)

        local_day = (impacted_times[0][:10] if impacted_times
                     else str(timeline_context.get('reference_time_utc') or '')[:10])
        store._bump_input_revision(
            user_id, local_day, origin='input',
            affected_at_utc=(impacted_times[0] if impacted_times else None))
        new_revision = store.get_input_revision(user_id)

        public_changes = []
        for item in applied_commitments:
            if item.get('action') == 'delete':
                continue
            public_changes.append({
                'action': item['action'],
                'id': item['id'],
                'commitment_id': item['commitment_id'],
                'title': item['title'],
                'timing': item['timing'],
                'locked': item['locked'],
                'flexible': item['timing'] == 'flexible',
                'start_utc': item['start_utc'],
                'end_utc': item['end_utc'],
                'timezone': item['timezone'],
                'duration_minutes': item['duration_minutes'],
                'linked_peak': item.get('linked_peak'),
            })
        payload = {
            'status': 'committed',
            'user_id': user_id,
            'base_revision': ctx.current_revision,
            'previous_input_revision': ctx.current_revision,
            'input_revision': new_revision,
            'applied': True,
            'written': True,
            'commitments': deepcopy(commitment_diffs),
            'commitment_changes': deepcopy(commitment_diffs),
            'commitment_diffs': deepcopy(commitment_diffs),
            'applied_commitments': public_changes,
            'changes': {
                'commitments': deepcopy(commitment_diffs),
                'sleep_plan': deepcopy(sleep_plan_public),
            },
            'sleep_plan': deepcopy(sleep_plan_public),
            'sleep_plan_diff': deepcopy(sleep_plan_public),
            'sleep_blocks': deepcopy(final_sleep_public),
            'sleep_plan_blocks': deepcopy(final_sleep_public),
            'sleep_changes': deepcopy(sleep_changes),
            'changed_sleep_ids': sleep_id_changes['changed_sleep_ids'],
            'unchanged_sleep_ids': sleep_id_changes['unchanged_sleep_ids'],
            'removed_sleep_ids': sleep_id_changes['removed_sleep_ids'],
            'fixed_commitment_ids': [
                item['id'] for item in applied_commitments
                if item.get('timing') == 'fixed' and not item.get('deleted')
            ],
            'flexible_commitment_ids': [
                item['id'] for item in applied_commitments
                if item.get('timing') == 'flexible' and not item.get('deleted')
            ],
            'assistant_message': assistant_message,
            'reply': assistant_message,
            'message': assistant_message,
            'objective_metrics': deepcopy(metrics),
            'objective_metrics_summary': deepcopy(metrics),
            'metrics': deepcopy(metrics),
            'has_changes': bool(commitment_diffs
                                or sleep_changes['has_changes']),
            'agent_steps': agent_result.steps,
            'tools_used': [trace['tool'] for trace in agent_result.tool_trace],
            'created_at': created_at,
        }
        finish_write(store, conn, ctx, payload)
        return payload
