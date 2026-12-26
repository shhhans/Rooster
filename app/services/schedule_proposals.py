"""In-memory cross-track proposal store and atomic acceptance workflow.

``POST /api/v1/schedule/propose`` stages Commitment and Sleep Plan changes in
a process-local proposal store with zero SQLite writes.  Accepting a pending
proposal re-validates the base input revision and all final hard conflicts in
one ``EventStore.transaction()`` before persisting anything.  Public payloads
are sanitized so internal Waking Landscape fields never cross the HTTP
boundary.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import re
import threading
import uuid
import weakref
from typing import Any, Dict, List, Mapping, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.contracts.time import dt, stamp
from app.domain.timeline.models import ScheduleEvent
from app.domain.timeline.store import _iso_z
from app.evaluation.constants import DUTY_EVENT_KINDS
from app.planner.agent import (
    DEFAULT_MAX_STEPS,
    SchedulingAgent,
    build_default_provider,
)
from app.planner.tools import PlannerToolSession
from app.services.schedule_snapshot import (
    ScheduleApiError,
    build_timeline_context,
    commitment_from_row,
    effective_event_rows,
    is_commitment_row_data,
    parse_utc_instant,
    schedule_span_from_row,
    sleep_row_span,
)

__all__ = [
    'ProposalRecord',
    'ProposalStore',
    'get_default_proposal_store',
    'reset_all_proposal_stores',
    'sanitize_public',
    'create_proposal',
    'accept_proposal',
    'reject_proposal',
]

_US_PER_MINUTE = 60_000_000
_FORBIDDEN_KEY_PARTS = (
    'landscape', 'waking_landscape', 'pulls', 'tau_hours', 'target_pct',
    'linked_pull', 'pull_id', 'terrain',
)
_FORBIDDEN_TEXT_REPLACEMENTS = (
    ('waking_landscape', 'schedule'),
    ('landscape', 'schedule'),
    ('tau_hours', 'duration'),
    ('pulls', 'items'),
    ('target_pct', 'importance'),
)


def _sanitize_string(text: str) -> str:
    result = text
    for needle, replacement in _FORBIDDEN_TEXT_REPLACEMENTS:
        if needle in result.lower():
            result = re.sub(re.escape(needle), replacement, result, flags=re.IGNORECASE)
    return result


def sanitize_public(value: Any) -> Any:
    """Recursively remove internal landscape fields before HTTP output."""
    if isinstance(value, Mapping):
        cleaned: Dict[str, Any] = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if any(part in lowered for part in _FORBIDDEN_KEY_PARTS):
                continue
            cleaned[str(key)] = sanitize_public(item)
        return cleaned
    if isinstance(value, list):
        return [sanitize_public(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_public(item) for item in value]
    if isinstance(value, str):
        return _sanitize_string(value)
    return value


@dataclass
class ProposalRecord:
    proposal_id: str
    user_id: str
    base_revision: int
    status: str
    created_at: str
    public_payload: Dict[str, Any]
    internal: Dict[str, Any] = field(default_factory=dict)
    decided_at: Optional[str] = None
    accepted_payload: Optional[Dict[str, Any]] = None


class ProposalStore:
    """Thread-safe in-memory store keyed by opaque ``proposal_id``."""

    def __init__(self) -> None:
        self._records: Dict[str, ProposalRecord] = {}
        self._lock = threading.RLock()
        _ALL_STORES.add(self)

    def put(self, record: ProposalRecord) -> ProposalRecord:
        with self._lock:
            self._records[record.proposal_id] = record
        return record

    def get(self, proposal_id: str) -> Optional[ProposalRecord]:
        with self._lock:
            return self._records.get(proposal_id)

    def mark_status(self, proposal_id: str, status: str,
                    *, accepted_payload: Optional[Dict[str, Any]] = None
                    ) -> Optional[ProposalRecord]:
        with self._lock:
            record = self._records.get(proposal_id)
            if record is None:
                return None
            record.status = status
            record.decided_at = _iso_z(datetime.now(timezone.utc))
            if accepted_payload is not None:
                record.accepted_payload = accepted_payload
            return record

    def clear(self) -> None:
        with self._lock:
            self._records.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)


_ALL_STORES: 'weakref.WeakSet[ProposalStore]' = weakref.WeakSet()
_DEFAULT_STORE = ProposalStore()
_ALL_STORES.add(_DEFAULT_STORE)


def get_default_proposal_store() -> ProposalStore:
    return _DEFAULT_STORE


def reset_all_proposal_stores() -> None:
    """Clear every live in-memory proposal store (test isolation hook)."""
    for store in list(_ALL_STORES):
        store.clear()
    _DEFAULT_STORE.clear()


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
    blocks.sort(key=lambda item: (item['start_utc'], item['end_utc']))
    return blocks


def _public_sleep_block(block: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        'block_id': block.get('block_id'),
        'start_utc': block.get('start_utc'),
        'end_utc': block.get('end_utc'),
        'role': block.get('role', 'main'),
        'pinned': bool(block.get('pinned', False)),
        'duration_minutes': block.get('duration_minutes'),
    }


def _sleep_diff(original: List[Dict[str, Any]],
                final: List[Dict[str, Any]]) -> Dict[str, Any]:
    def signature(block: Mapping[str, Any]) -> Tuple[str, str, str]:
        return (str(block.get('start_utc')), str(block.get('end_utc')),
                str(block.get('role', 'main')))

    original_sigs: Dict[Tuple[str, str, str], int] = {}
    for block in original:
        key = signature(block)
        original_sigs[key] = original_sigs.get(key, 0) + 1
    final_sigs: Dict[Tuple[str, str, str], int] = {}
    for block in final:
        key = signature(block)
        final_sigs[key] = final_sigs.get(key, 0) + 1
    added = []
    for block in final:
        key = signature(block)
        if final_sigs.get(key, 0) > original_sigs.get(key, 0):
            added.append(block)
            final_sigs[key] -= 1
    remaining_original: Dict[Tuple[str, str, str], int] = dict(original_sigs)
    removed = []
    for block in final:
        key = signature(block)
        if remaining_original.get(key, 0) > 0:
            remaining_original[key] -= 1
    for block in original:
        key = signature(block)
        if remaining_original.get(key, 0) > 0:
            removed.append(block)
            remaining_original[key] -= 1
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
        if signature(old) != signature(block):
            changed.append({
                'block_id': block_id,
                'before': _public_sleep_block(old),
                'after': _public_sleep_block(block),
            })
    added_public = [_public_sleep_block(block) for block in added]
    removed_public = [_public_sleep_block(block) for block in removed]
    has_changes = bool(added_public or removed_public or changed
                       or len(original) != len(final))
    return {
        'added': added_public,
        'removed': removed_public,
        'changed': changed,
        'has_changes': has_changes,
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


def create_proposal(store, proposal_store: ProposalStore, *,
                    user_id: str,
                    message: str,
                    reference_time_utc: Any = None,
                    horizon_hours: Optional[float] = None,
                    context: Any = None,
                    memory: Any = None,
                    provider: Any = None,
                    max_steps: int = DEFAULT_MAX_STEPS) -> Dict[str, Any]:
    """Stage one cross-track proposal in memory (zero SQLite writes)."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ScheduleApiError(400, 'invalid_user', 'user_id is required')
    if not isinstance(message, str) or not message.strip():
        raise ScheduleApiError(400, 'invalid_message', 'message is required')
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

    # Ensure newly created commitment identifiers never collide with an
    # existing global event primary key.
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
    final_sleep_public = [_public_sleep_block(block) for block in final_sleep_blocks]
    sleep_changes = _sleep_diff(original_sleep_blocks, final_sleep_public)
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
    proposal_id = uuid.uuid4().hex
    created_at = _iso_z(datetime.now(timezone.utc))
    assistant_message = agent_result.content or (
        'The schedule proposal is ready for your review.')
    has_changes = bool(commitment_diffs or sleep_changes['has_changes'])
    public_payload = {
        'proposal_id': proposal_id,
        'status': 'pending',
        'user_id': user_id,
        'base_revision': timeline_context['base_revision'],
        'reference_time_utc': timeline_context['reference_time_utc'],
        'horizon_hours': timeline_context['horizon_hours'],
        'assistant_message': assistant_message,
        'reply': assistant_message,
        'message': assistant_message,
        'commitments': deepcopy(commitment_diffs),
        'commitment_changes': deepcopy(commitment_diffs),
        'commitment_diffs': deepcopy(commitment_diffs),
        'sleep_plan': deepcopy(sleep_plan_public),
        'sleep_plan_diff': deepcopy(sleep_plan_public),
        'sleep_blocks': deepcopy(final_sleep_public),
        'sleep_plan_blocks': deepcopy(final_sleep_public),
        'sleep_changes': deepcopy(sleep_changes),
        'changes': {
            'commitments': deepcopy(commitment_diffs),
            'sleep_plan': deepcopy(sleep_plan_public),
        },
        'objective_metrics': deepcopy(metrics),
        'objective_metrics_summary': deepcopy(metrics),
        'metrics': deepcopy(metrics),
        'has_changes': has_changes,
        'agent_steps': agent_result.steps,
        'tools_used': [trace['tool'] for trace in agent_result.tool_trace],
        'created_at': created_at,
    }
    internal = {
        'base_revision': timeline_context['base_revision'],
        'reference_time_utc': timeline_context['reference_time_utc'],
        'horizon_hours': timeline_context['horizon_hours'],
        'timezone': timeline_context['timezone'],
        'original_commitment_ids': original_commitment_ids,
        'final_commitments': final_commitments_internal,
        'commitment_changes': commitment_changes_internal,
        'final_sleep_blocks': final_sleep_blocks,
        'original_planned_sleep_event_ids': list(
            timeline_context['planned_sleep_event_ids']),
        'original_planned_sleep_blocks': original_sleep_blocks,
        'sleep_changes': sleep_changes,
        'sleep_changed': bool(sleep_changes['has_changes']),
        'assistant_message': assistant_message,
        'objective_metrics': metrics,
        'tool_trace': [
            {'step': trace['step'], 'tool': trace['tool'], 'ok': trace['ok']}
            for trace in agent_result.tool_trace
        ],
    }
    record = ProposalRecord(
        proposal_id=proposal_id,
        user_id=user_id,
        base_revision=timeline_context['base_revision'],
        status='pending',
        created_at=created_at,
        public_payload=public_payload,
        internal=internal,
    )
    proposal_store.put(record)
    return sanitize_public(public_payload)


def _overlap(a_start: datetime, a_end: datetime, b_start: datetime,
             b_end: datetime) -> Optional[Tuple[datetime, datetime]]:
    start = max(a_start, b_start)
    end = min(a_end, b_end)
    if start < end:
        return start, end
    return None


def _conflict_payload(overlap: Tuple[datetime, datetime], **fields: Any) -> Dict[str, Any]:
    payload = {
        **fields,
        'overlap_start_utc': stamp(overlap[0]),
        'overlap_end_utc': stamp(overlap[1]),
        'overlap_minutes': (overlap[1] - overlap[0]).total_seconds() / 60.0,
    }
    return payload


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


def accept_proposal(store, proposal_store: ProposalStore, proposal_id: str, *,
                    lock_flexible_on_accept: bool = False) -> Dict[str, Any]:
    """Atomically accept a pending proposal if revision and conflicts pass."""
    record = proposal_store.get(proposal_id)
    if record is None:
        raise ScheduleApiError(404, 'proposal_not_found',
                               f'proposal {proposal_id!r} was not found')
    if record.status != 'pending':
        raise ScheduleApiError(
            409, 'proposal_not_pending',
            f'proposal is {record.status!r}, not pending',
            proposal_id=proposal_id, status=record.status)
    internal = record.internal
    user_id = record.user_id
    now = datetime.now(timezone.utc).replace(microsecond=0)
    now_iso = _iso_z(now)

    with store.transaction() as conn:
        current_revision = store.get_input_revision(user_id)
        if current_revision != record.base_revision:
            raise ScheduleApiError(
                409, 'stale_proposal',
                'timeline changed after the proposal was created',
                proposal_id=proposal_id,
                base_revision=record.base_revision,
                current_revision=current_revision,
                written=False)
        rows = effective_event_rows(store, user_id)
        final_commitments = []
        for item in internal.get('final_commitments', []):
            timing = item.get('timing')
            if lock_flexible_on_accept and timing == 'flexible':
                timing = 'fixed'
            final_commitments.append({
                **item,
                'timing': timing,
                'locked': timing == 'fixed',
            })
        final_sleep_blocks = deepcopy(internal.get('final_sleep_blocks', []))
        conflicts = _validate_combined_state(
            rows,
            final_commitments,
            final_sleep_blocks,
            excluded_commitment_ids=set(internal.get('original_commitment_ids', [])),
            excluded_sleep_ids=set(internal.get('original_planned_sleep_event_ids', [])),
        )
        if conflicts:
            raise ScheduleApiError(
                409, 'proposal_conflict',
                'the combined Commitment and Sleep Plan state still has hard conflicts',
                proposal_id=proposal_id,
                conflicts=conflicts,
                conflict_intervals=conflicts,
                conflict_count=len(conflicts),
                written=False)

        final_by_id = {item['id']: item for item in final_commitments}
        changed_commitments = internal.get('commitment_changes', [])
        impacted_times: List[str] = []
        applied_commitments: List[Dict[str, Any]] = []
        for change in changed_commitments:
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
                        (now_iso, 'schedule proposal delete', now_iso, cid))
                    impacted_times.append(existing.local_time
                                          or _iso_z(existing.occurred_at_utc))
                applied_commitments.append({
                    'action': 'delete', 'id': cid, 'commitment_id': cid,
                    'deleted': True,
                })
                continue
            final_item = final_by_id.get(cid) or {
                **change,
                'timing': ('fixed' if lock_flexible_on_accept
                           and change.get('timing') == 'flexible'
                           else change.get('timing')),
            }
            timing = final_item.get('timing') or 'flexible'
            locked = timing == 'fixed'
            start_text = final_item.get('start_utc')
            end_text = final_item.get('end_utc')
            if not start_text or not end_text:
                raise ScheduleApiError(
                    409, 'proposal_conflict',
                    'commitment has no persistable visible window',
                    proposal_id=proposal_id, commitment_id=cid, written=False)
            start_dt = dt(start_text)
            end_dt = dt(end_text)
            if end_dt <= start_dt:
                raise ScheduleApiError(
                    409, 'proposal_conflict',
                    'commitment requires start before end',
                    proposal_id=proposal_id, commitment_id=cid, written=False)
            timezone_name = str(final_item.get('timezone')
                                or internal.get('timezone') or 'UTC')
            local_time = _local_text(start_dt, timezone_name)
            title = str(final_item.get('title') or change.get('title') or 'commitment')
            target_pct = final_item.get('target_pct')
            if target_pct is None:
                target_pct = change.get('target_pct')
            commit_payload = {
                'title': title,
                'timing': timing,
                'locked': locked,
                'target_pct': float(target_pct) if target_pct is not None else 150.0,
                'end_utc': stamp(end_dt),
                'timezone': timezone_name,
                'proposal_id': proposal_id,
            }
            if action == 'create':
                existing = store.get_by_id(cid)
                event_id = cid
                if existing is not None:
                    event_id = str(uuid.uuid4())
                event = ScheduleEvent(
                    event_id=event_id,
                    track='schedule',
                    user_id=user_id,
                    dedupe_key='schedule-proposal-commitment:' + uuid.uuid4().hex,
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
                })
            elif action == 'update':
                existing = store.get_by_id(cid)
                if existing is None:
                    raise ScheduleApiError(
                        409, 'proposal_conflict',
                        f'commitment {cid!r} no longer exists',
                        proposal_id=proposal_id, commitment_id=cid,
                        written=False)
                existing_payload = {}
                if existing.payload:
                    try:
                        loaded = json.loads(existing.payload) if isinstance(
                            existing.payload, str) else dict(existing.payload)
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
                     'commitment', json.dumps(existing_payload, ensure_ascii=False),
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
                })

        if internal.get('sleep_changed'):
            for old_id in internal.get('original_planned_sleep_event_ids', []):
                existing = store.get_by_id(old_id)
                if existing is None or existing.retracted:
                    continue
                conn.execute(
                    """UPDATE events
                       SET retracted=1, retracted_at=?, retracted_reason=?,
                           updated_at=?
                       WHERE event_id=?""",
                    (now_iso, 'replaced by schedule proposal', now_iso, old_id))
                impacted_times.append(existing.local_time
                                      or _iso_z(existing.occurred_at_utc))
            for index, block in enumerate(final_sleep_blocks):
                start_dt = dt(block['start_utc'])
                end_dt = dt(block['end_utc'])
                timezone_name = str(block.get('timezone')
                                    or internal.get('timezone') or 'UTC')
                local_start = _local_text(start_dt, timezone_name)
                local_end = _local_text(end_dt, timezone_name)
                sleep_payload = {
                    'sleep_start': local_start,
                    'sleep_end': local_end,
                    'role': block.get('role', 'main'),
                    'block_id': block.get('block_id'),
                    'pinned': bool(block.get('pinned', False)),
                    'proposal_id': proposal_id,
                }
                event = ScheduleEvent(
                    event_id=str(uuid.uuid4()),
                    track='sleep',
                    user_id=user_id,
                    dedupe_key=f'schedule-proposal-sleep:{proposal_id}:{index}:{uuid.uuid4().hex}',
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
                     else str(internal.get('reference_time_utc') or '')[:10])
        store._bump_input_revision(
            user_id, local_day, origin='input',
            affected_at_utc=(impacted_times[0] if impacted_times else None))
        new_revision = store.get_input_revision(user_id)

        # Refresh persisted sleep block ids from the inserted events for the
        # response without exposing internal fields.
        accepted_sleep = [
            _public_sleep_block(block) for block in final_sleep_blocks
        ]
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
            })
        accepted_payload = {
            'proposal_id': proposal_id,
            'status': 'accepted',
            'user_id': user_id,
            'base_revision': record.base_revision,
            'input_revision': new_revision,
            'lock_flexible_on_accept': bool(lock_flexible_on_accept),
            'applied': True,
            'commitments': public_changes,
            'commitment_changes': public_changes,
            'sleep_plan': {
                'blocks': accepted_sleep,
                'has_changes': bool(internal.get('sleep_changed')),
            },
            'sleep_blocks': accepted_sleep,
            'objective_metrics': deepcopy(internal.get('objective_metrics', {})),
            'assistant_message': internal.get('assistant_message'),
            'decided_at': now_iso,
        }

    proposal_store.mark_status(proposal_id, 'accepted',
                               accepted_payload=accepted_payload)
    return sanitize_public(accepted_payload)


def reject_proposal(proposal_store: ProposalStore, proposal_id: str) -> Dict[str, Any]:
    record = proposal_store.get(proposal_id)
    if record is None:
        raise ScheduleApiError(404, 'proposal_not_found',
                               f'proposal {proposal_id!r} was not found')
    if record.status != 'pending':
        raise ScheduleApiError(
            409, 'proposal_not_pending',
            f'proposal is {record.status!r}, not pending',
            proposal_id=proposal_id, status=record.status)
    record = proposal_store.mark_status(proposal_id, 'rejected')
    payload = {
        'proposal_id': proposal_id,
        'status': 'rejected',
        'user_id': record.user_id if record is not None else None,
        'applied': False,
        'db_modified': False,
        'discarded': True,
        'decided_at': record.decided_at if record is not None else None,
    }
    return sanitize_public(payload)
