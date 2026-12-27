"""Deterministic local Layer 3 sleep replanning (``POST /api/v1/schedule/replan``).

No LLM is invoked.  The solver runs on the fast numeric kernel inside one
SQLite transaction with input_revision + idempotency.  Writes are strictly
limited to complete movable Flexible planned Sleep Blocks contained in the
explicit authorized half-open write window(s); Fixed blocks, boundary-
straddling blocks and out-of-window data stay byte-identical.  Failure rolls
back with zero writes and preserves pending-replan segments.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import uuid
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.contracts.time import dt, stamp
from app.domain.timeline.models import ScheduleEvent
from app.domain.timeline.store import _iso_z
from app.planner.intrusion import (
    FORBIDDEN_INTRUSION_STATUSES,
    project_flexible_commitments,
)
from app.planner.tools import PlannerToolSession
from app.services.schedule_edits import (
    is_sleep_block_fixed,
    list_planned_sleep_blocks,
    sleep_block_public_dict,
)
from app.services.schedule_snapshot import (
    ScheduleApiError,
    build_timeline_context,
    commitment_from_row,
    effective_event_rows,
    is_commitment_row_data,
    parse_utc_instant,
    planned_sleep_block_from_row,
    sleep_row_span,
)
from app.services.write_state import (
    begin_write,
    clear_pending_segments_in_windows,
    finish_write,
    get_pending_segments,
    pending_replan_summary,
)

__all__ = ['replan_schedule']

_DEFAULT_MAX_EVALUATIONS = 48
_DEFAULT_REFINE_EVALUATIONS = 6


def _payload(row: Mapping[str, Any]) -> Dict[str, Any]:
    raw = row.get('payload')
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
            return loaded if isinstance(loaded, dict) else {}
        except ValueError:
            return {}
    return {}


def _local_text(instant: datetime, timezone_name: str) -> str:
    try:
        zone = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError):
        zone = ZoneInfo('UTC')
    return instant.astimezone(zone).replace(tzinfo=None).isoformat()


def _parse_instant(value: Any, label: str) -> datetime:
    if value is None:
        raise ScheduleApiError(400, 'invalid_write_window',
                               f'{label} is required')
    try:
        return parse_utc_instant(value, 'UTC')
    except ScheduleApiError as exc:
        raise ScheduleApiError(
            400, 'invalid_write_window',
            f'{label} is not a valid ISO-8601 instant: {value!r}') from exc


def _window_from_item(item: Any, index: int) -> Tuple[datetime, datetime]:
    if isinstance(item, Mapping):
        start = item.get('window_start_utc', item.get('start_utc',
                                                       item.get('start')))
        end = item.get('window_end_utc', item.get('end_utc',
                                                   item.get('end')))
    elif isinstance(item, (list, tuple)) and len(item) == 2:
        start, end = item
    else:
        raise ScheduleApiError(400, 'invalid_write_window',
                               f'write window {index} has an invalid shape')
    return (_parse_instant(start, f'windows[{index}].window_start_utc'),
            _parse_instant(end, f'windows[{index}].window_end_utc'))


def _parse_windows(window_start_utc: Any, window_end_utc: Any,
                   windows: Any, write_windows: Any
                   ) -> List[Tuple[datetime, datetime]]:
    raw: List[Any] = []
    if windows is not None:
        if not isinstance(windows, (list, tuple)):
            raise ScheduleApiError(400, 'invalid_write_window',
                                   'windows must be a list')
        raw.extend(windows)
    if write_windows is not None:
        if not isinstance(write_windows, (list, tuple)):
            raise ScheduleApiError(400, 'invalid_write_window',
                                   'write_windows must be a list')
        raw.extend(write_windows)
    if window_start_utc is not None or window_end_utc is not None:
        raw.append({'window_start_utc': window_start_utc,
                    'window_end_utc': window_end_utc})
    if not raw:
        raise ScheduleApiError(
            400, 'invalid_write_window',
            'an explicit [window_start_utc, window_end_utc) write window is required')
    parsed: List[Tuple[datetime, datetime]] = []
    for index, item in enumerate(raw):
        start, end = _window_from_item(item, index)
        if end <= start:
            raise ScheduleApiError(
                400, 'invalid_write_window',
                'window_end_utc must be strictly after window_start_utc')
        hours = (end - start).total_seconds() / 3600.0
        if hours > 24.0 * 30:
            raise ScheduleApiError(
                400, 'invalid_write_window',
                'authorized write window must not exceed 720 hours')
        parsed.append((start, end))
    parsed.sort(key=lambda pair: (pair[0], pair[1]))
    merged: List[Tuple[datetime, datetime]] = []
    for start, end in parsed:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _validate_positive_int(value: Any, label: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ScheduleApiError(400, 'invalid_replan_params',
                               f'{label} must be a positive integer')
    return int(value)


def _derived_max_blocks(window_hours: float) -> int:
    return max(8, int(math.ceil(window_hours / 3.0)))


def _planned_records(store, user_id: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for row in effective_event_rows(store, user_id):
        if row.get('track') != 'sleep':
            continue
        if str(row.get('realization') or 'planned') != 'planned':
            continue
        span = sleep_row_span(row)
        if span is None:
            continue
        payload = _payload(row)
        block = planned_sleep_block_from_row(row) or {}
        block_id = str(payload.get('block_id')
                       or f"timeline-sleep-{row['event_id']}")
        records.append({
            'origin': 'existing',
            'event_id': str(row['event_id']),
            'row': row,
            'payload': payload,
            'block_id': block_id,
            'start': span[0],
            'end': span[1],
            'role': str(block.get('role') or payload.get('role') or 'main'),
            'timezone': str(row.get('timezone') or 'UTC'),
            'fixed': is_sleep_block_fixed(row, payload),
        })
    records.sort(key=lambda item: (item['start'], item['end'],
                                   item['block_id']))
    return records


def _active_flexible_commitments(store, user_id: str) -> List[Dict[str, Any]]:
    commitments: List[Dict[str, Any]] = []
    for row in effective_event_rows(store, user_id):
        if row.get('track') != 'schedule':
            continue
        payload = _payload(row)
        if not is_commitment_row_data(row, payload):
            continue
        record = commitment_from_row(row)
        if record is None or record.get('timing') != 'flexible':
            continue
        commitments.append({
            'id': record['id'],
            'title': record['title'],
            'timing': 'flexible',
            'start_utc': record['start_utc'],
            'end_utc': record['end_utc'],
        })
    commitments.sort(key=lambda item: (item['start_utc'], item['id']))
    return commitments


def _projection_sleep_blocks(records: Sequence[Mapping[str, Any]]
                             ) -> List[Dict[str, Any]]:
    return [
        {
            'block_id': item['block_id'],
            'start_utc': stamp(item['start']),
            'end_utc': stamp(item['end']),
            'role': item.get('role', 'main'),
        }
        for item in records
    ]


def _projection_statuses(commitments: Sequence[Mapping[str, Any]],
                         records: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    if not commitments:
        return {}
    earliest = min(
        [dt(item['start_utc']) for item in commitments]
        + [item['start'] for item in records]
        or [datetime(2000, 1, 1, tzinfo=timezone.utc)])
    projections = project_flexible_commitments(
        list(commitments), _projection_sleep_blocks(records), t0=earliest)
    return {item['id']: item['intrusion_status'] for item in projections}


def _infeasible(store, user_id: str, *, base_revision: int,
                windows: List[Tuple[datetime, datetime]],
                reason_code: str, message: str,
                extra: Optional[Dict[str, Any]] = None
                ) -> ScheduleApiError:
    pending = get_pending_segments(store, user_id)
    planned = list_planned_sleep_blocks(store, user_id)
    unchanged_ids = [item['block_id'] for item in planned]
    detail = {
        'status': 'infeasible',
        'failure_classification': 'infeasible',
        'reason_code': reason_code,
        'ok': False,
        'applied': False,
        'written': False,
        'base_revision': base_revision,
        'input_revision': store.get_input_revision(user_id),
        'windows': [
            {'window_start_utc': stamp(start), 'window_end_utc': stamp(end)}
            for start, end in windows
        ],
        'changed_sleep_ids': [],
        'unchanged_sleep_ids': unchanged_ids,
        'removed_sleep_ids': [],
        'pending_replan_segments': pending,
        'pending_replan': pending_replan_summary(pending),
    }
    if extra:
        detail.update(extra)
    return ScheduleApiError(409, 'replan_infeasible', message, **detail)


def replan_schedule(store, *, user_id: str, input_revision: Any,
                    idempotency_key: Any,
                    window_start_utc: Any = None,
                    window_end_utc: Any = None,
                    windows: Any = None,
                    write_windows: Any = None,
                    max_evaluations: Any = None,
                    refine_evaluations: Any = None,
                    max_blocks: Any = None) -> Dict[str, Any]:
    if not isinstance(user_id, str) or not user_id.strip():
        raise ScheduleApiError(400, 'invalid_user', 'user_id is required')
    authorized = _parse_windows(window_start_utc, window_end_utc,
                                windows, write_windows)
    eval_budget = _validate_positive_int(
        max_evaluations, 'max_evaluations', _DEFAULT_MAX_EVALUATIONS)
    refine_budget = _validate_positive_int(
        refine_evaluations, 'refine_evaluations', _DEFAULT_REFINE_EVALUATIONS)
    requested_max_blocks = (None if max_blocks is None else
                            _validate_positive_int(max_blocks, 'max_blocks', 8))
    fingerprint_payload = {
        'user_id': user_id,
        'windows': [
            {'window_start_utc': stamp(start), 'window_end_utc': stamp(end)}
            for start, end in authorized
        ],
        'max_evaluations': eval_budget,
        'refine_evaluations': refine_budget,
        'max_blocks': requested_max_blocks,
        'input_revision': input_revision,
    }
    scope = 'POST /api/v1/schedule/replan'
    with store.transaction() as conn:
        ctx = begin_write(
            store, user_id=user_id, scope=scope,
            idempotency_key=idempotency_key,
            input_revision=input_revision,
            fingerprint_payload=fingerprint_payload)
        if ctx.replay is not None:
            return ctx.replay

        profile = build_timeline_context(
            store, user_id, reference_time_utc=stamp(authorized[0][0]),
            horizon_hours=1.0)['profile']
        timezone_name = str(profile.get('home_timezone') or 'UTC')
        original_records = _planned_records(store, user_id)
        current_records: List[Dict[str, Any]] = list(original_records)
        commitments = _active_flexible_commitments(store, user_id)
        before_statuses = _projection_statuses(commitments, original_records)

        window_stats: List[Dict[str, Any]] = []
        max_blocks_used = 0
        total_evaluations = 0
        total_gate_passing = 0
        for window_index, (win_start, win_end) in enumerate(authorized):
            hours = (win_end - win_start).total_seconds() / 3600.0
            derived = (requested_max_blocks if requested_max_blocks is not None
                       else _derived_max_blocks(hours))
            max_blocks_used = max(max_blocks_used, derived)
            movable = [
                rec for rec in current_records
                if not rec['fixed']
                and rec['start'] >= win_start
                and rec['end'] <= win_end
            ]
            movable_ids = {id(rec) for rec in movable}
            protected_overlaps: List[Tuple[Dict[str, Any],
                                           datetime, datetime]] = []
            for rec in current_records:
                if id(rec) in movable_ids:
                    continue
                if rec['end'] <= win_start or rec['start'] >= win_end:
                    continue
                clip_start = max(rec['start'], win_start)
                clip_end = min(rec['end'], win_end)
                if clip_end > clip_start:
                    protected_overlaps.append((rec, clip_start, clip_end))
            seed_blocks: List[Dict[str, Any]] = []
            for rec in movable:
                seed_blocks.append({
                    'block_id': rec['block_id'],
                    'start_utc': stamp(rec['start']),
                    'end_utc': stamp(rec['end']),
                    'role': rec.get('role', 'main'),
                })
            protected_descriptors: List[Tuple[Any, Any, str]] = []
            for rec, clip_start, clip_end in protected_overlaps:
                seed_blocks.append({
                    'block_id': rec['block_id'],
                    'start_utc': stamp(clip_start),
                    'end_utc': stamp(clip_end),
                    'role': rec.get('role', 'main'),
                })
                protected_descriptors.append(
                    (clip_start, clip_end, str(rec.get('role', 'main'))))
            seed_blocks.sort(key=lambda item: (item['start_utc'],
                                               item['end_utc'],
                                               str(item.get('block_id'))))
            pinned_ids = [rec['block_id']
                          for rec, _, _ in protected_overlaps]

            try:
                timeline_context = build_timeline_context(
                    store, user_id, reference_time_utc=stamp(win_start),
                    horizon_hours=hours)
                session = PlannerToolSession(
                    timeline_context['snapshot'],
                    reference_time_utc=stamp(win_start),
                    horizon_hours=hours,
                    timezone_name=timezone_name,
                )
                if seed_blocks:
                    draft_result = session.modify_sleep({
                        'blocks': seed_blocks,
                        'pinned_block_ids': pinned_ids,
                        'seed_id': f'replan-window-{window_index}',
                    })
                    if not draft_result.get('ok'):
                        raise ValueError(
                            str(draft_result.get('error')
                                or 'invalid replan sleep draft'))
                search_result = session.search({
                    'max_evaluations': eval_budget,
                    'refine_evaluations': refine_budget,
                    'max_blocks': derived,
                })
            except ScheduleApiError:
                raise
            except Exception as exc:
                raise _infeasible(
                    store, user_id, base_revision=ctx.current_revision,
                    windows=authorized, reason_code='solver_error',
                    message=f'deterministic local solver failed: {exc}'
                ) from exc
            if not isinstance(search_result, Mapping) \
                    or search_result.get('ok') is not True \
                    or not isinstance(search_result.get('main'), Mapping):
                reason_code = 'no_feasible_plan'
                if isinstance(search_result, Mapping):
                    reason_code = str(
                        search_result.get('status')
                        or search_result.get('code')
                        or reason_code)
                raise _infeasible(
                    store, user_id, base_revision=ctx.current_revision,
                    windows=authorized, reason_code=reason_code,
                    message='no feasible deterministic sleep plan exists inside '
                            'the authorized write window')
            candidate_blocks = list(
                search_result['main'].get('blocks') or [])
            if not candidate_blocks:
                raise _infeasible(
                    store, user_id, base_revision=ctx.current_revision,
                    windows=authorized, reason_code='empty_plan',
                    message='solver returned no sleep blocks for the window')
            total_evaluations += int(search_result.get('evaluations') or 0)
            total_gate_passing += int(
                search_result.get('gate_passing_evaluations') or 0)
            window_stats.append({
                'window_start_utc': stamp(win_start),
                'window_end_utc': stamp(win_end),
                'window_hours': hours,
                'max_blocks': derived,
                'evaluations': int(search_result.get('evaluations') or 0),
                'gate_passing_evaluations': int(
                    search_result.get('gate_passing_evaluations') or 0),
            })

            remaining_protected = list(protected_descriptors)
            matched_movable: Dict[int, Dict[str, Any]] = {}
            new_records: List[Dict[str, Any]] = []
            unused_movable = list(movable)
            for raw_block in candidate_blocks:
                try:
                    b_start = dt(str(raw_block['start_utc']))
                    b_end = dt(str(raw_block['end_utc']))
                except Exception as exc:
                    raise _infeasible(
                        store, user_id, base_revision=ctx.current_revision,
                        windows=authorized, reason_code='invalid_candidate',
                        message='solver produced an invalid sleep block'
                    ) from exc
                if b_end <= b_start or b_start < win_start or b_end > win_end:
                    raise _infeasible(
                        store, user_id, base_revision=ctx.current_revision,
                        windows=authorized,
                        reason_code='write_window_violation',
                        message='solver candidate violated the authorized write window')
                role = str(raw_block.get('role') or 'main')
                protected_match_index = None
                for index, (p_start, p_end, p_role) in enumerate(
                        remaining_protected):
                    if p_start == b_start and p_end == b_end and p_role == role:
                        protected_match_index = index
                        break
                if protected_match_index is not None:
                    remaining_protected.pop(protected_match_index)
                    continue
                old_match = None
                for rec in unused_movable:
                    if (rec['start'] == b_start and rec['end'] == b_end
                            and rec.get('role') == role
                            and id(rec) not in matched_movable):
                        old_match = rec
                        break
                if old_match is not None:
                    matched_movable[id(old_match)] = old_match
                    continue
                event_id = str(uuid.uuid4())
                new_records.append({
                    'origin': 'new',
                    'event_id': event_id,
                    'row': None,
                    'payload': {},
                    'block_id': 'sleep-' + event_id[:12],
                    'start': b_start,
                    'end': b_end,
                    'role': role,
                    'timezone': timezone_name,
                    'fixed': False,
                })
            if remaining_protected:
                raise _infeasible(
                    store, user_id, base_revision=ctx.current_revision,
                    windows=authorized, reason_code='protected_block_dropped',
                    message='solver candidate dropped a protected sleep block')
            next_records: List[Dict[str, Any]] = [
                rec for rec in current_records if id(rec) not in movable_ids
            ]
            next_records.extend(matched_movable.values())
            next_records.extend(new_records)
            next_records.sort(key=lambda item: (item['start'], item['end'],
                                                item['block_id']))
            current_records = next_records

        # Final flexible-commitment intrusion projection validation.
        after_statuses = _projection_statuses(commitments, current_records)
        forbidden: List[Dict[str, Any]] = []
        for commitment in commitments:
            cid = commitment['id']
            c_start = dt(commitment['start_utc'])
            c_end = dt(commitment['end_utc'])
            touches_window = any(
                c_start < win_end and c_end > win_start
                for win_start, win_end in authorized)
            changed_projection = before_statuses.get(cid) != after_statuses.get(cid)
            status = after_statuses.get(cid, 'intact')
            if (touches_window or changed_projection) \
                    and status in FORBIDDEN_INTRUSION_STATUSES:
                forbidden.append({
                    'commitment_id': cid,
                    'intrusion_status': status,
                    'original_start_utc': commitment['start_utc'],
                    'original_end_utc': commitment['end_utc'],
                })
        if forbidden:
            raise _infeasible(
                store, user_id, base_revision=ctx.current_revision,
                windows=authorized, reason_code='forbidden_commitment_projection',
                message='candidate sleep plan would mid-split or fully cover '
                        'an affected Flexible Commitment',
                extra={'forbidden_projections': forbidden})

        final_ids = {rec['event_id'] for rec in current_records}
        kept_existing = [rec for rec in current_records
                         if rec['origin'] == 'existing']
        new_records = [rec for rec in current_records
                       if rec['origin'] == 'new']
        # Original records absent from the final effective plan were removed.
        removed_records = [rec for rec in original_records
                           if rec['event_id'] not in final_ids]

        now = datetime.now(timezone.utc).replace(microsecond=0)
        now_iso = _iso_z(now)
        impacted_times: List[str] = []
        for rec in removed_records:
            conn.execute(
                """UPDATE events
                   SET retracted=1, retracted_at=?, retracted_reason=?,
                       updated_at=?
                   WHERE event_id=?""",
                (now_iso, 'replanned sleep replacement', now_iso,
                 rec['event_id']))
            row = rec['row'] or {}
            impacted_times.append(str(row.get('local_time')
                                      or _iso_z(dt(row['occurred_at_utc']))))
        for rec in new_records:
            local_start = _local_text(rec['start'], timezone_name)
            local_end = _local_text(rec['end'], timezone_name)
            payload = {
                'sleep_start': local_start,
                'sleep_end': local_end,
                'role': rec.get('role', 'main'),
                'block_id': rec['block_id'],
                'pinned': False,
                'timing': 'flexible',
                'locked': False,
            }
            event = ScheduleEvent(
                event_id=rec['event_id'],
                track='sleep',
                user_id=user_id,
                dedupe_key=f'replan-sleep:{rec["event_id"]}',
                occurred_at_utc=rec['start'],
                local_time=local_start,
                timezone=timezone_name,
                source='replan',
                status='planned',
                title='sleep',
                payload=payload,
                confirmation='accepted',
                realization='planned',
                created_at=now,
                updated_at=now,
            )
            store.insert(event, bump_revision=False)
            impacted_times.append(local_start)

        clear_pending_segments_in_windows(store, conn, user_id, authorized)
        local_day = _local_text(authorized[0][0], timezone_name)[:10]
        store._bump_input_revision(
            user_id, local_day, origin='input',
            affected_at_utc=stamp(authorized[0][0]))
        new_revision = store.get_input_revision(user_id)
        pending_after = get_pending_segments(store, user_id)
        final_public = list_planned_sleep_blocks(store, user_id)
        changed_ids = sorted(rec['block_id'] for rec in new_records)
        unchanged_ids = sorted(rec['block_id'] for rec in kept_existing)
        removed_ids = sorted(rec['block_id'] for rec in removed_records)
        public_by_id = {item['block_id']: item for item in final_public}
        payload = {
            'ok': True,
            'status': 'replanned',
            'user_id': user_id,
            'base_revision': ctx.current_revision,
            'previous_input_revision': ctx.current_revision,
            'input_revision': new_revision,
            'applied': True,
            'written': True,
            'windows': [
                {'window_start_utc': stamp(start),
                 'window_end_utc': stamp(end)}
                for start, end in authorized
            ],
            'max_blocks': max_blocks_used,
            'changed_sleep_ids': changed_ids,
            'unchanged_sleep_ids': unchanged_ids,
            'removed_sleep_ids': removed_ids,
            'changed_sleep_blocks': [
                public_by_id[item] for item in changed_ids
                if item in public_by_id
            ],
            'unchanged_sleep_blocks': [
                public_by_id[item] for item in unchanged_ids
                if item in public_by_id
            ],
            'sleep_blocks': final_public,
            'pending_replan_segments': pending_after,
            'pending_replan': pending_replan_summary(pending_after),
            'has_pending_replan': bool(pending_after),
            'solver': {
                'deterministic': True,
                'llm_used': False,
                'evaluations': total_evaluations,
                'gate_passing_evaluations': total_gate_passing,
                'windows': window_stats,
            },
        }
        finish_write(store, conn, ctx, payload)
        return payload
