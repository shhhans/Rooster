"""Direct edit, authority, delete and state services for Commitments and
planned Sleep Blocks (Ticket #107 clean contract).

- ``PATCH /api/v1/commitments/{id}`` preserves authority (no auto-lock),
  rejects Duty/Commute/Fixed/planned Sleep overlaps with 409, edits the
  visible window of a cropped Flexible commitment and synchronizes its single
  linked peak.
- Lock / unlock / delete are symmetric for Commitments and Sleep Blocks.
  Lock re-validates hard conflicts; unlock never restores cropped duration;
  delete leaves a clean gap without resurrecting old sleep.
- Every write runs in one SQLite transaction with input_revision optimistic
  concurrency and idempotency; unfix/drag/refuse persist segmented pending
  replan intervals in that same transaction.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from typing import Any, Dict, List, Mapping, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.contracts.time import dt, stamp
from app.domain.timeline.store import _iso_z
from app.evaluation.constants import DUTY_EVENT_KINDS
from app.planner.intrusion import classify_flexible_intrusion, sleep_intervals_us
from app.services.schedule_snapshot import (
    ScheduleApiError,
    commitment_from_row,
    effective_event_rows,
    is_commitment_row_data,
    parse_utc_instant,
    planned_sleep_block_from_row,
    schedule_span_from_row,
    sleep_row_span,
)
from app.services.write_state import (
    begin_write,
    finish_write,
    get_pending_segments,
    pending_replan_summary,
    record_pending_segments,
)

__all__ = [
    'patch_commitment_interval',
    'set_commitment_authority',
    'delete_commitment',
    'lock_sleep_block',
    'unlock_sleep_block',
    'delete_sleep_block',
    'find_effective_commitment',
    'find_effective_sleep_block',
    'find_interval_conflicts',
    'find_sleep_conflicts',
    'find_sleep_block_conflicts',
    'commitment_public_dict',
    'sleep_block_public_dict',
    'get_schedule_state',
    'is_sleep_block_fixed',
    'list_active_commitments',
    'list_planned_sleep_blocks',
]

DEFAULT_LINKED_PEAK_TAU_HOURS = 0.5
DEFAULT_TARGET_PCT = 150.0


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


def _overlap(a_start: datetime, a_end: datetime, b_start: datetime,
             b_end: datetime) -> Optional[Tuple[datetime, datetime]]:
    start = max(a_start, b_start)
    end = min(a_end, b_end)
    if start < end:
        return start, end
    return None


def _local_text(instant: datetime, timezone_name: str) -> str:
    try:
        zone = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError):
        zone = ZoneInfo('UTC')
    return instant.astimezone(zone).replace(tzinfo=None).isoformat()


def _commitment_timing(payload: Mapping[str, Any]) -> str:
    timing = payload.get('timing')
    if timing in ('fixed', 'flexible'):
        return str(timing)
    return 'fixed' if bool(payload.get('locked', True)) else 'flexible'


def _sleep_timing(payload: Mapping[str, Any]) -> str:
    timing = payload.get('timing')
    if timing in ('fixed', 'flexible'):
        return str(timing)
    if bool(payload.get('locked', False)) or bool(payload.get('pinned', False)):
        return 'fixed'
    return 'flexible'


def is_sleep_block_fixed(row: Mapping[str, Any],
                         payload: Optional[Mapping[str, Any]] = None
                         ) -> bool:
    data = payload if payload is not None else _payload(row)
    return _sleep_timing(data) == 'fixed'


def _linked_peak_public(payload: Mapping[str, Any], cid: str,
                        start: datetime, end: datetime) -> Dict[str, Any]:
    raw = payload.get('linked_peak')
    peak_id = f'commitment:{cid}:peak'
    if isinstance(raw, Mapping):
        peak_id = str(raw.get('peak_id') or peak_id)
    return {
        'peak_id': peak_id,
        'start_utc': stamp(start),
        'end_utc': stamp(end),
        'synced': True,
    }


def _sync_linked_peak(payload: Dict[str, Any], cid: str,
                      start: datetime, end: datetime) -> None:
    target = payload.get('target_pct')
    try:
        target_value = (DEFAULT_TARGET_PCT if target is None
                        else float(target))
    except (TypeError, ValueError):
        target_value = DEFAULT_TARGET_PCT
    payload['linked_peak'] = {
        'peak_id': f'commitment:{cid}:peak',
        'pull_id': f'commitment:{cid}:peak',
        'start_utc': stamp(start),
        'end_utc': stamp(end),
        'target_pct': target_value,
        'tau_hours': DEFAULT_LINKED_PEAK_TAU_HOURS,
    }


def commitment_public_dict(row: Mapping[str, Any],
                           payload: Mapping[str, Any]) -> Dict[str, Any]:
    record = commitment_from_row(row) or {}
    span = schedule_span_from_row(row)
    if span is not None:
        start, end = span
    elif record.get('start_utc') and record.get('end_utc'):
        start, end = dt(record['start_utc']), dt(record['end_utc'])
    else:
        start = end = None
    duration = ((end - start).total_seconds() / 60.0
                if start is not None and end is not None else 0.0)
    timing = _commitment_timing(payload)
    cid = str(row['event_id'])
    linked_peak = (_linked_peak_public(payload, cid, start, end)
                   if start is not None and end is not None else None)
    return {
        'id': cid,
        'commitment_id': cid,
        'title': record.get('title') or payload.get('title') or 'commitment',
        'kind': 'commitment',
        'timing': timing,
        'locked': timing == 'fixed',
        'flexible': timing == 'flexible',
        'start_utc': stamp(start) if start is not None else None,
        'end_utc': stamp(end) if end is not None else None,
        'duration_minutes': duration,
        'timezone': record.get('timezone') or row.get('timezone') or 'UTC',
        'linked_peak': linked_peak,
        'linked_peak_id': linked_peak['peak_id'] if linked_peak else None,
    }


def sleep_block_public_dict(row: Mapping[str, Any],
                            payload: Mapping[str, Any]) -> Dict[str, Any]:
    span = sleep_row_span(row)
    if span is None:
        start = end = None
        duration = 0.0
    else:
        start, end = span
        duration = (end - start).total_seconds() / 60.0
    event_id = str(row['event_id'])
    block_id = str(payload.get('block_id') or f'timeline-sleep-{event_id}')
    timing = _sleep_timing(payload)
    return {
        'id': event_id,
        'event_id': event_id,
        'block_id': block_id,
        'track': 'sleep',
        'title': 'sleep',
        'role': payload.get('role', 'main'),
        'timing': timing,
        'locked': timing == 'fixed',
        'flexible': timing == 'flexible',
        'pinned': bool(payload.get('pinned', False)),
        'start_utc': stamp(start) if start else None,
        'end_utc': stamp(end) if end else None,
        'duration_minutes': duration,
        'timezone': row.get('timezone') or 'UTC',
        'realization': str(row.get('realization') or 'planned'),
        'source': row.get('source'),
    }


def find_effective_commitment(store, commitment_id: str
                              ) -> Optional[Dict[str, Any]]:
    """Return the effective commitment row + parsed payload, or None."""
    event = store.get_by_id(commitment_id)
    if event is None or event.track != 'schedule':
        return None
    rows = effective_event_rows(store, event.user_id)
    for row in rows:
        if row['event_id'] != commitment_id:
            continue
        payload = _payload(row)
        if not is_commitment_row_data(row, payload):
            return None
        return {'row': row, 'payload': payload, 'user_id': row['user_id']}
    return None


def _sleep_block_match(row: Mapping[str, Any], payload: Mapping[str, Any],
                       identifier: str) -> bool:
    event_id = str(row['event_id'])
    payload_block_id = payload.get('block_id')
    if identifier == event_id:
        return True
    if payload_block_id is not None and str(payload_block_id) == identifier:
        return True
    return identifier == f'timeline-sleep-{event_id}'


def find_effective_sleep_block(store, block_id: str
                               ) -> Optional[Dict[str, Any]]:
    """Find an effective planned Sleep Block by event_id or payload block_id."""
    direct = store.get_by_id(block_id)
    user_ids: List[str] = []
    if direct is not None and direct.track == 'sleep':
        user_ids.append(direct.user_id)
    with store.lock:
        rows = store.connection.execute(
            """SELECT DISTINCT user_id FROM events
               WHERE track='sleep' AND retracted=0 AND superseded_by IS NULL"""
        ).fetchall()
    for row in rows:
        if row['user_id'] not in user_ids:
            user_ids.append(row['user_id'])
    for user_id in user_ids:
        for row in effective_event_rows(store, user_id):
            if row.get('track') != 'sleep':
                continue
            if str(row.get('realization') or 'planned') != 'planned':
                continue
            payload = _payload(row)
            if _sleep_block_match(row, payload, block_id):
                return {'row': row, 'payload': payload,
                        'user_id': str(row['user_id'])}
    return None


def _conflict_entry(overlap: Tuple[datetime, datetime], **fields: Any
                    ) -> Dict[str, Any]:
    entry = {
        **fields,
        'overlap_start_utc': stamp(overlap[0]),
        'overlap_end_utc': stamp(overlap[1]),
        'overlap_minutes': (overlap[1] - overlap[0]).total_seconds() / 60.0,
    }
    return entry


def _duty_conflict(row: Mapping[str, Any], payload: Mapping[str, Any],
                   start: datetime, end: datetime) -> Optional[Dict[str, Any]]:
    title = str(row.get('title') or '')
    if title not in DUTY_EVENT_KINDS and payload.get('kind') not in DUTY_EVENT_KINDS:
        return None
    span = schedule_span_from_row(row)
    if span is None:
        return None
    overlap = _overlap(start, end, span[0], span[1])
    if overlap is None:
        return None
    kind = title if title in DUTY_EVENT_KINDS else str(payload.get('kind'))
    event_id = str(row['event_id'])
    item = {
        'kind': kind, 'type': kind,
        'id': event_id, 'event_id': event_id,
        'start_utc': stamp(span[0]), 'end_utc': stamp(span[1]),
    }
    if kind == 'flight':
        item['flight_id'] = payload.get('flight_id')
    return _conflict_entry(overlap, **item)


def _fixed_commitment_conflict(row: Mapping[str, Any],
                               payload: Mapping[str, Any],
                               start: datetime, end: datetime
                               ) -> Optional[Dict[str, Any]]:
    if str(row.get('track')) != 'schedule':
        return None
    if not is_commitment_row_data(row, payload):
        return None
    if _commitment_timing(payload) != 'fixed':
        return None
    span = schedule_span_from_row(row)
    if span is None:
        return None
    overlap = _overlap(start, end, span[0], span[1])
    if overlap is None:
        return None
    record = commitment_from_row(row) or {}
    event_id = str(row['event_id'])
    return _conflict_entry(
        overlap, kind='fixed_commitment',
        type='existing_fixed_commitment', timing='fixed',
        id=event_id, commitment_id=event_id,
        title=record.get('title'), start_utc=stamp(span[0]),
        end_utc=stamp(span[1]))


def _planned_sleep_conflict(row: Mapping[str, Any], payload: Mapping[str, Any],
                            start: datetime, end: datetime,
                            *, skip_event_id: Optional[str] = None
                            ) -> Optional[Dict[str, Any]]:
    if str(row.get('track')) != 'sleep':
        return None
    if str(row.get('realization') or 'planned') != 'planned':
        return None
    event_id = str(row['event_id'])
    if skip_event_id is not None and event_id == skip_event_id:
        return None
    span = sleep_row_span(row)
    if span is None:
        return None
    overlap = _overlap(start, end, span[0], span[1])
    if overlap is None:
        return None
    return _conflict_entry(
        overlap, kind='sleep_block', type='sleep_block',
        id=event_id, event_id=event_id,
        block_id=str(payload.get('block_id') or f'timeline-sleep-{event_id}'),
        role=payload.get('role', 'main'),
        start_utc=stamp(span[0]), end_utc=stamp(span[1]))


def find_interval_conflicts(store, user_id: str, start: datetime,
                            end: datetime, *,
                            exclude_commitment_id: Optional[str] = None
                            ) -> List[Dict[str, Any]]:
    """Hard-boundary conflicts for a Commitment interval.

    Rejects overlaps with Duty/Flight/Commute, other Fixed Commitments and
    all active effective planned Sleep Blocks.
    """
    conflicts: List[Dict[str, Any]] = []
    for row in effective_event_rows(store, user_id):
        event_id = str(row['event_id'])
        if exclude_commitment_id is not None and event_id == exclude_commitment_id:
            continue
        payload = _payload(row)
        if row.get('track') == 'schedule':
            duty = _duty_conflict(row, payload, start, end)
            if duty is not None:
                conflicts.append(duty)
                continue
            fixed = _fixed_commitment_conflict(row, payload, start, end)
            if fixed is not None:
                conflicts.append(fixed)
                continue
        elif row.get('track') == 'sleep':
            sleep = _planned_sleep_conflict(row, payload, start, end)
            if sleep is not None:
                conflicts.append(sleep)
    conflicts.sort(key=lambda item: (
        item.get('overlap_start_utc') or '',
        item.get('kind') or '',
        item.get('id') or ''))
    return conflicts


def find_sleep_conflicts(store, user_id: str, start: datetime, end: datetime,
                         *, exclude_sleep_event_id: Optional[str] = None
                         ) -> List[Dict[str, Any]]:
    """Hard conflicts for a planned Sleep Block lock/validation."""
    conflicts: List[Dict[str, Any]] = []
    for row in effective_event_rows(store, user_id):
        payload = _payload(row)
        event_id = str(row['event_id'])
        if row.get('track') == 'schedule':
            duty = _duty_conflict(row, payload, start, end)
            if duty is not None:
                conflicts.append(duty)
                continue
            fixed = _fixed_commitment_conflict(row, payload, start, end)
            if fixed is not None:
                conflicts.append(fixed)
                continue
        elif row.get('track') == 'sleep':
            sleep = _planned_sleep_conflict(
                row, payload, start, end,
                skip_event_id=exclude_sleep_event_id)
            if sleep is not None:
                conflicts.append(sleep)
    conflicts.sort(key=lambda item: (
        item.get('overlap_start_utc') or '',
        item.get('kind') or '',
        item.get('id') or ''))
    return conflicts


def find_sleep_block_conflicts(store, user_id: str, start: datetime,
                               end: datetime, *,
                               exclude_sleep_event_id: Optional[str] = None
                               ) -> List[Dict[str, Any]]:
    return find_sleep_conflicts(
        store, user_id, start, end,
        exclude_sleep_event_id=exclude_sleep_event_id)


def _visible_commitment_bounds(store, user_id: str, row: Mapping[str, Any],
                               payload: Mapping[str, Any]
                               ) -> Tuple[datetime, datetime]:
    span = schedule_span_from_row(row)
    if span is None:
        raise ScheduleApiError(409, 'invalid_interval',
                               'commitment has no valid stored interval')
    if _commitment_timing(payload) != 'flexible':
        return span
    sleep_blocks = []
    for other in effective_event_rows(store, user_id):
        if other.get('track') != 'sleep':
            continue
        if str(other.get('realization') or 'planned') != 'planned':
            continue
        block = planned_sleep_block_from_row(other)
        if block is not None:
            sleep_blocks.append(block)
    if not sleep_blocks:
        return span
    t0 = span[0]
    start_us = 0
    end_us = int((span[1] - span[0]).total_seconds() * 1_000_000)
    intervals = sleep_intervals_us(sleep_blocks, t0=t0)
    classified = classify_flexible_intrusion(start_us, end_us, intervals)
    if classified['intrusion_status'] in ('cropped_left', 'cropped_right'):
        eff_start = classified['effective_start_us']
        eff_end = classified['effective_end_us']
        if eff_start is not None and eff_end is not None:
            return (t0 + timedelta(microseconds=int(eff_start)),
                    t0 + timedelta(microseconds=int(eff_end)))
    return span


def _parse_interval_bound(value: Any, timezone_name: str) -> datetime:
    return parse_utc_instant(value, timezone_name)


def _write_commitment_row(conn, row: Mapping[str, Any],
                          payload: Mapping[str, Any], start: datetime,
                          end: datetime, timezone_name: str,
                          now_iso: str) -> str:
    local_time = _local_text(start, timezone_name)
    payload['end_utc'] = stamp(end)
    payload['timezone'] = timezone_name
    conn.execute(
        """UPDATE events
           SET occurred_at_utc=?, local_time=?, timezone=?, payload=?,
               updated_at=?
           WHERE event_id=?""",
        (stamp(start), local_time, timezone_name,
         json.dumps(payload, ensure_ascii=False), now_iso,
         row['event_id']))
    conn.execute(
        """INSERT INTO event_revisions(event_id, revision, updated_at)
           VALUES (?, 2, ?)
           ON CONFLICT(event_id) DO UPDATE SET
               revision = revision + 1,
               updated_at = excluded.updated_at""",
        (row['event_id'], now_iso))
    return local_time


def _commitment_response(store, row: Mapping[str, Any],
                         payload: Mapping[str, Any], *, input_revision: int,
                         base_revision: int, extra: Optional[Dict[str, Any]] = None
                         ) -> Dict[str, Any]:
    user_id = str(row['user_id'])
    pending = get_pending_segments(store, user_id)
    result = commitment_public_dict(row, payload)
    result.update({
        'input_revision': input_revision,
        'base_revision': base_revision,
        'previous_input_revision': base_revision,
        'applied': True,
        'written': True,
        'pending_replan_segments': pending,
        'pending_replan': pending_replan_summary(pending),
        'replan_required': bool(pending),
    })
    if extra:
        result.update(extra)
    return result


def _sleep_response(store, row: Mapping[str, Any], payload: Mapping[str, Any],
                    *, input_revision: int, base_revision: int,
                    extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    user_id = str(row['user_id'])
    pending = get_pending_segments(store, user_id)
    result = sleep_block_public_dict(row, payload)
    result.update({
        'input_revision': input_revision,
        'base_revision': base_revision,
        'previous_input_revision': base_revision,
        'applied': True,
        'written': True,
        'pending_replan_segments': pending,
        'pending_replan': pending_replan_summary(pending),
        'replan_required': bool(pending),
    })
    if extra:
        result.update(extra)
    return result


def patch_commitment_interval(store, commitment_id: str, *,
                              start_utc: Any = None,
                              end_utc: Any = None,
                              title: Optional[str] = None,
                              target_pct: Any = None,
                              input_revision: Any = None,
                              idempotency_key: Any = None
                              ) -> Dict[str, Any]:
    """Direct drag/resize preserving authority; zero auto-lock."""
    with store.transaction() as conn:
        event = store.get_by_id(commitment_id)
        if event is None or event.track != 'schedule':
            raise ScheduleApiError(404, 'commitment_not_found',
                                   f'commitment {commitment_id!r} not found')
        user_id = event.user_id
        ctx = begin_write(
            store, user_id=user_id,
            scope=f'PATCH /api/v1/commitments/{commitment_id}',
            idempotency_key=idempotency_key,
            input_revision=input_revision,
            fingerprint_payload={
                'commitment_id': commitment_id,
                'start_utc': start_utc, 'end_utc': end_utc,
                'title': title, 'target_pct': target_pct,
                'input_revision': input_revision,
            })
        if ctx.replay is not None:
            return ctx.replay
        found = find_effective_commitment(store, commitment_id)
        if found is None:
            raise ScheduleApiError(404, 'commitment_not_found',
                                   f'commitment {commitment_id!r} not found')
        row = found['row']
        payload = found['payload']
        timezone_name = str(payload.get('timezone') or row.get('timezone')
                            or 'UTC')
        timing = _commitment_timing(payload)
        visible_start, visible_end = _visible_commitment_bounds(
            store, user_id, row, payload)
        new_start = (_parse_interval_bound(start_utc, timezone_name)
                     if start_utc is not None else visible_start)
        new_end = (_parse_interval_bound(end_utc, timezone_name)
                   if end_utc is not None else visible_end)
        if new_end <= new_start:
            raise ScheduleApiError(
                400, 'invalid_interval',
                'end_utc must be strictly after start_utc')
        conflicts = find_interval_conflicts(
            store, user_id, new_start, new_end,
            exclude_commitment_id=commitment_id)
        if conflicts:
            raise ScheduleApiError(
                409, 'commitment_conflict',
                'the edited Commitment overlaps an immovable hard boundary or '
                'active planned sleep block',
                commitment_id=commitment_id,
                conflicts=conflicts,
                conflict_intervals=conflicts,
                conflict_count=len(conflicts),
                written=False)
        if title is not None:
            if not isinstance(title, str) or not title.strip():
                raise ScheduleApiError(400, 'invalid_title',
                                       'title must be a non-empty string')
            payload['title'] = title.strip()
        if target_pct is not None:
            if isinstance(target_pct, bool):
                raise ScheduleApiError(
                    400, 'invalid_target_pct',
                    'target_pct must be finite in [0, 200]')
            try:
                number = float(target_pct)
            except (TypeError, ValueError) as exc:
                raise ScheduleApiError(
                    400, 'invalid_target_pct',
                    'target_pct must be finite in [0, 200]') from exc
            if not (0.0 <= number <= 200.0):
                raise ScheduleApiError(
                    400, 'invalid_target_pct',
                    'target_pct must be finite in [0, 200]')
            payload['target_pct'] = number
        payload['timing'] = timing
        payload['locked'] = timing == 'fixed'
        _sync_linked_peak(payload, commitment_id, new_start, new_end)
        now_iso = _iso_z(datetime.now(timezone.utc))
        local_time = _write_commitment_row(
            conn, row, payload, new_start, new_end, timezone_name, now_iso)
        if (new_start, new_end) != (visible_start, visible_end):
            record_pending_segments(
                store, conn, user_id,
                [(visible_start, visible_end), (new_start, new_end)],
                action='drag', item_id=commitment_id, updated_at=now_iso)
        store._bump_input_revision(
            user_id, local_time, origin='input',
            affected_at_utc=stamp(min(visible_start, new_start)))
        new_revision = store.get_input_revision(user_id)
        updated_row = dict(row)
        updated_row.update({
            'occurred_at_utc': stamp(new_start),
            'local_time': local_time,
            'timezone': timezone_name,
            'payload': json.dumps(payload, ensure_ascii=False),
            'updated_at': now_iso,
        })
        result = _commitment_response(
            store, updated_row, payload,
            input_revision=new_revision, base_revision=ctx.current_revision,
            extra={
                'auto_locked': False,
                'authority_preserved': True,
                'previous_start_utc': stamp(visible_start),
                'previous_end_utc': stamp(visible_end),
                'linked_peak_synced': True,
            })
        finish_write(store, conn, ctx, result)
        return result


def set_commitment_authority(store, commitment_id: str, *,
                             locked: bool,
                             input_revision: Any = None,
                             idempotency_key: Any = None) -> Dict[str, Any]:
    """Lock (flexible->fixed with conflict re-validation) or unlock
    (fixed->flexible without restoring cropped duration)."""
    if not isinstance(locked, bool):
        raise ScheduleApiError(400, 'invalid_authority',
                               'locked must be a boolean')
    action = 'lock' if locked else 'unlock'
    with store.transaction() as conn:
        event = store.get_by_id(commitment_id)
        if event is None or event.track != 'schedule':
            raise ScheduleApiError(404, 'commitment_not_found',
                                   f'commitment {commitment_id!r} not found')
        user_id = event.user_id
        ctx = begin_write(
            store, user_id=user_id,
            scope=f'POST /api/v1/commitments/{commitment_id}/{action}',
            idempotency_key=idempotency_key,
            input_revision=input_revision,
            fingerprint_payload={
                'commitment_id': commitment_id, 'locked': locked,
                'input_revision': input_revision,
            })
        if ctx.replay is not None:
            return ctx.replay
        found = find_effective_commitment(store, commitment_id)
        if found is None:
            raise ScheduleApiError(404, 'commitment_not_found',
                                   f'commitment {commitment_id!r} not found')
        row = found['row']
        payload = found['payload']
        timing = _commitment_timing(payload)
        span = schedule_span_from_row(row)
        if span is None:
            raise ScheduleApiError(409, 'invalid_interval',
                                   'commitment has no valid stored interval')
        start, end = span
        target_timing = 'fixed' if locked else 'flexible'
        if timing == target_timing:
            result = _commitment_response(
                store, row, payload,
                input_revision=ctx.current_revision,
                base_revision=ctx.current_revision,
                extra={
                    'applied': False, 'written': False,
                    'authority': timing,
                    'duration_restored': False,
                    'already_locked' if locked else 'already_unlocked': True,
                })
            finish_write(store, conn, ctx, result)
            return result
        if locked:
            conflicts = find_interval_conflicts(
                store, user_id, start, end,
                exclude_commitment_id=commitment_id)
            if conflicts:
                raise ScheduleApiError(
                    409, 'commitment_conflict',
                    'cannot lock: the Commitment overlaps an immovable hard '
                    'boundary or active planned sleep block',
                    commitment_id=commitment_id,
                    conflicts=conflicts,
                    conflict_intervals=conflicts,
                    conflict_count=len(conflicts),
                    written=False)
        payload['timing'] = target_timing
        payload['locked'] = locked
        _sync_linked_peak(payload, commitment_id, start, end)
        timezone_name = str(payload.get('timezone') or row.get('timezone')
                            or 'UTC')
        now_iso = _iso_z(datetime.now(timezone.utc))
        local_time = _write_commitment_row(
            conn, row, payload, start, end, timezone_name, now_iso)
        if not locked:
            record_pending_segments(
                store, conn, user_id, [(start, end)],
                action='unfix', item_id=commitment_id, updated_at=now_iso)
        store._bump_input_revision(
            user_id, local_time, origin='input',
            affected_at_utc=stamp(start))
        new_revision = store.get_input_revision(user_id)
        updated_row = dict(row)
        updated_row.update({
            'payload': json.dumps(payload, ensure_ascii=False),
            'updated_at': now_iso,
        })
        result = _commitment_response(
            store, updated_row, payload,
            input_revision=new_revision, base_revision=ctx.current_revision,
            extra={
                'authority': target_timing,
                'duration_restored': False,
                'start_utc': stamp(start),
                'end_utc': stamp(end),
            })
        finish_write(store, conn, ctx, result)
        return result


def delete_commitment(store, commitment_id: str, *,
                      input_revision: Any = None,
                      idempotency_key: Any = None) -> Dict[str, Any]:
    with store.transaction() as conn:
        event = store.get_by_id(commitment_id)
        if event is None or event.track != 'schedule':
            raise ScheduleApiError(404, 'commitment_not_found',
                                   f'commitment {commitment_id!r} not found')
        user_id = event.user_id
        ctx = begin_write(
            store, user_id=user_id,
            scope=f'DELETE /api/v1/commitments/{commitment_id}',
            idempotency_key=idempotency_key,
            input_revision=input_revision,
            fingerprint_payload={
                'commitment_id': commitment_id,
                'input_revision': input_revision,
            })
        if ctx.replay is not None:
            return ctx.replay
        found = find_effective_commitment(store, commitment_id)
        if found is None:
            raise ScheduleApiError(404, 'commitment_not_found',
                                   f'commitment {commitment_id!r} not found')
        row = found['row']
        payload = found['payload']
        span = schedule_span_from_row(row)
        if span is None:
            raise ScheduleApiError(409, 'invalid_interval',
                                   'commitment has no valid stored interval')
        start, end = span
        now_iso = _iso_z(datetime.now(timezone.utc))
        conn.execute(
            """UPDATE events
               SET retracted=1, retracted_at=?, retracted_reason=?,
                   updated_at=?
               WHERE event_id=?""",
            (now_iso, 'user deleted commitment', now_iso, commitment_id))
        record_pending_segments(
            store, conn, user_id, [(start, end)],
            action='refuse', item_id=commitment_id, updated_at=now_iso)
        store._bump_input_revision(
            user_id, str(row.get('local_time') or '')[:10] or None,
            origin='input', affected_at_utc=stamp(start))
        new_revision = store.get_input_revision(user_id)
        pending = get_pending_segments(store, user_id)
        public = commitment_public_dict(row, payload)
        result = {
            **public,
            'deleted': True,
            'applied': True,
            'written': True,
            'input_revision': new_revision,
            'base_revision': ctx.current_revision,
            'previous_input_revision': ctx.current_revision,
            'pending_replan_segments': pending,
            'pending_replan': pending_replan_summary(pending),
            'replan_required': bool(pending),
            'commitment': None,
            'linked_peak_removed': True,
        }
        finish_write(store, conn, ctx, result)
        return result


def lock_sleep_block(store, block_id: str, *, input_revision: Any = None,
                     idempotency_key: Any = None) -> Dict[str, Any]:
    with store.transaction() as conn:
        found = find_effective_sleep_block(store, block_id)
        if found is None:
            raise ScheduleApiError(404, 'sleep_block_not_found',
                                   f'sleep block {block_id!r} not found')
        row = found['row']
        payload = found['payload']
        user_id = str(row['user_id'])
        event_id = str(row['event_id'])
        ctx = begin_write(
            store, user_id=user_id,
            scope=f'POST /api/v1/sleep/blocks/{block_id}/lock',
            idempotency_key=idempotency_key,
            input_revision=input_revision,
            fingerprint_payload={
                'block_id': block_id, 'locked': True,
                'input_revision': input_revision,
            })
        if ctx.replay is not None:
            return ctx.replay
        span = sleep_row_span(row)
        if span is None:
            raise ScheduleApiError(409, 'invalid_interval',
                                   'sleep block has no valid stored interval')
        start, end = span
        timing = _sleep_timing(payload)
        if timing == 'fixed':
            result = _sleep_response(
                store, row, payload,
                input_revision=ctx.current_revision,
                base_revision=ctx.current_revision,
                extra={'applied': False, 'written': False,
                       'already_locked': True})
            finish_write(store, conn, ctx, result)
            return result
        conflicts = find_sleep_conflicts(
            store, user_id, start, end, exclude_sleep_event_id=event_id)
        if conflicts:
            raise ScheduleApiError(
                409, 'sleep_block_conflict',
                'cannot lock: the Sleep Block overlaps an immovable hard '
                'boundary or another planned Sleep Block',
                block_id=block_id, sleep_block_id=event_id,
                conflicts=conflicts,
                conflict_intervals=conflicts,
                conflict_count=len(conflicts),
                written=False)
        payload['timing'] = 'fixed'
        payload['locked'] = True
        payload['pinned'] = True
        now_iso = _iso_z(datetime.now(timezone.utc))
        conn.execute(
            """UPDATE events SET payload=?, updated_at=? WHERE event_id=?""",
            (json.dumps(payload, ensure_ascii=False), now_iso, event_id))
        conn.execute(
            """INSERT INTO event_revisions(event_id, revision, updated_at)
               VALUES (?, 2, ?)
               ON CONFLICT(event_id) DO UPDATE SET
                   revision = revision + 1,
                   updated_at = excluded.updated_at""",
            (event_id, now_iso))
        store._bump_input_revision(
            user_id, str(row.get('local_time') or '')[:10] or None,
            origin='input', affected_at_utc=stamp(start))
        new_revision = store.get_input_revision(user_id)
        updated_row = dict(row)
        updated_row.update({
            'payload': json.dumps(payload, ensure_ascii=False),
            'updated_at': now_iso,
        })
        result = _sleep_response(
            store, updated_row, payload,
            input_revision=new_revision,
            base_revision=ctx.current_revision,
            extra={'start_utc': stamp(start), 'end_utc': stamp(end)})
        finish_write(store, conn, ctx, result)
        return result


def unlock_sleep_block(store, block_id: str, *, input_revision: Any = None,
                       idempotency_key: Any = None) -> Dict[str, Any]:
    with store.transaction() as conn:
        found = find_effective_sleep_block(store, block_id)
        if found is None:
            raise ScheduleApiError(404, 'sleep_block_not_found',
                                   f'sleep block {block_id!r} not found')
        row = found['row']
        payload = found['payload']
        user_id = str(row['user_id'])
        event_id = str(row['event_id'])
        ctx = begin_write(
            store, user_id=user_id,
            scope=f'POST /api/v1/sleep/blocks/{block_id}/unlock',
            idempotency_key=idempotency_key,
            input_revision=input_revision,
            fingerprint_payload={
                'block_id': block_id, 'locked': False,
                'input_revision': input_revision,
            })
        if ctx.replay is not None:
            return ctx.replay
        span = sleep_row_span(row)
        if span is None:
            raise ScheduleApiError(409, 'invalid_interval',
                                   'sleep block has no valid stored interval')
        start, end = span
        timing = _sleep_timing(payload)
        if timing == 'flexible':
            result = _sleep_response(
                store, row, payload,
                input_revision=ctx.current_revision,
                base_revision=ctx.current_revision,
                extra={'applied': False, 'written': False,
                       'already_unlocked': True,
                       'duration_restored': False})
            finish_write(store, conn, ctx, result)
            return result
        payload['timing'] = 'flexible'
        payload['locked'] = False
        payload['pinned'] = False
        now_iso = _iso_z(datetime.now(timezone.utc))
        conn.execute(
            """UPDATE events SET payload=?, updated_at=? WHERE event_id=?""",
            (json.dumps(payload, ensure_ascii=False), now_iso, event_id))
        conn.execute(
            """INSERT INTO event_revisions(event_id, revision, updated_at)
               VALUES (?, 2, ?)
               ON CONFLICT(event_id) DO UPDATE SET
                   revision = revision + 1,
                   updated_at = excluded.updated_at""",
            (event_id, now_iso))
        record_pending_segments(
            store, conn, user_id, [(start, end)],
            action='unfix', item_id=str(payload.get('block_id') or event_id),
            updated_at=now_iso)
        store._bump_input_revision(
            user_id, str(row.get('local_time') or '')[:10] or None,
            origin='input', affected_at_utc=stamp(start))
        new_revision = store.get_input_revision(user_id)
        updated_row = dict(row)
        updated_row.update({
            'payload': json.dumps(payload, ensure_ascii=False),
            'updated_at': now_iso,
        })
        result = _sleep_response(
            store, updated_row, payload,
            input_revision=new_revision,
            base_revision=ctx.current_revision,
            extra={'start_utc': stamp(start), 'end_utc': stamp(end),
                   'duration_restored': False})
        finish_write(store, conn, ctx, result)
        return result


def delete_sleep_block(store, block_id: str, *, input_revision: Any = None,
                       idempotency_key: Any = None) -> Dict[str, Any]:
    with store.transaction() as conn:
        found = find_effective_sleep_block(store, block_id)
        if found is None:
            raise ScheduleApiError(404, 'sleep_block_not_found',
                                   f'sleep block {block_id!r} not found')
        row = found['row']
        payload = found['payload']
        user_id = str(row['user_id'])
        event_id = str(row['event_id'])
        ctx = begin_write(
            store, user_id=user_id,
            scope=f'DELETE /api/v1/sleep/blocks/{block_id}',
            idempotency_key=idempotency_key,
            input_revision=input_revision,
            fingerprint_payload={
                'block_id': block_id,
                'input_revision': input_revision,
            })
        if ctx.replay is not None:
            return ctx.replay
        span = sleep_row_span(row)
        if span is None:
            raise ScheduleApiError(409, 'invalid_interval',
                                   'sleep block has no valid stored interval')
        start, end = span
        now_iso = _iso_z(datetime.now(timezone.utc))
        conn.execute(
            """UPDATE events
               SET retracted=1, retracted_at=?, retracted_reason=?,
                   updated_at=?
               WHERE event_id=?""",
            (now_iso, 'user deleted sleep block', now_iso, event_id))
        record_pending_segments(
            store, conn, user_id, [(start, end)],
            action='refuse',
            item_id=str(payload.get('block_id') or event_id),
            updated_at=now_iso)
        store._bump_input_revision(
            user_id, str(row.get('local_time') or '')[:10] or None,
            origin='input', affected_at_utc=stamp(start))
        new_revision = store.get_input_revision(user_id)
        pending = get_pending_segments(store, user_id)
        public = sleep_block_public_dict(row, payload)
        result = {
            **public,
            'deleted': True,
            'applied': True,
            'written': True,
            'input_revision': new_revision,
            'base_revision': ctx.current_revision,
            'previous_input_revision': ctx.current_revision,
            'pending_replan_segments': pending,
            'pending_replan': pending_replan_summary(pending),
            'replan_required': bool(pending),
            'sleep_block': None,
            'landscape_mutated': False,
            'old_sleep_restored': False,
        }
        finish_write(store, conn, ctx, result)
        return result


def list_active_commitments(store, user_id: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for row in effective_event_rows(store, user_id):
        if row.get('track') != 'schedule':
            continue
        payload = _payload(row)
        if not is_commitment_row_data(row, payload):
            continue
        items.append(commitment_public_dict(row, payload))
    items.sort(key=lambda item: (item.get('start_utc') or '',
                                 item.get('id') or ''))
    return items


def list_planned_sleep_blocks(store, user_id: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for row in effective_event_rows(store, user_id):
        if row.get('track') != 'sleep':
            continue
        if str(row.get('realization') or 'planned') != 'planned':
            continue
        payload = _payload(row)
        item = sleep_block_public_dict(row, payload)
        if item.get('start_utc') and item.get('end_utc'):
            items.append(item)
    items.sort(key=lambda item: (item.get('start_utc') or '',
                                 item.get('end_utc') or '',
                                 item.get('block_id') or ''))
    return items


def get_schedule_state(store, user_id: str) -> Dict[str, Any]:
    with store.lock:
        revision = store.get_input_revision(user_id)
        pending = get_pending_segments(store, user_id)
        commitments = list_active_commitments(store, user_id)
        sleep_blocks = list_planned_sleep_blocks(store, user_id)
    return {
        'user_id': user_id,
        'input_revision': revision,
        'pending_replan_segments': pending,
        'pending_replan': pending_replan_summary(pending),
        'has_pending_replan': bool(pending),
        'commitments': commitments,
        'sleep_blocks': sleep_blocks,
    }
