"""Direct drag/resize and manual lock/unlock services for Commitments.

Every write runs in one SQLite transaction and bumps the per-user
``input_revision``.  Conflict validation happens before any mutation so
rejected edits leave the database untouched.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.contracts.time import dt, stamp
from app.domain.timeline.models import ScheduleEvent
from app.domain.timeline.store import _iso_z
from app.evaluation.constants import DUTY_EVENT_KINDS
from app.services.schedule_snapshot import (
    ScheduleApiError,
    commitment_from_row,
    effective_event_rows,
    is_commitment_row_data,
    parse_utc_instant,
    schedule_span_from_row,
    sleep_row_span,
)

__all__ = [
    'patch_commitment_interval',
    'set_commitment_authority',
    'find_effective_commitment',
    'find_interval_conflicts',
    'commitment_public_dict',
]


def _payload(row: Dict[str, Any]) -> Dict[str, Any]:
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
             b_end: datetime) -> Optional[tuple[datetime, datetime]]:
    start = max(a_start, b_start)
    end = min(a_end, b_end)
    if start < end:
        return start, end
    return None


def find_effective_commitment(store, commitment_id: str) -> Optional[Dict[str, Any]]:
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


def commitment_public_dict(row: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
    record = commitment_from_row(row) or {}
    start = dt(record.get('start_utc')) if record.get('start_utc') else None
    end = dt(record.get('end_utc')) if record.get('end_utc') else None
    duration = ((end - start).total_seconds() / 60.0
                if start is not None and end is not None else 0.0)
    timing = record.get('timing') or (
        'fixed' if bool(payload.get('locked', True)) else 'flexible')
    return {
        'id': str(row['event_id']),
        'commitment_id': str(row['event_id']),
        'title': record.get('title') or payload.get('title') or 'commitment',
        'kind': 'commitment',
        'timing': timing,
        'locked': timing == 'fixed',
        'flexible': timing == 'flexible',
        'start_utc': record.get('start_utc'),
        'end_utc': record.get('end_utc'),
        'duration_minutes': duration,
        'timezone': record.get('timezone') or row.get('timezone') or 'UTC',
    }


def find_interval_conflicts(store, user_id: str, start: datetime, end: datetime,
                            *, exclude_commitment_id: Optional[str] = None
                            ) -> List[Dict[str, Any]]:
    """All hard-boundary conflicts with ``[start, end)``.

    Hard boundaries are Duty/Flight/Commute, other fixed Commitments and all
    active effective planned Sleep Blocks.
    """
    rows = effective_event_rows(store, user_id)
    conflicts: List[Dict[str, Any]] = []
    for row in rows:
        event_id = str(row['event_id'])
        if exclude_commitment_id is not None and event_id == exclude_commitment_id:
            continue
        track = row.get('track')
        payload = _payload(row)
        if track == 'schedule':
            title = str(row.get('title') or '')
            if title in DUTY_EVENT_KINDS or payload.get('kind') in DUTY_EVENT_KINDS:
                span = schedule_span_from_row(row)
                if span is None:
                    continue
                overlap = _overlap(start, end, span[0], span[1])
                if overlap is None:
                    continue
                kind = title if title in DUTY_EVENT_KINDS else str(payload.get('kind'))
                item = {
                    'kind': kind,
                    'type': kind,
                    'id': event_id,
                    'event_id': event_id,
                    'start_utc': stamp(span[0]),
                    'end_utc': stamp(span[1]),
                    'overlap_start_utc': stamp(overlap[0]),
                    'overlap_end_utc': stamp(overlap[1]),
                    'overlap_minutes': (overlap[1] - overlap[0]).total_seconds() / 60.0,
                }
                if title == 'flight' or kind == 'flight':
                    item['flight_id'] = payload.get('flight_id')
                conflicts.append(item)
                continue
            if not is_commitment_row_data(row, payload):
                continue
            record = commitment_from_row(row)
            if record is None or record['timing'] != 'fixed':
                continue
            span = schedule_span_from_row(row)
            if span is None:
                continue
            overlap = _overlap(start, end, span[0], span[1])
            if overlap is None:
                continue
            conflicts.append({
                'kind': 'fixed_commitment',
                'type': 'existing_fixed_commitment',
                'timing': 'fixed',
                'id': event_id,
                'commitment_id': event_id,
                'title': record.get('title'),
                'start_utc': record['start_utc'],
                'end_utc': record['end_utc'],
                'overlap_start_utc': stamp(overlap[0]),
                'overlap_end_utc': stamp(overlap[1]),
                'overlap_minutes': (overlap[1] - overlap[0]).total_seconds() / 60.0,
            })
        elif track == 'sleep':
            if str(row.get('realization') or 'planned') != 'planned':
                continue
            span = sleep_row_span(row)
            if span is None:
                continue
            overlap = _overlap(start, end, span[0], span[1])
            if overlap is None:
                continue
            conflicts.append({
                'kind': 'sleep_block',
                'type': 'sleep_block',
                'id': event_id,
                'event_id': event_id,
                'block_id': payload.get('block_id') or f'sleep-{event_id}',
                'role': payload.get('role', 'main'),
                'start_utc': stamp(span[0]),
                'end_utc': stamp(span[1]),
                'overlap_start_utc': stamp(overlap[0]),
                'overlap_end_utc': stamp(overlap[1]),
                'overlap_minutes': (overlap[1] - overlap[0]).total_seconds() / 60.0,
            })
    conflicts.sort(key=lambda item: (
        item.get('overlap_start_utc') or '',
        item.get('kind') or '',
        item.get('id') or ''))
    return conflicts


def _resolve_interval(start_value: Any, end_value: Any,
                      timezone_name: Optional[str]) -> tuple[datetime, datetime]:
    if start_value is None or end_value is None:
        raise ScheduleApiError(
            400, 'invalid_interval',
            'both start_utc and end_utc are required')
    start = parse_utc_instant(start_value, timezone_name or 'UTC')
    end = parse_utc_instant(end_value, timezone_name or 'UTC')
    if end <= start:
        raise ScheduleApiError(
            400, 'invalid_interval',
            'end_utc must be strictly after start_utc')
    return start, end


def _local_text(instant: datetime, timezone_name: str) -> str:
    try:
        zone = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError):
        zone = ZoneInfo('UTC')
    return instant.astimezone(zone).replace(tzinfo=None).isoformat()


def patch_commitment_interval(store, commitment_id: str, *,
                              start_utc: Any = None,
                              end_utc: Any = None,
                              title: Optional[str] = None,
                              target_pct: Any = None) -> Dict[str, Any]:
    """Direct drag/resize: validate hard boundaries, update, and auto-lock."""
    with store.transaction() as conn:
        found = find_effective_commitment(store, commitment_id)
        if found is None:
            raise ScheduleApiError(404, 'commitment_not_found',
                                   f'commitment {commitment_id!r} not found')
        row = found['row']
        payload = found['payload']
        user_id = str(row['user_id'])
        timezone_name = str(payload.get('timezone') or row.get('timezone') or 'UTC')
        start, end = _resolve_interval(start_utc, end_utc, timezone_name)
        conflicts = find_interval_conflicts(
            store, user_id, start, end,
            exclude_commitment_id=str(row['event_id']))
        if conflicts:
            raise ScheduleApiError(
                409, 'commitment_conflict',
                'the new Commitment bounds overlap an immovable hard boundary or sleep block',
                commitment_id=str(row['event_id']),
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
            try:
                number = float(target_pct)
            except (TypeError, ValueError) as exc:
                raise ScheduleApiError(
                    400, 'invalid_target_pct',
                    'target_pct must be a finite number in [0, 200]') from exc
            if isinstance(target_pct, bool) or not (0.0 <= number <= 200.0):
                raise ScheduleApiError(
                    400, 'invalid_target_pct',
                    'target_pct must be a finite number in [0, 200]')
            payload['target_pct'] = number
        payload['timing'] = 'fixed'
        payload['locked'] = True
        payload['end_utc'] = stamp(end)
        payload['timezone'] = timezone_name
        if not payload.get('title'):
            payload['title'] = found['row'].get('title') or 'commitment'
        local_time = _local_text(start, timezone_name)
        now_iso = _iso_z(datetime.now(timezone.utc))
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
        store._bump_input_revision(
            user_id, local_time, origin='input', affected_at_utc=stamp(start))
        updated_row = dict(row)
        updated_row.update({
            'occurred_at_utc': stamp(start),
            'local_time': local_time,
            'timezone': timezone_name,
            'payload': json.dumps(payload, ensure_ascii=False),
            'updated_at': now_iso,
        })
    return {
        **commitment_public_dict(updated_row, payload),
        'input_revision': store.get_input_revision(user_id),
        'auto_locked': True,
        'applied': True,
    }


def set_commitment_authority(store, commitment_id: str, *,
                             locked: bool) -> Dict[str, Any]:
    """Switch fixed/flexible authority only; bounds are never changed."""
    if not isinstance(locked, bool):
        raise ScheduleApiError(400, 'invalid_authority',
                               'locked must be a boolean')
    with store.transaction() as conn:
        found = find_effective_commitment(store, commitment_id)
        if found is None:
            raise ScheduleApiError(404, 'commitment_not_found',
                                   f'commitment {commitment_id!r} not found')
        row = found['row']
        payload = found['payload']
        user_id = str(row['user_id'])
        timing = 'fixed' if locked else 'flexible'
        payload['timing'] = timing
        payload['locked'] = locked
        if not payload.get('end_utc'):
            span = schedule_span_from_row(row)
            if span is not None:
                payload['end_utc'] = stamp(span[1])
        local_time = str(row.get('local_time') or '')
        now_iso = _iso_z(datetime.now(timezone.utc))
        conn.execute(
            """UPDATE events
               SET payload=?, updated_at=?
               WHERE event_id=?""",
            (json.dumps(payload, ensure_ascii=False), now_iso,
             row['event_id']))
        conn.execute(
            """INSERT INTO event_revisions(event_id, revision, updated_at)
               VALUES (?, 2, ?)
               ON CONFLICT(event_id) DO UPDATE SET
                   revision = revision + 1,
                   updated_at = excluded.updated_at""",
            (row['event_id'], now_iso))
        day = local_time[:10] if len(local_time) >= 10 else stamp(
            parse_utc_instant(row.get('occurred_at_utc')))[:10]
        store._bump_input_revision(
            user_id, day, origin='input',
            affected_at_utc=row.get('occurred_at_utc'))
        updated_row = dict(row)
        updated_row.update({
            'payload': json.dumps(payload, ensure_ascii=False),
            'updated_at': now_iso,
        })
    result = commitment_public_dict(updated_row, payload)
    result.update({
        'input_revision': store.get_input_revision(user_id),
        'authority': timing,
        'locked': locked,
        'timing': timing,
        'applied': True,
        'duration_restored': False,
    })
    return result
