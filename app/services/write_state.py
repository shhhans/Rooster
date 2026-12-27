"""Shared write-transaction guards: input_revision, idempotency and pending
replan segments.

Every direct write endpoint runs inside one ``EventStore.transaction()`` and
calls :func:`begin_write` so the optimistic revision check and idempotency
lookup happen before any mutation; :func:`finish_write` persists the response
in the same transaction.  Pending-replan segments record affected old/new
spans for ``unfix`` / ``drag`` / ``refuse`` and merge only within a bounded
gap so distant days stay separate.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import uuid
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from app.contracts.time import dt, stamp
from app.domain.timeline.store import _iso_z
from app.services.schedule_snapshot import ScheduleApiError

__all__ = [
    'PENDING_MERGE_GAP_MINUTES',
    'require_input_revision',
    'require_idempotency_key',
    'fingerprint_request',
    'begin_write',
    'finish_write',
    'record_pending_segments',
    'get_pending_segments',
    'pending_replan_summary',
    'clear_pending_segments_in_windows',
    'utcnow',
    'now_iso',
]

PENDING_MERGE_GAP_MINUTES = 120.0
_US_PER_MINUTE = 60_000_000


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def now_iso() -> str:
    return _iso_z(utcnow())


def require_input_revision(value: Any) -> int:
    if value is None:
        raise ScheduleApiError(
            400, 'missing_input_revision',
            'input_revision is required for every write request',
            written=False)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ScheduleApiError(
            400, 'invalid_input_revision',
            'input_revision must be a non-negative integer', written=False)
    return int(value)


def require_idempotency_key(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ScheduleApiError(
            400, 'missing_idempotency_key',
            'an Idempotency-Key is required for every write request',
            written=False)
    return value.strip()


def fingerprint_request(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False,
                      default=str, separators=(',', ':'))


def _lookup_idempotency(store, user_id: str, scope: str, key: str,
                        fingerprint: str) -> Optional[Dict[str, Any]]:
    with store.lock:
        row = store.connection.execute(
            """SELECT fingerprint, status_code, response_json
               FROM idempotency_records
               WHERE user_id=? AND scope=? AND idempotency_key=?""",
            (user_id, scope, key)).fetchone()
    if row is None:
        return None
    if row['fingerprint'] != fingerprint:
        raise ScheduleApiError(
            409, 'idempotency_conflict',
            'the Idempotency-Key was already used with a different request',
            idempotency_key=key, written=False)
    return json.loads(row['response_json'])


def _store_idempotency(conn, user_id: str, scope: str, key: str,
                       fingerprint: str, payload: Dict[str, Any],
                       status_code: int, created_at: str) -> None:
    conn.execute(
        """INSERT INTO idempotency_records(
               user_id, scope, idempotency_key, fingerprint,
               status_code, response_json, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (user_id, scope, key, fingerprint, int(status_code),
         json.dumps(payload, ensure_ascii=False, default=str), created_at))


@dataclass
class WriteContext:
    user_id: str
    scope: str
    key: str
    fingerprint: str
    current_revision: int
    replay: Optional[Dict[str, Any]] = None


def begin_write(store, *, user_id: str, scope: str, idempotency_key: Any,
                input_revision: Any, fingerprint_payload: Any) -> WriteContext:
    """Validate revision+idempotency inside an open transaction.

    Returns a context with ``replay`` set when the request is an idempotent
    retry (caller must return that payload without mutating).  Raises
    ``stale_input_revision`` (409) before any mutation otherwise.
    """
    key = require_idempotency_key(idempotency_key)
    revision = require_input_revision(input_revision)
    fingerprint = fingerprint_request(fingerprint_payload)
    replay = _lookup_idempotency(store, user_id, scope, key, fingerprint)
    if replay is not None:
        return WriteContext(user_id=user_id, scope=scope, key=key,
                            fingerprint=fingerprint,
                            current_revision=store.get_input_revision(user_id),
                            replay=replay)
    current = store.get_input_revision(user_id)
    if current != revision:
        raise ScheduleApiError(
            409, 'stale_input_revision',
            'timeline input_revision is stale; refresh and retry',
            input_revision=revision, current_revision=current,
            written=False)
    return WriteContext(user_id=user_id, scope=scope, key=key,
                        fingerprint=fingerprint, current_revision=current)


def finish_write(store, conn, ctx: WriteContext, payload: Dict[str, Any], *,
                 status_code: int = 200, idempotency_key: Optional[str] = None
                 ) -> Dict[str, Any]:
    """Persist the idempotency record in the same transaction as the write."""
    payload.setdefault('idempotency_key', ctx.key)
    _store_idempotency(conn, ctx.user_id, ctx.scope, ctx.key,
                       ctx.fingerprint, payload, status_code, now_iso())
    return payload


def _segment_public(row: Any) -> Dict[str, Any]:
    start = dt(row['start_utc'])
    end = dt(row['end_utc'])
    actions = json.loads(row['actions_json'] or '[]')
    if not isinstance(actions, list):
        actions = []
    item_ids = json.loads(row['item_ids_json'] or '[]')
    if not isinstance(item_ids, list):
        item_ids = []
    return {
        'segment_id': str(row['segment_id']),
        'start_utc': stamp(start),
        'end_utc': stamp(end),
        'duration_minutes': (end - start).total_seconds() / 60.0,
        'action': actions[-1] if actions else None,
        'actions': [str(item) for item in actions],
        'item_ids': [str(item) for item in item_ids],
        'created_at': row['created_at'],
        'updated_at': row['updated_at'],
    }


def get_pending_segments(store, user_id: str) -> List[Dict[str, Any]]:
    with store.lock:
        rows = store.connection.execute(
            """SELECT * FROM pending_replan_segments
               WHERE user_id=?
               ORDER BY start_utc ASC, end_utc ASC, segment_id ASC""",
            (user_id,)).fetchall()
    return [_segment_public(row) for row in rows]


def pending_replan_summary(segments: Sequence[Dict[str, Any]]
                           ) -> Dict[str, Any]:
    items = list(segments)
    return {
        'active': bool(items),
        'count': len(items),
        'segments': items,
        'window_start_utc': items[0]['start_utc'] if items else None,
        'window_end_utc': max((item['end_utc'] for item in items),
                              default=None),
    }


def _merge_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    records.sort(key=lambda item: (item['start'], item['end'],
                                   item['segment_id']))
    merged: List[Dict[str, Any]] = []
    gap = timedelta(minutes=PENDING_MERGE_GAP_MINUTES)
    for record in records:
        if record['end'] <= record['start']:
            continue
        if merged and record['start'] <= merged[-1]['end'] + gap:
            current = merged[-1]
            current['end'] = max(current['end'], record['end'])
            for action in record['actions']:
                if action not in current['actions']:
                    current['actions'].append(action)
            for item_id in record['item_ids']:
                if item_id not in current['item_ids']:
                    current['item_ids'].append(item_id)
            current['updated_at'] = record['updated_at']
        else:
            merged.append({
                'segment_id': record['segment_id'],
                'start': record['start'],
                'end': record['end'],
                'actions': list(record['actions']),
                'item_ids': list(record['item_ids']),
                'created_at': record['created_at'],
                'updated_at': record['updated_at'],
            })
    return merged


def _write_segment_records(conn, user_id: str,
                           records: Sequence[Dict[str, Any]]) -> None:
    conn.execute('DELETE FROM pending_replan_segments WHERE user_id=?',
                 (user_id,))
    for record in records:
        conn.execute(
            """INSERT INTO pending_replan_segments(
                   segment_id, user_id, start_utc, end_utc,
                   actions_json, item_ids_json, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (record['segment_id'], user_id, stamp(record['start']),
             stamp(record['end']),
             json.dumps(record['actions'], ensure_ascii=False),
             json.dumps(record['item_ids'], ensure_ascii=False),
             record['created_at'], record['updated_at']))


def record_pending_segments(store, conn, user_id: str,
                            intervals: Iterable[Tuple[datetime, datetime]],
                            *, action: str, item_id: Optional[str] = None,
                            updated_at: Optional[str] = None
                            ) -> List[Dict[str, Any]]:
    """Persist affected old/new spans in the caller's transaction."""
    timestamp = updated_at or now_iso()
    with store.lock:
        rows = conn.execute(
            """SELECT * FROM pending_replan_segments
               WHERE user_id=? ORDER BY start_utc ASC""",
            (user_id,)).fetchall()
    records: List[Dict[str, Any]] = []
    for row in rows:
        records.append({
            'segment_id': str(row['segment_id']),
            'start': dt(row['start_utc']),
            'end': dt(row['end_utc']),
            'actions': list(json.loads(row['actions_json'] or '[]')),
            'item_ids': list(json.loads(row['item_ids_json'] or '[]')),
            'created_at': row['created_at'],
            'updated_at': row['updated_at'],
        })
    for raw_start, raw_end in intervals:
        start, end = raw_start, raw_end
        if end <= start:
            continue
        records.append({
            'segment_id': 'segment-' + uuid.uuid4().hex[:16],
            'start': start,
            'end': end,
            'actions': [str(action)],
            'item_ids': [str(item_id)] if item_id is not None else [],
            'created_at': timestamp,
            'updated_at': timestamp,
        })
    merged = _merge_records(records)
    _write_segment_records(conn, user_id, merged)
    return get_pending_segments(store, user_id)


def clear_pending_segments_in_windows(store, conn, user_id: str,
                                      windows: Sequence[Tuple[datetime, datetime]]
                                      ) -> List[Dict[str, Any]]:
    """Trim segments covered by a successful authorized replan window."""
    with store.lock:
        rows = conn.execute(
            """SELECT * FROM pending_replan_segments
               WHERE user_id=? ORDER BY start_utc ASC""",
            (user_id,)).fetchall()
    timestamp = now_iso()
    result: List[Dict[str, Any]] = []
    ordered = sorted(windows, key=lambda pair: (pair[0], pair[1]))
    for row in rows:
        start = dt(row['start_utc'])
        end = dt(row['end_utc'])
        actions = json.loads(row['actions_json'] or '[]')
        item_ids = json.loads(row['item_ids_json'] or '[]')
        pieces = [(start, end)]
        for win_start, win_end in ordered:
            next_pieces: List[Tuple[datetime, datetime]] = []
            for piece_start, piece_end in pieces:
                if win_end <= piece_start or win_start >= piece_end:
                    next_pieces.append((piece_start, piece_end))
                    continue
                if piece_start < win_start:
                    next_pieces.append((piece_start, win_start))
                if win_end < piece_end:
                    next_pieces.append((win_end, piece_end))
            pieces = next_pieces
        for index, (piece_start, piece_end) in enumerate(pieces):
            if piece_end <= piece_start:
                continue
            result.append({
                'segment_id': (str(row['segment_id']) if index == 0
                               else 'segment-' + uuid.uuid4().hex[:16]),
                'start': piece_start,
                'end': piece_end,
                'actions': list(actions),
                'item_ids': list(item_ids),
                'created_at': row['created_at'],
                'updated_at': timestamp,
            })
    _write_segment_records(conn, user_id, _merge_records(result))
    return get_pending_segments(store, user_id)
