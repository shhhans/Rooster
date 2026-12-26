"""Read-only construction of planner snapshots from the timeline database.

M3 proposal staging must never write to SQLite before the user accepts a
proposal.  This module only reads the effective event rows for one user and
builds the same ``timeline_snapshot`` shape consumed by ``PlannerToolSession``
(commitments, Duty/Flight/Commute spans, visible actual-sleep history and the
current effective planned Sleep Plan).
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from typing import Any, Dict, List, Mapping, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.contracts.time import dt, stamp
from app.domain.timeline.sleep_track import _resolve_sleep_local
from app.evaluation.constants import DUTY_EVENT_KINDS

__all__ = [
    'DEFAULT_HORIZON_HOURS',
    'ScheduleApiError',
    'effective_event_rows',
    'parse_utc_instant',
    'load_user_profile',
    'schedule_span_from_row',
    'is_commitment_row_data',
    'commitment_from_row',
    'sleep_row_span',
    'planned_sleep_block_from_row',
    'build_timeline_context',
]

DEFAULT_HORIZON_HOURS = 48.0
_US_PER_MINUTE = 60_000_000


class ScheduleApiError(Exception):
    """Structured HTTP-facing error raised by the M3 schedule services."""

    def __init__(self, status_code: int, error_code: str, message: str,
                 **extra: Any):
        super().__init__(message)
        self.status_code = int(status_code)
        self.error_code = str(error_code)
        self.message = str(message)
        self.extra = extra

    def detail(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            'error_code': self.error_code,
            'error': self.error_code.upper(),
            'message': self.message,
        }
        payload.update(deepcopy(self.extra))
        return payload


def parse_utc_instant(value: Any, timezone_name: Optional[str] = None) -> datetime:
    """Parse an ISO instant (or datetime) into an aware UTC datetime."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        text = value.strip()
        try:
            parsed = datetime.fromisoformat(text.replace('Z', '+00:00'))
        except ValueError as exc:
            raise ScheduleApiError(
                400, 'invalid_timestamp',
                f'not a valid ISO-8601 timestamp: {value!r}') from exc
    else:
        raise ScheduleApiError(400, 'invalid_timestamp',
                               'timestamp must be an ISO-8601 string or datetime')
    if parsed.tzinfo is None:
        if timezone_name:
            try:
                parsed = parsed.replace(tzinfo=ZoneInfo(timezone_name))
            except (ZoneInfoNotFoundError, ValueError, TypeError) as exc:
                raise ScheduleApiError(
                    400, 'unknown_timezone',
                    f'unknown timezone: {timezone_name!r}') from exc
        else:
            parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def effective_event_rows(store, user_id: str) -> List[Dict[str, Any]]:
    """Return effective timeline rows for one user (read-only)."""
    with store.lock:
        rows = store.connection.execute(
            """SELECT * FROM events
               WHERE user_id = ?
                 AND retracted = 0 AND superseded_by IS NULL
                 AND (created_in_txn IS NULL OR created_in_txn IN
                      (SELECT txn_id FROM proposal_batches WHERE status='accepted'))
                 AND (retired_in_txn IS NULL OR retired_in_txn NOT IN
                      (SELECT txn_id FROM proposal_batches WHERE status='accepted'))
               ORDER BY occurred_at_utc ASC, created_at ASC, event_id ASC""",
            (user_id,)).fetchall()
    return [dict(row) for row in rows]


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


def load_user_profile(store, user_id: str) -> Dict[str, Any]:
    """Load the stored sleep profile and fill planner defaults without writing."""
    with store.lock:
        row = store.connection.execute(
            'SELECT profile_json FROM sleep_profiles WHERE user_id = ?',
            (user_id,)).fetchone()
    stored: Dict[str, Any] = {}
    if row is not None and row[0]:
        try:
            loaded = json.loads(row[0])
            if isinstance(loaded, dict):
                stored = loaded
        except ValueError:
            stored = {}
    profile: Dict[str, Any] = deepcopy(stored)
    profile.setdefault('home_timezone', 'UTC')
    if not any(key in profile for key in (
            'habit_bed_local', 'habit_bed_hour', 'preferred_bed_hour',
            'preferred_sleep_start_hour')):
        profile['preferred_sleep_start_hour'] = 23
    if 'habit_wake_local' not in profile and 'habit_wake_hour' not in profile:
        profile['habit_wake_local'] = '07:00'
    profile.setdefault('sleep_need_hours', 8)
    return profile


def _first_present(payload: Mapping[str, Any], keys: Tuple[str, ...]) -> Any:
    for key in keys:
        value = payload.get(key)
        if value is not None and value != '':
            return value
    return None


def schedule_span_from_row(row: Mapping[str, Any]) -> Optional[Tuple[datetime, datetime]]:
    """Resolve a schedule-track row into a UTC half-open span (or None)."""
    if row.get('track') != 'schedule':
        return None
    payload = _row_payload(row)
    title = str(row.get('title') or '')
    row_tz = row.get('timezone') or 'UTC'
    try:
        start = parse_utc_instant(row.get('occurred_at_utc'))
    except ScheduleApiError:
        return None
    end_value = None
    end_tz = row_tz
    if title == 'flight':
        end_value = _first_present(payload, ('arrival', 'end_utc', 'duty_end_utc'))
        end_tz = payload.get('destination_tz') or payload.get('destination_timezone') or row_tz
    elif title == 'duty':
        end_value = _first_present(payload, ('duty_end', 'end_utc', 'duty_end_utc'))
    else:
        end_value = _first_present(payload, ('end_utc', 'end'))
    if end_value is None and row.get('duty_end_utc'):
        end_value = row.get('duty_end_utc')
        end_tz = 'UTC'
    if end_value is None:
        return None
    try:
        end = parse_utc_instant(end_value, end_tz)
    except ScheduleApiError:
        return None
    if end <= start:
        return None
    return start, end


def is_commitment_row_data(row: Mapping[str, Any], payload: Mapping[str, Any]) -> bool:
    """Whether a schedule row is a user-visible Commitment."""
    if row.get('track') != 'schedule':
        return False
    title = str(row.get('title') or '')
    if title in DUTY_EVENT_KINDS:
        return False
    if title == 'commitment':
        return True
    if payload.get('kind') == 'commitment':
        return True
    if payload.get('commitment_id') is not None:
        return True
    if 'timing' in payload or 'locked' in payload:
        return True
    # Any other personal schedule row carrying an end boundary is treated as a
    # Commitment so pre-M3 personal events stay visible to the planner.
    return schedule_span_from_row(row) is not None


def commitment_from_row(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Serialize one effective commitment row into a planner/API record."""
    payload = _row_payload(row)
    if not is_commitment_row_data(row, payload):
        return None
    span = schedule_span_from_row(row)
    if span is None:
        return None
    start, end = span
    timing = payload.get('timing')
    if timing not in ('fixed', 'flexible'):
        timing = 'fixed' if bool(payload.get('locked', True)) else 'flexible'
    title = payload.get('title') or payload.get('name') or payload.get('label')
    if not isinstance(title, str) or not title.strip():
        title = str(row.get('title') or 'commitment')
    target_raw = payload.get('target_pct')
    target_pct = None
    if isinstance(target_raw, (int, float)) and not isinstance(target_raw, bool):
        target_pct = float(target_raw)
    timezone_name = str(payload.get('timezone') or row.get('timezone') or 'UTC')
    return {
        'id': str(row['event_id']),
        'commitment_id': str(row['event_id']),
        'title': title,
        'timing': timing,
        'locked': timing == 'fixed',
        'start_utc': stamp(start),
        'end_utc': stamp(end),
        'target_pct': target_pct,
        'timezone': timezone_name,
        'source': row.get('source'),
        'status': row.get('status'),
    }


def sleep_row_span(row: Mapping[str, Any]) -> Optional[Tuple[datetime, datetime]]:
    """Resolve a sleep-track row into a UTC half-open span (or None)."""
    if row.get('track') != 'sleep':
        return None
    payload = _row_payload(row)
    timezone_name = row.get('timezone') or 'UTC'
    try:
        start = parse_utc_instant(row.get('occurred_at_utc'))
    except ScheduleApiError:
        return None
    end_raw = payload.get('sleep_end')
    end = None
    if end_raw is not None:
        try:
            end = _resolve_sleep_local('sleep_end', str(end_raw), timezone_name)
        except Exception:
            try:
                end = parse_utc_instant(end_raw, timezone_name)
            except ScheduleApiError:
                end = None
    if end is None:
        fallback = payload.get('end_utc')
        if fallback is not None:
            try:
                end = parse_utc_instant(fallback, timezone_name)
            except ScheduleApiError:
                end = None
    if end is None or end <= start:
        return None
    return start, end


def _canonical_role(role: Any, duration_hours: float) -> str:
    if role in ('nap', 'strategic_nap'):
        return 'nap'
    if role in ('main', 'main_sleep'):
        return 'main'
    return 'nap' if duration_hours <= 40.0 / 60.0 else 'main'


def planned_sleep_block_from_row(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    span = sleep_row_span(row)
    if span is None:
        return None
    start, end = span
    payload = _row_payload(row)
    duration_hours = (end - start).total_seconds() / 3600.0
    return {
        'event_id': str(row['event_id']),
        'block_id': str(payload.get('block_id') or f"timeline-sleep-{row['event_id']}"),
        'start_utc': stamp(start),
        'end_utc': stamp(end),
        'role': _canonical_role(payload.get('role'), duration_hours),
        'pinned': bool(payload.get('pinned', False)),
        'timezone': row.get('timezone') or 'UTC',
        'source': row.get('source'),
    }


def _habit_history_events(profile: Mapping[str, Any], reference: datetime,
                          actual_events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deterministically synthesize missing pre-reference habit sleep history.

    Layer 2 requires observed sleep reaching at least 24 h before the
    reference time.  When a fresh database has no such history, fill the
    unobserved nights with the user's habit prior (never writing to the DB).
    """
    if actual_events:
        earliest = min(dt(event['start_utc']) for event in actual_events)
        if earliest <= reference - timedelta(hours=24):
            return []
    zone_name = str(profile.get('home_timezone') or 'UTC')
    try:
        zone = ZoneInfo(zone_name)
    except (ZoneInfoNotFoundError, ValueError):
        zone = ZoneInfo('UTC')
    bed_raw = next((profile.get(key) for key in (
        'habit_bed_local', 'habit_bed_hour', 'preferred_bed_hour',
        'preferred_sleep_start_hour') if profile.get(key) is not None), 23)
    wake_raw = profile.get('habit_wake_local', '07:00')
    try:
        if isinstance(bed_raw, str) and ':' in bed_raw:
            bh, bm = map(int, bed_raw.split(':')[:2])
            bed_hours = bh + bm / 60.0
        else:
            bed_hours = float(bed_raw)
        if isinstance(wake_raw, str) and ':' in wake_raw:
            wh, wm = map(int, wake_raw.split(':')[:2])
            wake_hours = wh + wm / 60.0
        else:
            wake_hours = float(wake_raw)
        sleep_need = float(profile.get('sleep_need_hours', 8.0))
    except (TypeError, ValueError):
        bed_hours, wake_hours, sleep_need = 23.0, 7.0, 8.0

    def local_at(day, hours: float) -> datetime:
        hour_int = int(hours)
        minute = int(round((hours - hour_int) * 60))
        if minute == 60:
            hour_int += 1
            minute = 0
        base = datetime(day.year, day.month, day.day, tzinfo=zone)
        return (base + timedelta(hours=hour_int, minutes=minute)).astimezone(timezone.utc)

    local_ref = reference.astimezone(zone)
    existing_actual = []
    for event in actual_events:
        try:
            existing_actual.append((dt(event['start_utc']), dt(event['end_utc'])))
        except Exception:
            continue
    generated: List[Dict[str, Any]] = []
    for offset in range(-4, 2):
        day = local_ref.date() + timedelta(days=offset)
        bed = local_at(day, bed_hours)
        wake_bed = bed + timedelta(hours=sleep_need)
        wake = local_at(day + timedelta(days=1 if wake_hours <= bed_hours else 0), wake_hours)
        end = min(wake, reference, wake_bed) if wake > bed else min(wake_bed, reference)
        if end <= bed:
            continue
        if any(bed < other_end and end > other_start
               for other_start, other_end in existing_actual):
            continue
        generated.append({
            'id': f'habit-history-{offset:+d}',
            'kind': 'sleep_actual',
            'start_utc': stamp(bed),
            'end_utc': stamp(end),
            'timezone': zone_name,
            'role': 'main',
            'source': 'habit_prior_history',
        })
    generated.sort(key=lambda item: (item['start_utc'], item['id']))
    # Guarantee at least one start reaches the 24 h warm-up threshold.
    if generated and dt(generated[0]['start_utc']) > reference - timedelta(hours=24):
        first = generated[0]
        bed = dt(first['start_utc']) - timedelta(hours=24)
        end = min(dt(first['start_utc']), bed + timedelta(hours=sleep_need))
        if end > bed and not any(bed < other_end and end > other_start
                                 for other_start, other_end in existing_actual):
            generated.insert(0, {
                'id': 'habit-history-extra',
                'kind': 'sleep_actual',
                'start_utc': stamp(bed),
                'end_utc': stamp(end),
                'timezone': zone_name,
                'role': 'main',
                'source': 'habit_prior_history',
            })
    return generated


def build_timeline_context(store, user_id: str, *,
                           reference_time_utc: Any = None,
                           horizon_hours: Optional[float] = None
                           ) -> Dict[str, Any]:
    """Read the effective timeline and build the planner session context.

    Returns a read-only bundle: ``snapshot`` (for ``PlannerToolSession``),
    ``base_revision``, profile/timezone metadata, original commitment map and
    the currently effective planned Sleep Plan blocks overlapping the horizon.
    """
    profile = load_user_profile(store, user_id)
    timezone_name = str(profile.get('home_timezone') or 'UTC')
    try:
        ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ScheduleApiError(400, 'unknown_timezone',
                               f'unknown timezone: {timezone_name!r}') from exc
    if reference_time_utc is None:
        reference = datetime.now(timezone.utc).replace(microsecond=0)
    else:
        reference = parse_utc_instant(reference_time_utc, 'UTC')
    horizon = (float(horizon_hours) if horizon_hours is not None
               else DEFAULT_HORIZON_HOURS)
    if horizon <= 0:
        raise ScheduleApiError(400, 'invalid_horizon',
                               'horizon_hours must be positive')
    horizon_end = reference + timedelta(hours=horizon)

    with store.lock:
        rows = effective_event_rows(store, user_id)
        revision = store.get_input_revision(user_id)

    events: List[Dict[str, Any]] = []
    actual_events: List[Dict[str, Any]] = []
    planned_rows: List[Dict[str, Any]] = []
    commitment_map: Dict[str, Dict[str, Any]] = {}

    for row in rows:
        track = row.get('track')
        payload = _row_payload(row)
        if track == 'sleep':
            realization = str(row.get('realization') or 'planned')
            span = sleep_row_span(row)
            if span is None:
                continue
            start, end = span
            if realization == 'actual':
                if end <= reference:
                    event = {
                        'id': str(row['event_id']),
                        'kind': 'sleep_actual',
                        'start_utc': stamp(start),
                        'end_utc': stamp(end),
                        'timezone': row.get('timezone') or timezone_name,
                        'role': payload.get('role', 'main'),
                        'source': row.get('source'),
                    }
                    actual_events.append(event)
                    events.append(event)
            else:
                planned_rows.append(row)
            continue
        if track != 'schedule':
            continue
        title = str(row.get('title') or '')
        span = schedule_span_from_row(row)
        if span is None:
            continue
        start, end = span
        if title in DUTY_EVENT_KINDS or payload.get('kind') in DUTY_EVENT_KINDS:
            kind = title if title in DUTY_EVENT_KINDS else str(payload.get('kind'))
            event: Dict[str, Any] = {
                'id': str(row['event_id']),
                'kind': kind,
                'start_utc': stamp(start),
                'end_utc': stamp(end),
                'timezone': row.get('timezone') or timezone_name,
                'source': row.get('source'),
            }
            for key in (
                'timezone', 'role', 'origin', 'destination', 'origin_timezone',
                'destination_timezone', 'flight_id', 'duty_code', 'label',
                'code', 'location', 'locked',
            ):
                if payload.get(key) is not None and key not in event:
                    event[key] = payload.get(key)
            if kind == 'flight':
                raw = payload.get('raw') or (
                    (payload.get('roster_item') or {}).get('raw') or {})
                for key in ('flight_id', 'origin', 'destination',
                            'origin_timezone', 'destination_timezone'):
                    if event.get(key) is None:
                        if key == 'flight_id':
                            event[key] = str(payload.get(
                                'flight_id', raw.get('flight_number', '')))
                        elif key in ('origin', 'destination'):
                            event[key] = raw.get(key)
                        elif key == 'origin_timezone':
                            event[key] = payload.get('origin_tz') or raw.get('origin_timezone')
                        else:
                            event[key] = payload.get('destination_tz') or raw.get('destination_timezone')
            events.append(event)
            continue
        commitment = commitment_from_row(row)
        if commitment is not None:
            commitment_map[commitment['id']] = commitment
            events.append({
                'id': commitment['id'],
                'kind': 'commitment',
                'title': commitment['title'],
                'locked': commitment['locked'],
                'timing': commitment['timing'],
                'start_utc': commitment['start_utc'],
                'end_utc': commitment['end_utc'],
                'timezone': commitment['timezone'],
                'source': row.get('source'),
                **({'target_pct': commitment['target_pct']}
                   if commitment['target_pct'] is not None else {}),
            })

    history = _habit_history_events(profile, reference, actual_events)
    if history:
        existing_ids = {event['id'] for event in events}
        for event in history:
            if event['id'] not in existing_ids:
                events.append(event)
                existing_ids.add(event['id'])

    events.sort(key=lambda item: (item['start_utc'], item['id']))

    planned_blocks: List[Dict[str, Any]] = []
    planned_event_ids: List[str] = []
    for row in planned_rows:
        block = planned_sleep_block_from_row(row)
        if block is None:
            continue
        block_start = dt(block['start_utc'])
        block_end = dt(block['end_utc'])
        if block_end <= reference or block_start >= horizon_end:
            continue
        clipped_start = max(block_start, reference)
        clipped_end = min(block_end, horizon_end)
        if clipped_end <= clipped_start:
            continue
        block['start_utc'] = stamp(clipped_start)
        block['end_utc'] = stamp(clipped_end)
        planned_blocks.append(block)
        planned_event_ids.append(block['event_id'])
    planned_blocks.sort(key=lambda item: (item['start_utc'], item['end_utc']))

    snapshot = {
        'snapshot_id': f'timeline:{user_id}:r{revision}',
        'revision': revision,
        'now_utc': stamp(reference),
        'horizon_end_utc': stamp(horizon_end),
        'profile': deepcopy(profile),
        'initial_state': {},
        'events': events,
    }
    return {
        'snapshot': snapshot,
        'base_revision': revision,
        'profile': profile,
        'timezone': timezone_name,
        'reference_time_utc': stamp(reference),
        'horizon_hours': horizon,
        'horizon_end_utc': stamp(horizon_end),
        'commitments': commitment_map,
        'planned_sleep_blocks': planned_blocks,
        'planned_sleep_event_ids': planned_event_ids,
    }
