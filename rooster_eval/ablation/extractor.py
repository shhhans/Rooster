"""Read-only extraction of Eva's real frozen-roster 120 h scenario fixtures.

Source of truth: the static backup ``.timeline_kens/evaluation-initial-2026-11.db``
(SHA256 ``8406...b094a``). The extractor:

- verifies the source file SHA256 before touching it (``expected_sha256``);
- opens the database through a read-only SQLite URI (``?mode=ro``) so the
  source cannot be mutated -- never copies a ``.db`` into the repository;
- applies the effective-event filter (not retracted, not superseded, only
  proposal batches that are accepted or absent), mirroring
  ``rooster_eval.sandbox``;
- extracts the six canonical frozen-roster moments of the parent understanding
  review (moments A-F, ``docs/evaluation-understanding-review.md``), each as a
  5 day (``120.0 h``) forward-looking window covering the HKG-LHR, HKG-SYD and
  HKG-PEK transmeridian / short-turn sequences;
- respects the visibility contract for history (an actual-sleep episode is
  visible only when it has already ended: ``end <= reference_time_utc``);
- isolates the ``[t0 + 120 h, t0 + 144 h)`` roster into ``tail_window`` so the
  24 h Tail Extension can be evaluated without leaking future schedule into
  the 120 h planner view (the planner view carries no duty starting at or
  after ``t0 + 120 h``);
- serializes versioned, fingerprinted JSON fixtures deterministically
  (sorted keys, sorted events, canonical separators).

Recent missing sleep history is synthesized by the deterministic baseline.
"""
import copy
import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCENARIO_SCHEMA_VERSION = 'rooster-eval-scenario-v1'

#: SHA256 of the authoritative static backup. The extractor refuses to run
#: against any other database unless the caller overrides this explicitly.
DEFAULT_SOURCE_SHA256 = '8406095cbe290bf4ed0d084abac10849e98c1a7a88c61141fd6c7a16567b094a'

SOURCE_DB_NAME = 'evaluation-initial-2026-11.db'

#: The six canonical frozen-roster moments (parent understanding review,
#: ``docs/evaluation-understanding-review.md`` sections A-F). Each anchor is a
#: real frozen moment of Eva's confirmed 2026-11 roster; together they cover
#: the HKG-LHR and HKG-SYD transmeridian trips and the HKG-PEK short turn.
DEFAULT_ANCHORS = (
    {'scenario_id': 'eva-a-lhr-outbound-20261112T1300Z',
     'reference_time_utc': '2026-11-12T13:00:00Z',
     'route_family': 'HKG-LHR', 'frozen_moment': 'A',
     'description': 'Pre-flight evening in Hong Kong with two fragmented pre-departure '
                    'naps in history; the 0255 HKG-LHR night departure (14.35 h) and the '
                    '0250 LHR-HKG return both fall inside the 120 h window.'},
    {'scenario_id': 'eva-b-lhr-return-prep-20261114T1200Z',
     'reference_time_utc': '2026-11-14T12:00:00Z',
     'route_family': 'HKG-LHR', 'frozen_moment': 'B',
     'description': 'London afternoon between the two LHR legs: fragmented post-flight '
                    'sleep history, the 0250 LHR-HKG red-eye departs 5.8 h after t0.'},
    {'scenario_id': 'eva-c-syd-outbound-20261118T0400Z',
     'reference_time_utc': '2026-11-18T04:00:00Z',
     'route_family': 'HKG-SYD', 'frozen_moment': 'C',
     'description': 'Full pre-trip planning moment at home: the 0139 HKG-SYD (9.05 h) '
                    'departs 20.75 h after t0 and the 0138 SYD-HKG return lands inside '
                    'the window.'},
    {'scenario_id': 'eva-d-syd-arrival-20261119T1100Z',
     'reference_time_utc': '2026-11-19T11:00:00Z',
     'route_family': 'HKG-SYD', 'frozen_moment': 'D',
     'description': 'Arrival day in Sydney after the 0139 leg; a 24.3 h free recovery '
                    'gap precedes the 0138 SYD-HKG return departure.'},
    {'scenario_id': 'eva-e-syd-return-recovery-20261120T1200Z',
     'reference_time_utc': '2026-11-20T12:00:00Z',
     'route_family': 'HKG-SYD', 'frozen_moment': 'E',
     'description': 'Anchored 40 min into the 0138 SYD-HKG return flight; the whole '
                    'post-landing recovery horizon is plannable free time.'},
    {'scenario_id': 'eva-f-pek-short-turn-20261130T0500Z',
     'reference_time_utc': '2026-11-30T05:00:00Z',
     'route_family': 'HKG-PEK', 'frozen_moment': 'F',
     'description': 'Same-day HKG-PEK-HKG short turn: the 0386 leg has just landed and '
                    'the 0391 PEK-HKG leg departs 45 min after t0; the post-turn '
                    'evening is the planning target.'},
)

_HORIZON_HOURS = 120.0
_TAIL_HOURS = 24.0
# A full day without recorded sleep warrants a reconstructed recent history.
SYNTHETIC_PRE_T0_GAP_THRESHOLD_HOURS = 24.0

_SCHEDULE_END_FIELD = {'flight': 'arrival', 'duty': 'duty_end'}


def canonical_bytes(payload) -> bytes:
    """Canonical JSON bytes (sorted keys, compact separators, UTF-8)."""
    return json.dumps(payload, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False).encode('utf-8')


def fixture_fingerprint(fixture: dict) -> str:
    """SHA256 over the canonical form of the fixture sans its own fingerprint."""
    payload = {key: value for key, value in fixture.items() if key != 'fixture_sha256'}
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()


def open_read_only(db_path) -> sqlite3.Connection:
    """Open the source database through a read-only file: URI."""
    path = Path(db_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f'source database not found: {path}')
    conn = sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _parse_instant(value, timezone_name=None):
    parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        if timezone_name is None:
            raise ValueError('naive instant without a timezone: ' + str(value))
        from zoneinfo import ZoneInfo
        parsed = parsed.replace(tzinfo=ZoneInfo(timezone_name))
    return parsed.astimezone(timezone.utc)


def _effective_events(conn, user_id):
    """Effective events only: not retracted, not superseded, effective batches."""
    rows = conn.execute(
        """SELECT * FROM events WHERE user_id=? AND retracted=0 AND superseded_by IS NULL
           AND (created_in_txn IS NULL OR created_in_txn IN
                (SELECT txn_id FROM proposal_batches WHERE status='accepted'))
           AND (retired_in_txn IS NULL OR retired_in_txn NOT IN
                (SELECT txn_id FROM proposal_batches WHERE status='accepted'))""",
        (user_id,)).fetchall()
    return [dict(row) for row in rows]


def _sleep_history(rows, t0):
    """Visible actual-sleep history: episodes already ended at t0."""
    history = []
    for row in rows:
        if row['track'] != 'sleep' or row['realization'] != 'actual':
            continue
        payload = json.loads(row['payload'])
        raw_end = payload.get('sleep_end')
        if not raw_end:
            continue
        end = _parse_instant(raw_end, row['timezone'])
        if end > t0:
            continue          # not yet finished at the frozen moment: entirely hidden
        start = _parse_instant(row['occurred_at_utc'])
        if end <= start:
            raise ValueError('sleep history episode ends before it starts: ' + row['event_id'])
        history.append({'id': row['event_id'], 'kind': 'sleep_actual',
                        'start_utc': _stamp(start), 'end_utc': _stamp(end),
                        'timezone': row['timezone'], 'role': payload.get('role', 'main'),
                        'source': row['source']})
    return sorted(history, key=lambda event: (event['start_utc'], event['id']))


def _schedule_event(row):
    payload = json.loads(row['payload'])
    end_field = _SCHEDULE_END_FIELD.get(row['title'], 'end_utc')
    raw_end = payload.get(end_field) if end_field else None
    if not raw_end:
        return None
    start = _parse_instant(row['occurred_at_utc'])
    end = _parse_instant(raw_end, payload.get('origin_tz') or row['timezone'])
    if end <= start:
        raise ValueError('schedule event ends before it starts: ' + row['event_id'])
    raw = payload.get('raw') or (payload.get('roster_item') or {}).get('raw') or {}
    event = {'id': row['event_id'], 'kind': row['title'],
             'start_utc': _stamp(start), 'end_utc': _stamp(end),
             'timezone': row['timezone'], 'source': row['source']}
    if row['title'] == 'flight':
        event.update(flight_id=str(payload.get('flight_id', raw.get('flight_number', ''))),
                     origin=raw.get('origin'), destination=raw.get('destination'),
                     origin_timezone=payload.get('origin_tz'),
                     destination_timezone=payload.get('destination_tz'))
    elif row['title'] == 'duty':
        event['duty_code'] = payload.get('duty_code')
    else:
        # Other immovable/context roster rows kept by the sandbox view
        # (e.g. commitment / commute rows carrying an end_utc payload field).
        # Kinds stay verbatim so Layer 2 applies its own vocabulary
        # (locked commitments gate; commute is context, never a gate rule).
        for key in ('label', 'code', 'locked', 'location'):
            if payload.get(key) is not None:
                event[key] = payload[key]
    return event


def _duties(rows, window_start, window_end):
    """Immovable roster overlapping ``[window_start, window_end)`` (full spans kept)."""
    duties = []
    for row in rows:
        if row['track'] != 'schedule':
            continue
        event = _schedule_event(row)
        if event is None:
            continue
        start = _parse_instant(event['start_utc'])
        end = _parse_instant(event['end_utc'])
        if start < window_end and end > window_start:
            duties.append(event)
    return sorted(duties, key=lambda event: (event['start_utc'], event['id']))


def _stamp(value):
    return value.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')


def _synthesize_history(profile, rows, history, t0):
    """Replay missing history from the last observed sleep, respecting the roster."""
    if not history:
        return history
    last_end = max(_parse_instant(event['end_utc']) for event in history)
    gap = (t0 - last_end).total_seconds() / 3600
    if gap <= SYNTHETIC_PRE_T0_GAP_THRESHOLD_HOURS:
        return history
    from app.evaluation import simulate_instinctive_schedule

    duties = _duties(rows, last_end, t0)
    generated = []
    cursor = last_end
    while cursor < t0:
        snapshot = {'snapshot_id': 'synthetic-pre-t0', 'revision': 1,
                    'now_utc': _stamp(cursor), 'horizon_end_utc': _stamp(t0),
                    'profile': profile, 'initial_state': {},
                    'events': history + generated + duties}
        result = simulate_instinctive_schedule(
            snapshot, reference_time_utc=_stamp(cursor),
            horizon_hours=(t0 - cursor).total_seconds() / 3600)
        if result.failure_kind and result.failure_kind.value != 'no_valid_sleep_placement':
            raise ValueError(f'synthetic pre-t0 simulation failed: {result.failure_reasons}')
        if not result.sleep_blocks:
            if not generated:
                raise ValueError('unable to synthesize pre-t0 sleep: '
                                 f'{result.failure_kind}, {result.failure_reasons}')
            break  # No further eligible sleep opportunity before the reference time.
        block = result.sleep_blocks[0]
        raw_start = _parse_instant(block['start_utc'])
        raw_end = min(_parse_instant(block['end_utc']), t0)
        # Round inward so snapping cannot introduce overlap with an adjacent duty.
        start = raw_start.replace(second=0, microsecond=0)
        if start < raw_start:
            start += timedelta(minutes=1)
        end = raw_end.replace(second=0, microsecond=0)
        if end <= start:
            raise ValueError('synthetic sleep vanished after minute-grid rounding')
        generated.append({'id': f'synthetic-pre-t0-{len(generated)}',
                          'kind': 'sleep_actual', 'start_utc': _stamp(start),
                          'end_utc': _stamp(end), 'timezone': block['timezone'],
                          'role': 'main', 'source': 'synthetic_pre_t0'})
        cursor = end
    return sorted(history + generated, key=lambda event: (event['start_utc'], event['id']))


def _fixture_for_anchor(anchor, profile, rows, db_sha256):
    t0 = _parse_instant(anchor['reference_time_utc'])
    horizon_end = t0 + timedelta(hours=_HORIZON_HOURS)
    tail_end = horizon_end + timedelta(hours=_TAIL_HOURS)
    real_history = _sleep_history(rows, t0)
    history = _synthesize_history(profile, rows, real_history, t0)
    last_end = max((_parse_instant(event['end_utc']) for event in history), default=None)
    gap_hours = ((t0 - last_end).total_seconds() / 3600.0) if last_end is not None else None
    fixture = {
        'schema_version': SCENARIO_SCHEMA_VERSION,
        'scenario_id': anchor['scenario_id'],
        'user_id': 'Eva',
        'route_family': anchor['route_family'],
        'frozen_moment': anchor['frozen_moment'],
        'description': anchor['description'],
        'reference_time_utc': anchor['reference_time_utc'],
        'horizon_hours': _HORIZON_HOURS,
        'tail_extension_hours': _TAIL_HOURS,
        'profile': profile,
        'history': history,
        'duties': _duties(rows, t0, horizon_end),
        'tail_window': {'start_utc': _stamp(horizon_end), 'end_utc': _stamp(tail_end),
                        'duties': _duties(rows, horizon_end, tail_end)},
        'source': {'db_name': SOURCE_DB_NAME, 'db_sha256': db_sha256},
        'provenance': {
            'history_event_count': len(history),
            'last_history_end_utc': _stamp(last_end) if last_end is not None else None,
            'history_gap_hours_before_t0': (round(gap_hours, 6) if gap_hours is not None
                                            else None),
        },
    }
    count = len(history) - len(real_history)
    if count:
        fixture['provenance'].update(
            synthetic_pre_t0_count=count,
            synthesized_from_utc=max(event['end_utc'] for event in real_history))
    return fixture


def extract_commutes(db_path, *, expected_sha256=None, user_id='Eva'):
    """Read active ``title='commute'`` schedule rows from a private backup.

    Opens the source via a read-only SQLite URI, applies the same effective
    event filter as scenario extraction and returns sorted schedule events
    (``kind == 'commute'``) with full spans. Never mutates ``db_path``.
    """
    actual_sha256 = None
    if expected_sha256 is not None:
        raw = Path(db_path).read_bytes()
        actual_sha256 = hashlib.sha256(raw).hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(
                'source database SHA256 mismatch: expected '
                f'{expected_sha256}, got {actual_sha256}; refusing to extract commute rows')
    conn = open_read_only(db_path)
    try:
        if actual_sha256 is None:
            actual_sha256 = hashlib.sha256(Path(db_path).read_bytes()).hexdigest()
        rows = _effective_events(conn, user_id)
    finally:
        conn.close()
    commutes = []
    for row in rows:
        if row['track'] == 'schedule' and row['title'] == 'commute':
            event = _schedule_event(row)
            if event is not None:
                commutes.append(event)
    return sorted(commutes, key=lambda event: (event['start_utc'], event['id']))


def _commutes_in_window(commutes, window_start, window_end):
    selected = []
    for event in commutes:
        if event.get('kind') != 'commute':
            continue
        start = _parse_instant(event['start_utc'])
        end = _parse_instant(event['end_utc'])
        if start < window_end and end > window_start:
            selected.append(copy.deepcopy(event))
    return selected


def inject_commutes(fixture, commutes, *, source_sha256=None):
    """Return a copy of ``fixture`` with commute rows injected by window.

    Existing history (including synthesis) and duties are preserved; commute
    events overlapping the 120 h planning window go into ``duties`` and those
    overlapping the 24 h tail window go into ``tail_window.duties`` (a commute
    crossing the horizon can appear in both, mirroring duty extraction). The
    fixture fingerprint is recomputed.
    """
    updated = copy.deepcopy(fixture)
    t0 = _parse_instant(updated['reference_time_utc'])
    horizon_end = t0 + timedelta(hours=float(updated['horizon_hours']))
    tail_start = horizon_end
    tail_end = _parse_instant(updated['tail_window']['end_utc'])
    existing_duties = {event['id']: event for event in updated.get('duties', [])}
    for event in _commutes_in_window(commutes, t0, horizon_end):
        existing_duties.setdefault(event['id'], event)
    updated['duties'] = sorted(existing_duties.values(),
                               key=lambda event: (event['start_utc'], event['id']))
    tail = updated.setdefault('tail_window', {})
    existing_tail = {event['id']: event for event in tail.get('duties', [])}
    for event in _commutes_in_window(commutes, tail_start, tail_end):
        existing_tail.setdefault(event['id'], event)
    tail['duties'] = sorted(existing_tail.values(),
                            key=lambda event: (event['start_utc'], event['id']))
    provenance = updated.setdefault('provenance', {})
    provenance['commute_event_count'] = sum(
        1 for event in updated['duties'] if event.get('kind') == 'commute')
    provenance['commute_tail_count'] = sum(
        1 for event in tail['duties'] if event.get('kind') == 'commute')
    if source_sha256 is not None:
        provenance['commute_source_db_sha256'] = source_sha256
    updated['fixture_sha256'] = fixture_fingerprint(updated)
    return updated


def extract_fixtures(db_path, *, output_dir, expected_sha256=DEFAULT_SOURCE_SHA256,
                     anchors=None, user_id='Eva'):
    """Extract the anchored 120 h scenarios as fingerprinted JSON fixtures.

    Returns the list of written fixture paths. Raises ``ValueError`` when the
    source SHA256 does not match ``expected_sha256``. ``anchors`` defaults to
    the six canonical Eva frozen-roster moments.
    """
    if anchors is None:
        anchors = DEFAULT_ANCHORS
    raw = Path(db_path).read_bytes()
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            'source database SHA256 mismatch: expected '
            f'{expected_sha256}, got {actual_sha256}; refusing to extract from an '
            'unverified database')
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = open_read_only(db_path)
    try:
        profile_row = conn.execute('SELECT profile_json FROM sleep_profiles WHERE user_id=?',
                                   (user_id,)).fetchone()
        if profile_row is None:
            raise ValueError(f'no sleep profile for user {user_id!r} in the source database')
        profile = json.loads(profile_row[0])
        rows = _effective_events(conn, user_id)
    finally:
        conn.close()
    paths = []
    for anchor in anchors:
        fixture = _fixture_for_anchor(anchor, profile, rows, actual_sha256)
        fixture['fixture_sha256'] = fixture_fingerprint(fixture)
        path = out_dir / f"{fixture['scenario_id']}.json"
        path.write_bytes(canonical_bytes(fixture) + b'\n')
        paths.append(path)
    return paths
