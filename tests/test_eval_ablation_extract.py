"""Behavioral tests for the Eva 120h scenario fixture extractor (Issue #23).

The extractor is tested against a temp-constructed SQLite database that
mirrors the real ``.timeline_kens`` schema. It must:

- never mutate the source database (read-only URI, byte-identical SHA256),
- verify the source SHA256 (``--expected-sha256``) and fail loudly on mismatch,
- respect the ``end <= reference_time_utc`` visibility contract for history,
- isolate ``[t0 + 120h, t0 + 144h)`` roster into ``tail_window``,
- produce byte-deterministic fixtures with a verifiable content fingerprint.
"""
import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from rooster_eval.ablation.extractor import (DEFAULT_SOURCE_SHA256, SCENARIO_SCHEMA_VERSION,
                                             canonical_bytes, extract_commutes,
                                             extract_fixtures, fixture_fingerprint,
                                             inject_commutes)

UTC = timezone.utc


def iso(value):
    return value.isoformat().replace('+00:00', 'Z')


T0 = datetime(2027, 4, 6, 12, 0, tzinfo=UTC)
PROFILE = {'home_timezone': 'Asia/Hong_Kong', 'preferred_sleep_start_hour': 23,
           'sleep_need_hours': 8, 'habit_wake_local': '07:00'}


def insert_event(conn, *, event_id, track, title, start, timezone_name='Asia/Hong_Kong',
                 payload=None, retracted=0, superseded_by=None, realization='planned',
                 confirmation='accepted', created_in_txn=None, retired_in_txn=None,
                 local_time=None):
    occurred = start.astimezone(UTC)
    payload = payload or {}
    conn.execute(
        """INSERT INTO events (event_id, track, user_id, dedupe_key, occurred_at_utc, local_time,
           timezone, source, status, title, payload, supersedes, superseded_by, retracted,
           retracted_at, retracted_reason, created_at, updated_at, confirmation, realization,
           created_in_txn, retired_in_txn)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (event_id, track, 'Eva', 'dedupe-' + event_id, iso(occurred),
         local_time or iso(occurred), timezone_name, 'test', 'confirmed', title,
         json.dumps(payload), None, superseded_by, retracted, None, None, iso(occurred),
         iso(occurred), confirmation, realization, created_in_txn, retired_in_txn))


def insert_sleep(conn, *, event_id, start, end_local, timezone_name='Asia/Hong_Kong', **kwargs):
    payload = {'role': 'main', 'sleep_end': end_local}
    insert_event(conn, event_id=event_id, track='sleep', title='sleep', start=start,
                 timezone_name=timezone_name, payload=payload, **kwargs)


def insert_flight(conn, *, event_id, start, departure, arrival, origin, destination,
                  number, **kwargs):
    payload = {'flight_id': number, 'departure': departure, 'arrival': arrival,
               'origin_tz': 'Asia/Hong_Kong', 'destination_tz': 'Europe/London',
               'raw': {'flight_number': number, 'origin': origin, 'destination': destination}}
    insert_event(conn, event_id=event_id, track='schedule', title='flight', start=start,
                 payload=payload, **kwargs)


def build_source_db(path):
    """Synthetic roster with one event of every visibility branch."""
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE events (event_id TEXT PRIMARY KEY, track TEXT NOT NULL, user_id TEXT NOT NULL,
            dedupe_key TEXT NOT NULL, occurred_at_utc TEXT NOT NULL, local_time TEXT NOT NULL,
            timezone TEXT NOT NULL, source TEXT NOT NULL, status TEXT NOT NULL, title TEXT NOT NULL,
            payload TEXT NOT NULL DEFAULT '{}', supersedes TEXT, superseded_by TEXT,
            retracted INTEGER NOT NULL DEFAULT 0, retracted_at TEXT, retracted_reason TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            confirmation TEXT NOT NULL DEFAULT 'accepted', realization TEXT NOT NULL DEFAULT 'planned',
            created_in_txn TEXT, retired_in_txn TEXT);
        CREATE TABLE sleep_profiles (user_id TEXT PRIMARY KEY, profile_json TEXT NOT NULL,
            updated_at TEXT NOT NULL);
        CREATE TABLE proposal_batches (txn_id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
            status TEXT NOT NULL, input_revision INTEGER, created_at TEXT NOT NULL, decided_at TEXT);
    """)
    conn.execute("INSERT INTO sleep_profiles VALUES ('Eva', ?, '2026-11-18T10:59:00Z')",
                 (json.dumps(PROFILE),))
    conn.execute("INSERT INTO proposal_batches VALUES ('txn-accepted', 'Eva', 'accepted', 1, '2026-11-01T00:00:00Z', '2026-11-01T01:00:00Z')")
    conn.execute("INSERT INTO proposal_batches VALUES ('txn-pending', 'Eva', 'pending', 1, '2026-11-01T00:00:00Z', NULL)")
    # History: one closed night ending 2 h before t0 (visible).
    insert_sleep(conn, event_id='sleep-visible', start=T0 - timedelta(hours=10),
                 end_local=iso(T0 - timedelta(hours=2)), realization='actual')
    # History: ongoing sleep at t0 (end after t0) -- entirely hidden.
    insert_sleep(conn, event_id='sleep-ongoing', start=T0 - timedelta(hours=1),
                 end_local=iso(T0 + timedelta(hours=6)), realization='actual')
    # History: fully future actual -- hidden.
    insert_sleep(conn, event_id='sleep-future', start=T0 + timedelta(hours=30),
                 end_local=iso(T0 + timedelta(hours=38)), realization='actual')
    # Planning window duty.
    insert_flight(conn, event_id='flight-window', start=T0 + timedelta(hours=10),
                  departure=iso(T0 + timedelta(hours=10)), arrival=iso(T0 + timedelta(hours=20)),
                  origin='HKG', destination='LHR', number='0100')
    # Tail-window duty [t0+120h, t0+144h).
    insert_flight(conn, event_id='flight-tail', start=T0 + timedelta(hours=122),
                  departure=iso(T0 + timedelta(hours=122)), arrival=iso(T0 + timedelta(hours=130)),
                  origin='LHR', destination='HKG', number='0101')
    # Duty starting inside the window but landing inside the tail window.
    insert_flight(conn, event_id='flight-crossing', start=T0 + timedelta(hours=118),
                  departure=iso(T0 + timedelta(hours=118)), arrival=iso(T0 + timedelta(hours=124)),
                  origin='LHR', destination='HKG', number='0102')
    # Duty fully before t0 -- excluded.
    insert_flight(conn, event_id='flight-past', start=T0 - timedelta(hours=20),
                  departure=iso(T0 - timedelta(hours=20)), arrival=iso(T0 - timedelta(hours=8)),
                  origin='HKG', destination='LHR', number='0103')
    # Duty beyond the 144 h envelope -- excluded.
    insert_flight(conn, event_id='flight-beyond', start=T0 + timedelta(hours=150),
                  departure=iso(T0 + timedelta(hours=150)), arrival=iso(T0 + timedelta(hours=160)),
                  origin='HKG', destination='LHR', number='0104')
    # Retracted duty -- excluded.
    insert_flight(conn, event_id='flight-retracted', start=T0 + timedelta(hours=15),
                  departure=iso(T0 + timedelta(hours=15)), arrival=iso(T0 + timedelta(hours=25)),
                  origin='HKG', destination='LHR', number='0105', retracted=1)
    # Superseded duty -- excluded.
    insert_flight(conn, event_id='flight-superseded', start=T0 + timedelta(hours=16),
                  departure=iso(T0 + timedelta(hours=16)), arrival=iso(T0 + timedelta(hours=26)),
                  origin='HKG', destination='LHR', number='0106', superseded_by='flight-window')
    # Duty created inside a pending proposal batch -- not yet effective, excluded.
    insert_flight(conn, event_id='flight-pending', start=T0 + timedelta(hours=17),
                  departure=iso(T0 + timedelta(hours=17)), arrival=iso(T0 + timedelta(hours=27)),
                  origin='HKG', destination='LHR', number='0107', created_in_txn='txn-pending')
    # Immovable Commitment inside the planning window (end_utc payload field).
    insert_event(conn, event_id='commitment-window', track='schedule', title='commitment',
                 start=T0 + timedelta(hours=30),
                 payload={'label': 'simulator session', 'end_utc': iso(T0 + timedelta(hours=33)),
                          'locked': True})
    # Commute roster row (context; Layer 2 applies its own duty vocabulary).
    insert_event(conn, event_id='commute-window', track='schedule', title='commute',
                 start=T0 + timedelta(hours=40),
                 payload={'label': 'hotel to base', 'end_utc': iso(T0 + timedelta(hours=41))})
    # Retracted commute row must never be extracted as an active commute.
    insert_event(conn, event_id='commute-retracted', track='schedule', title='commute',
                 start=T0 + timedelta(hours=42),
                 payload={'label': 'old commute', 'end_utc': iso(T0 + timedelta(hours=43))},
                 retracted=1)
    # Commitment inside the tail window.
    insert_event(conn, event_id='commitment-tail', track='schedule', title='commitment',
                 start=T0 + timedelta(hours=125),
                 payload={'label': 'medical check', 'end_utc': iso(T0 + timedelta(hours=127))})
    conn.commit()
    conn.close()


@pytest.fixture()
def source_db(tmp_path):
    path = tmp_path / 'source.db'
    build_source_db(str(path))
    return path


ANCHOR = {'scenario_id': 'synthetic-window', 'reference_time_utc': iso(T0),
          'route_family': 'HKG-LHR', 'frozen_moment': 'T', 'description': 'synthetic anchor'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def db_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_extractor_rejects_sha256_mismatch(source_db, tmp_path):
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='SHA256'):
        extract_fixtures(source_db, output_dir=out, expected_sha256='0' * 64, anchors=[ANCHOR])


def test_extractor_does_not_mutate_source(source_db, tmp_path):
    before = hashlib.sha256(source_db.read_bytes()).hexdigest()
    extract_fixtures(source_db, output_dir=tmp_path / 'out', anchors=[ANCHOR], expected_sha256=db_sha(source_db))
    assert hashlib.sha256(source_db.read_bytes()).hexdigest() == before


def test_extractor_read_only_connection_rejects_writes(source_db):
    # The extractor's connection must be opened read-only: writes raise.
    from rooster_eval.ablation.extractor import open_read_only
    conn = open_read_only(source_db)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO sleep_profiles VALUES ('X', '{}', 'now')")
    finally:
        conn.close()


def test_extractor_visibility_and_windows(source_db, tmp_path):
    out = tmp_path / 'out'
    paths = extract_fixtures(source_db, output_dir=out, anchors=[ANCHOR],
                             expected_sha256=db_sha(source_db))
    assert [p.name for p in paths] == ['synthetic-window.json']
    fixture = load(paths[0])
    assert fixture['schema_version'] == SCENARIO_SCHEMA_VERSION
    assert fixture['reference_time_utc'] == iso(T0)
    assert fixture['horizon_hours'] == 120.0

    history_ids = [event['id'] for event in fixture['history']]
    assert history_ids == ['sleep-visible']          # ongoing + future hidden

    duty_ids = [event['id'] for event in fixture['duties']]
    # window duty, locked commitment and commute context (all schedule rows
    # carrying an end), plus the crossing duty. Sorted by start time.
    assert duty_ids == ['flight-window', 'commitment-window', 'commute-window',
                        'flight-crossing']
    commitment = next(event for event in fixture['duties']
                      if event['id'] == 'commitment-window')
    assert commitment['kind'] == 'commitment' and commitment['label'] == 'simulator session'
    commute = next(event for event in fixture['duties'] if event['id'] == 'commute-window')
    assert commute['kind'] == 'commute'

    tail_ids = [event['id'] for event in fixture['tail_window']['duties']]
    # crossing duty, tail duty and the tail commitment (sorted by start)
    assert tail_ids == ['flight-crossing', 'flight-tail', 'commitment-tail']
    assert fixture['tail_window']['start_utc'] == iso(T0 + timedelta(hours=120))
    assert fixture['tail_window']['end_utc'] == iso(T0 + timedelta(hours=144))

    assert fixture['profile']['home_timezone'] == 'Asia/Hong_Kong'
    assert fixture['source']['db_sha256'] == hashlib.sha256(source_db.read_bytes()).hexdigest()


def test_extractor_planner_view_never_sees_tail_roster(source_db, tmp_path):
    paths = extract_fixtures(source_db, output_dir=tmp_path / 'out', anchors=[ANCHOR], expected_sha256=db_sha(source_db))
    fixture = load(paths[0])
    tail_start = datetime.fromisoformat(fixture['tail_window']['start_utc'].replace('Z', '+00:00'))
    for event in fixture['duties']:
        start = datetime.fromisoformat(event['start_utc'].replace('Z', '+00:00'))
        assert start < tail_start


def test_extractor_is_deterministic(source_db, tmp_path):
    first = extract_fixtures(source_db, output_dir=tmp_path / 'a', anchors=[ANCHOR], expected_sha256=db_sha(source_db))[0].read_bytes()
    second = extract_fixtures(source_db, output_dir=tmp_path / 'b', anchors=[ANCHOR], expected_sha256=db_sha(source_db))[0].read_bytes()
    assert first == second
    fixture = json.loads(first)
    payload = {k: v for k, v in fixture.items() if k != 'fixture_sha256'}
    assert fixture['fixture_sha256'] == hashlib.sha256(canonical_bytes(payload)).hexdigest()
    assert fixture_fingerprint(load(tmp_path / 'a' / 'synthetic-window.json')) == \
        fixture['fixture_sha256']


def test_extractor_fingerprint_detects_tampering(source_db, tmp_path):
    paths = extract_fixtures(source_db, output_dir=tmp_path / 'out', anchors=[ANCHOR], expected_sha256=db_sha(source_db))
    fixture = load(paths[0])
    fixture['duties'][0]['start_utc'] = iso(T0 + timedelta(hours=99))
    assert fixture_fingerprint(fixture) != fixture['fixture_sha256']


def test_extract_commutes_read_only_and_verified(source_db):
    before = db_sha(source_db)
    commutes = extract_commutes(source_db, expected_sha256=before)
    assert [event['id'] for event in commutes] == ['commute-window']
    assert commutes[0]['kind'] == 'commute'
    assert (commutes[0]['start_utc'], commutes[0]['end_utc']) == (
        iso(T0 + timedelta(hours=40)), iso(T0 + timedelta(hours=41)))
    assert db_sha(source_db) == before
    with pytest.raises(ValueError, match='SHA256'):
        extract_commutes(source_db, expected_sha256='0' * 64)


def test_inject_commutes_by_horizon_and_tail_window():
    base = {
        'scenario_id': 'synthetic-window',
        'reference_time_utc': iso(T0),
        'horizon_hours': 120.0,
        'history': [{'id': 'history-keep', 'kind': 'sleep_actual',
                     'start_utc': iso(T0 - timedelta(hours=8)),
                     'end_utc': iso(T0 - timedelta(hours=1))}],
        'duties': [{'id': 'duty-keep', 'kind': 'duty',
                    'start_utc': iso(T0 + timedelta(hours=10)),
                    'end_utc': iso(T0 + timedelta(hours=11))}],
        'tail_window': {'start_utc': iso(T0 + timedelta(hours=120)),
                        'end_utc': iso(T0 + timedelta(hours=144)), 'duties': []},
        'provenance': {},
    }
    commutes = [
        {'id': 'commute-horizon', 'kind': 'commute',
         'start_utc': iso(T0 + timedelta(hours=20)),
         'end_utc': iso(T0 + timedelta(hours=21)), 'timezone': 'UTC'},
        {'id': 'commute-crossing', 'kind': 'commute',
         'start_utc': iso(T0 + timedelta(hours=119)),
         'end_utc': iso(T0 + timedelta(hours=121)), 'timezone': 'UTC'},
        {'id': 'commute-tail', 'kind': 'commute',
         'start_utc': iso(T0 + timedelta(hours=125)),
         'end_utc': iso(T0 + timedelta(hours=126)), 'timezone': 'UTC'},
        {'id': 'commute-outside', 'kind': 'commute',
         'start_utc': iso(T0 + timedelta(hours=150)),
         'end_utc': iso(T0 + timedelta(hours=151)), 'timezone': 'UTC'},
    ]
    updated = inject_commutes(base, commutes, source_sha256='abc123')
    assert [event['id'] for event in updated['duties']] == [
        'duty-keep', 'commute-horizon', 'commute-crossing']
    assert [event['id'] for event in updated['tail_window']['duties']] == [
        'commute-crossing', 'commute-tail']
    assert updated['history'] == base['history']
    assert updated['provenance']['commute_event_count'] == 2
    assert updated['provenance']['commute_tail_count'] == 2
    assert updated['provenance']['commute_source_db_sha256'] == 'abc123'
    assert updated['fixture_sha256'] == fixture_fingerprint(updated)
    # Deterministic canonical serialization.
    again = inject_commutes(base, commutes, source_sha256='abc123')
    assert canonical_bytes(updated) == canonical_bytes(again)


def test_default_source_sha256_is_pinned():
    assert DEFAULT_SOURCE_SHA256 == ('8406095cbe290bf4ed0d084abac10849e98c1a7a88c61141fd6c7a16567b094a')
