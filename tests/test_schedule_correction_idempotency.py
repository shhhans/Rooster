"""Unit tests for the schedule-track content idempotency contract.

The frozen contract (ROOSTER-TIMELINE-CORE) rules that ``correct`` evaluates
content idempotency BEFORE superseded/retracted state checks. Content covers
(occurred_at_utc, status, title, payload) plus the flight duty boundaries
(``duty_start_utc`` / ``duty_end_utc``) persisted in dedicated columns.

These tests exercise ``ScheduleTrack`` / ``EventStore`` directly on a hermetic
tmp_path database, complementing the black-box validation suite.
"""

from datetime import datetime, timedelta, timezone

import pytest

from app.domain.timeline.errors import EventAlreadySupersededError
from app.domain.timeline.models import ScheduleEvent
from app.domain.timeline.schedule_track import ScheduleTrack
from app.domain.timeline.store import EventStore
from app.services.timeline_service import TimelineService


FLIGHT_PAYLOAD = {
    "origin": "HKG",
    "destination": "SYD",
    "departure": "2027-01-03T02:00:00Z",
    "arrival": "2027-01-03T11:00:00Z",
    "duty_start_utc": "2027-01-03T01:00:00Z",
    "duty_end_utc": "2027-01-03T12:00:00Z",
}

DUTY_START = datetime(2027, 1, 3, 1, 0, tzinfo=timezone.utc)
DUTY_END = datetime(2027, 1, 3, 12, 0, tzinfo=timezone.utc)

# 2027-01-03T10:30 Asia/Hong_Kong == 2027-01-03T02:30Z
CORRECTION_OCCURRED_UTC = datetime(2027, 1, 3, 2, 30, tzinfo=timezone.utc)


def _make_service(tmp_path):
    return TimelineService(str(tmp_path / "idempotency.db"))


def _ingest_flight(service, dedupe, payload_overrides=None):
    payload = dict(FLIGHT_PAYLOAD)
    payload.update(payload_overrides or {})
    return service.ingest_schedule_event(
        user_id="Eva",
        dedupe_key=dedupe,
        occurred_at="2027-01-03T10:00:00",
        timezone="Asia/Hong_Kong",
        source="system",
        status="planned",
        title="flight",
        payload=payload,
    )


def _correct_flight(service, event_id, payload):
    return service.correct_schedule_event(
        event_id=event_id,
        occurred_at="2027-01-03T10:30:00",
        timezone="Asia/Hong_Kong",
        status="occurred",
        title="flight",
        payload=payload,
    )


def _make_target(store):
    """Insert a plain flight target event the corrections hang off."""
    store.insert(
        ScheduleEvent(
            event_id="t1",
            track="schedule",
            user_id="Eva",
            dedupe_key="dk-t1",
            occurred_at_utc=datetime(2027, 1, 3, 2, 0, tzinfo=timezone.utc),
            local_time="2027-01-03T10:00:00",
            timezone="Asia/Hong_Kong",
            source="system",
            status="planned",
            title="flight",
            payload=dict(FLIGHT_PAYLOAD),
            created_at=datetime(2026, 12, 31, tzinfo=timezone.utc),
            updated_at=datetime(2026, 12, 31, tzinfo=timezone.utc),
        )
    )


class TestFlightCorrectionIdempotency:
    """Service-level idempotency behavior for flight corrections."""

    @pytest.fixture()
    def service(self, tmp_path):
        svc = _make_service(tmp_path)
        yield svc
        svc.close()

    def test_identical_resubmission_returns_existing(self, service):
        orig = _ingest_flight(service, "flt-1")
        c1 = _correct_flight(service, orig.event_id, FLIGHT_PAYLOAD)
        c2 = _correct_flight(service, orig.event_id, FLIGHT_PAYLOAD)
        # Same persisted successor is returned unchanged (c2 is the re-read
        # stored row, so timestamps match the persisted second-precision
        # values rather than the in-memory insert instant).
        assert c2.event_id == c1.event_id
        assert c2.created_at == service.store.get_by_id(c1.event_id).created_at
        assert service.store.get_by_id(orig.event_id).superseded_by == c1.event_id
        assert c1.duty_start_utc == DUTY_START
        assert c1.duty_end_utc == DUTY_END

    def test_partial_duty_fields_idempotent(self, service):
        # A flight payload with only duty_start_utc: duty_end stays None on
        # both ingest and correction, so repeated identical corrections must
        # still dedupe to one successor.
        orig = _ingest_flight(service, "flt-2", {"duty_end_utc": None})
        payload = {k: v for k, v in FLIGHT_PAYLOAD.items() if k != "duty_end_utc"}
        c1 = _correct_flight(service, orig.event_id, payload)
        c2 = _correct_flight(service, orig.event_id, payload)
        assert c2.event_id == c1.event_id
        assert c1.duty_start_utc == DUTY_START
        assert c1.duty_end_utc is None

    def test_different_duty_boundaries_do_not_match(self, service):
        # Content idempotency must be sensitive to duty boundaries: a second,
        # different correction against the same (now superseded) target is
        # rejected as EVENT_ALREADY_SUPERSEDED — it must NOT be swallowed by a
        # false-positive match on the first correction.
        orig = _ingest_flight(service, "flt-3")
        c1 = _correct_flight(service, orig.event_id, FLIGHT_PAYLOAD)
        changed = dict(FLIGHT_PAYLOAD, duty_end_utc="2027-01-03T13:00:00Z")
        with pytest.raises(EventAlreadySupersededError) as ei:
            _correct_flight(service, orig.event_id, changed)
        assert c1.event_id in str(ei.value)

    def test_non_flight_corrections_ignore_duty_columns(self, service):
        # Non-flight events keep duty columns NULL; plain corrections must
        # remain idempotent without any duty arguments in play.
        orig = service.ingest_schedule_event(
            user_id="Eva",
            dedupe_key="plain-1",
            occurred_at="2027-01-03T10:00:00",
            timezone="Asia/Hong_Kong",
            source="manual",
            status="planned",
            title="Pre-flight rest",
            payload={"flight": "CA981"},
        )
        correction = dict(
            occurred_at="2027-01-03T11:00:00",
            timezone="Asia/Hong_Kong",
            status="planned",
            title="Pre-flight rest",
            payload={"flight": "CA981"},
        )
        c1 = service.correct_schedule_event(event_id=orig.event_id, **correction)
        c2 = service.correct_schedule_event(event_id=orig.event_id, **correction)
        assert c2.event_id == c1.event_id
        assert c1.duty_start_utc is None and c1.duty_end_utc is None


class TestGetExistingCorrectionContract:
    """Direct store-level contract for the duty-aware matching."""

    @pytest.fixture()
    def track(self, tmp_path):
        store = EventStore(str(tmp_path / "store.db"))
        _make_target(store)
        yield ScheduleTrack(store)
        store.close()

    def test_matches_duty_boundaries(self, track):
        track.correct(
            "t1", "2027-01-03T10:30:00", "Asia/Hong_Kong", "occurred", "flight",
            FLIGHT_PAYLOAD,
        )
        match = track.store.get_existing_correction(
            target_event_id="t1",
            occurred_at_utc=CORRECTION_OCCURRED_UTC,
            status="occurred",
            title="flight",
            payload=FLIGHT_PAYLOAD,
            duty_start_utc=DUTY_START,
            duty_end_utc=DUTY_END,
        )
        assert match is not None

    def test_rejects_mismatched_duty_end(self, track):
        track.correct(
            "t1", "2027-01-03T10:30:00", "Asia/Hong_Kong", "occurred", "flight",
            FLIGHT_PAYLOAD,
        )
        match = track.store.get_existing_correction(
            target_event_id="t1",
            occurred_at_utc=CORRECTION_OCCURRED_UTC,
            status="occurred",
            title="flight",
            payload=FLIGHT_PAYLOAD,
            duty_start_utc=DUTY_START,
            duty_end_utc=DUTY_END + timedelta(hours=1),
        )
        assert match is None

    def test_rejects_none_against_set_duty(self, track):
        track.correct(
            "t1", "2027-01-03T10:30:00", "Asia/Hong_Kong", "occurred", "flight",
            FLIGHT_PAYLOAD,
        )
        match = track.store.get_existing_correction(
            target_event_id="t1",
            occurred_at_utc=CORRECTION_OCCURRED_UTC,
            status="occurred",
            title="flight",
            payload=FLIGHT_PAYLOAD,
        )
        assert match is None

    def test_equivalent_instant_in_other_timezone_matches(self, track):
        # Duty instants are normalized to UTC before comparison: a candidate
        # expressed in another timezone that denotes the same instant matches.
        track.correct(
            "t1", "2027-01-03T10:30:00", "Asia/Hong_Kong", "occurred", "flight",
            FLIGHT_PAYLOAD,
        )
        hkt = timezone(timedelta(hours=8))
        match = track.store.get_existing_correction(
            target_event_id="t1",
            occurred_at_utc=CORRECTION_OCCURRED_UTC,
            status="occurred",
            title="flight",
            payload=FLIGHT_PAYLOAD,
            duty_start_utc=datetime(2027, 1, 3, 9, 0, tzinfo=hkt),
            duty_end_utc=datetime(2027, 1, 3, 20, 0, tzinfo=hkt),
        )
        assert match is not None
