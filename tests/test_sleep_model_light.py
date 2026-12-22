"""Unit tests for the declared photopic scenarios in ``app/sleep_model/light.py``.

``light_at`` resolves the photopic illuminance for one instant from declared
events only (a measured observation wins; otherwise fixed environmental
priors: sleep dark, aircraft cabin, indoor activity, home/hotel indoor day vs
night, unknown location). All instants are synthetic UTC.
"""

import math
from datetime import datetime, timedelta, timezone

import pytest

from app.sleep_model.light import INDOOR_ACTIVITY_LUX, light_at

UTC = timezone.utc


def _event(kind, start, end, **extra):
    return dict(id=f'{kind}-{start.hour}', kind=kind, start_utc=start.isoformat().replace('+00:00', 'Z'),
                end_utc=end.isoformat().replace('+00:00', 'Z'), **extra)


def _span(hour, length=2):
    start = datetime(2027, 1, 3, hour, tzinfo=UTC)
    return start, start + timedelta(hours=length)


def _at(hour):
    return datetime(2027, 1, 3, hour, tzinfo=UTC)


class TestObservedLight:
    def test_measured_photopic_observation_wins(self):
        start, end = _span(10)
        events = [_event('light', start, end, lux=380.0)]
        lux, source = light_at(_at(11), False, events, {})
        assert lux == 380.0 and source == 'observed'

    def test_negative_measurement_rejected(self):
        start, end = _span(10)
        events = [_event('light', start, end, lux=-1.0)]
        with pytest.raises(ValueError):
            light_at(_at(11), False, events, {})

    def test_non_finite_measurement_rejected(self):
        start, end = _span(10)
        events = [_event('light', start, end, lux=float('nan'))]
        with pytest.raises(ValueError):
            light_at(_at(11), False, events, {})

    def test_non_photopic_metric_is_not_used(self):
        start, end = _span(10)
        events = [_event('light', start, end, lux=380.0, metric='melanopic_edc')]
        lux, source = light_at(_at(11), False, events, {})
        assert source != 'observed'


class TestSleepAndAircraft:
    def test_asleep_is_dark(self):
        lux, source = light_at(_at(3), True, [], {})
        assert lux == 0.0 and source == 'assumed_dark'

    def test_aircraft_location(self):
        start, end = _span(10)
        events = [_event('location', start, end, location='aircraft', timezone='UTC')]
        lux, source = light_at(_at(11), False, events, {})
        assert lux == 50.0 and source == 'assumed_aircraft'

    def test_active_flight_implies_cabin_even_without_location(self):
        start, end = _span(10)
        events = [_event('flight', start, end)]
        lux, source = light_at(_at(11), False, events, {})
        assert lux == 50.0 and source == 'assumed_aircraft'

    def test_factor_scales_the_prior(self):
        start, end = _span(10)
        events = [_event('flight', start, end)]
        lux, _ = light_at(_at(11), False, events, {}, factor=0.5)
        assert lux == 25.0


class TestIndoorActivity:
    """The restored indoor-activity illuminance branch (neutral timeline
    event kinds; no planning vocabulary or imports)."""

    @pytest.mark.parametrize('kind', ['duty', 'commute', 'preparation'])
    def test_declared_indoor_activity_uses_work_illuminance(self, kind):
        start, end = _span(10)
        events = [_event(kind, start, end)]
        lux, source = light_at(_at(11), False, events, {})
        assert lux == INDOOR_ACTIVITY_LUX == 150.0
        assert source == 'assumed_work'

    def test_indoor_activity_beats_home_indoor_day_prior(self):
        start, end = _span(12)
        events = [_event('environment', start, end, location='home', timezone='UTC'),
                  _event('duty', _span(10)[0], _span(10)[1])]
        lux, source = light_at(_at(11), False, events, {})
        assert lux == 150.0 and source == 'assumed_work'

    def test_indoor_activity_illuminance_sits_between_cabin_and_home_day(self):
        assert 50.0 < INDOOR_ACTIVITY_LUX < 250.0

    def test_expired_activity_span_does_not_apply(self):
        active_start, active_end = _span(10)
        events = [_event('duty', active_start, active_end)]
        # 14:00 is outside the 10:00-12:00 duty span -> not indoor activity
        lux, source = light_at(_at(14), False, events, {'home_timezone': 'UTC'})
        assert source == 'assumed_location_unknown'


class TestHomeIndoorAndUnknown:
    def test_home_indoor_daytime(self):
        start, end = _span(0, length=23)
        events = [_event('environment', start, end, location='home', timezone='UTC')]
        lux, source = light_at(_at(12), False, events, {})
        assert lux == 250.0 and source == 'assumed_indoor'

    def test_home_indoor_night(self):
        start, end = _span(0, length=23)
        events = [_event('environment', start, end, location='home', timezone='UTC')]
        lux, source = light_at(_at(2), False, events, {})
        assert lux == 50.0 and source == 'assumed_indoor'

    def test_hotel_uses_home_zone_daylight_split(self):
        start, end = _span(0, length=23)
        events = [_event('environment', start, end, location='hotel', timezone='Asia/Hong_Kong')]
        # 12:00 UTC is 20:00 in Hong Kong -> night branch
        lux, source = light_at(_at(12), False, events, {})
        assert lux == 50.0 and source == 'assumed_indoor'

    def test_unknown_or_ambiguous_location(self):
        lux, source = light_at(_at(12), False, [], {})
        assert lux == 100.0 and source == 'assumed_location_unknown'

    def test_ambiguous_locations_fall_back_to_unknown(self):
        start, end = _span(0, length=23)
        events = [_event('environment', start, end, location='home', timezone='UTC'),
                  _event('environment', start, end, location='office', timezone='UTC')]
        lux, source = light_at(_at(12), False, events, {})
        assert lux == 100.0 and source == 'assumed_location_unknown'


def test_ambiguous_environment_resources_are_not_an_observed_location():
    now = _at(12)
    end = now + timedelta(hours=1)
    home = _event('environment', now, end, location='home', timezone='UTC')
    plane = dict(home, id='plane', location='aircraft')
    profile = {'home_timezone': 'UTC'}
    a = light_at(now, False, [home, plane], profile)
    b = light_at(now, False, [plane, home], profile)
    assert a == b == (100., 'assumed_location_unknown')
    explicit = dict(plane, id='actual-location', kind='location')
    assert light_at(now, False, [home, plane, explicit], profile) == (50., 'assumed_aircraft')


def test_all_priors_are_finite_and_nonnegative():
    """Every fixed prior must be a finite, nonnegative photopic lux value."""
    start, end = _span(0, length=24)
    events = [_event('environment', start, end, location='home', timezone='UTC'),
              _event('flight', _span(9)[0], _span(9)[1]),
              _event('duty', _span(11)[0], _span(11)[1])]
    for hour in range(24):
        for asleep in (True, False):
            lux, source = light_at(_at(hour) if hour < 23 else _at(23), asleep, events, {})
            assert math.isfinite(lux) and lux >= 0.0
            assert isinstance(source, str) and source
