"""Regression checks for ambiguous environmental resources."""
from datetime import timedelta
from app.sleep_model.light import light_at
from tests.test_sleep_model_v2 import NOW,iso


def test_a7_ambiguous_environment_resources_are_not_an_observed_location():
    home={'id':'home','kind':'environment','location':'home','timezone':'UTC',
          'start_utc':iso(NOW),'end_utc':iso(NOW+timedelta(hours=1))}
    plane=dict(home,id='plane',location='aircraft')
    profile={'home_timezone':'UTC'}
    a=light_at(NOW,False,[home,plane],profile)
    b=light_at(NOW,False,[plane,home],profile)
    assert a==b==(100.,'assumed_location_unknown')
    explicit=dict(plane,id='actual-location',kind='location')
    assert light_at(NOW,False,[home,plane,explicit],profile)==(50.,'assumed_aircraft')
