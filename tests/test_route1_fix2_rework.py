"""Regression checks for the circadian phase baseline contract."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from app.sleep_model.contracts import physiological_configuration
from app.sleep_model.entrainment import entrained_baseline
from app.sleep_model.literature import circadian_phase_offset_hours

UTC = timezone.utc


def test_circadian_phase_offset_uses_named_baseline_fields():
    profile = {'home_timezone': 'UTC', 'habit_bed_local': '23:00', 'habit_wake_local': '07:00'}
    real_baseline = entrained_baseline(profile, physiological_configuration())
    # A non-indexable namespace exposing only the named EntrainedBaseline fields
    # proves circadian_phase_offset_hours does not rely on positional indexing.
    named_only = SimpleNamespace(
        cbtmin_local_hour=real_baseline.cbtmin_local_hour,
        orbit=real_baseline.orbit,
    )
    hour, x, xc = real_baseline.orbit[0]
    instant = datetime(2000, 1, 1, tzinfo=UTC) + timedelta(hours=float(hour))
    offset = circadian_phase_offset_hours(x, xc, instant, home_timezone='UTC', baseline=named_only)
    assert abs(offset) < 1e-6
