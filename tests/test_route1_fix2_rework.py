"""Fix 2 rework regressions (R2 Spec review of PR #6, blockers 1-2 + cleanups).

Blocker 1 (R2 Spec #1 -- Specs 1, 5, 6): cross-timezone soft evaluation must
use the exact same resolved timezone frame (eval_tz) for both delta_phi and
sleep_feasibility local clock t_local, so proposals without an explicit
``timezone`` field that fall under a destination ``location``/``environment``
span produce identical circadian phase and soft metrics to proposals with an
explicit destination ``timezone``.

Blocker 2 (R2 Spec #2 -- Specs 5, 6): UMP soft feasibility (continuous SOL,
spontaneous sleep duration, truncation deficit, cliff margin) must genuinely
participate in and soften reactive_review feasibility verdicts -- softening
legacy DBB84 hard-threshold failures when UMP metrics are physiologically
acceptable, and directly driving ``feasible = False`` when UMP judges severe
physiological infeasibility.
"""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from app.planning import reactive_review
from app.planning.sleep_feasibility import (SOFT_LATENCY_INFEASIBLE_MINUTES,
                                            SOFT_SEVERE_TRUNCATION_HOURS,
                                            assess_soft_feasibility)
from app.sleep_model.contracts import physiological_configuration
from app.sleep_model.entrainment import entrained_baseline
from app.sleep_model.literature import circadian_phase_offset_hours
from tests.test_route1_fix1_rework import habit_snapshot, iso, opportunity, travel_snapshot

UTC = timezone.utc


# ---------------------------------------------------------------------------
# Blocker 1 -- cross-timezone frame consistency when proposal omits timezone
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('destination_zone,dest_local_hour', [
    pytest.param('Europe/London', 23, id='shanghai-to-london-omitted-tz'),
    pytest.param('America/Los_Angeles', 23, id='shanghai-to-la-omitted-tz'),
])
def test_cross_timezone_omitted_proposal_timezone_matches_explicit_destination_frame(
    destination_zone, dest_local_hour
):
    now = datetime(2027, 1, 10, 6, 0, tzinfo=UTC)
    snapshot = travel_snapshot(destination_zone, now=now)
    # Place the sleep opportunity in the destination hotel span (> now + 7h).
    dest_tz = ZoneInfo(destination_zone)
    arrival_utc = now + timedelta(hours=7)
    arrival_local = arrival_utc.astimezone(dest_tz)
    onset_local = arrival_local.replace(hour=dest_local_hour, minute=0, second=0, microsecond=0)
    if onset_local <= arrival_local:
        onset_local += timedelta(days=1)
    onset_utc = onset_local.astimezone(UTC)
    end_utc = onset_utc + timedelta(hours=8)
    window = (iso(now), iso(end_utc + timedelta(hours=6)))

    block_explicit = {
        'id': 'dest-night', 'start_utc': iso(onset_utc), 'end_utc': iso(end_utc),
        'timezone': destination_zone, 'environment_id': 'hotel', 'role': 'main',
    }
    block_omitted = {
        'id': 'dest-night', 'start_utc': iso(onset_utc), 'end_utc': iso(end_utc),
        'environment_id': 'hotel', 'role': 'main',
    }

    explicit_res = reactive_review.review(snapshot, [block_explicit], window)
    omitted_res = reactive_review.review(snapshot, [block_omitted], window)

    exp_row = explicit_res['soft_feasibility']['proposals'][0]
    omt_row = omitted_res['soft_feasibility']['proposals'][0]

    assert omt_row['evaluation_timezone'] == destination_zone
    assert omt_row['onset_clock_hours'] == pytest.approx(float(dest_local_hour), abs=1e-6)
    assert omt_row['onset_clock_hours'] == pytest.approx(exp_row['onset_clock_hours'], abs=1e-9)
    assert omt_row['phase_offset_hours'] == pytest.approx(exp_row['phase_offset_hours'], abs=1e-9)

    # Physical circadian clock t_circ = (t_local + delta_phi) mod 24 is strictly identical.
    t_circ_explicit = (exp_row['onset_clock_hours'] + exp_row['phase_offset_hours']) % 24.0
    t_circ_omitted = (omt_row['onset_clock_hours'] + omt_row['phase_offset_hours']) % 24.0
    assert t_circ_omitted == pytest.approx(t_circ_explicit, abs=1e-9)

    for key in ('sleep_latency_minutes', 'spontaneous_sleep_duration_hours',
                'truncation_deficit_hours', 'cliff_margin_hours', 'soft_score',
                'soft_grade'):
        assert omt_row[key] == pytest.approx(exp_row[key], abs=1e-9) if isinstance(exp_row[key], float) else omt_row[key] == exp_row[key]
    assert omitted_res['soft_advisories'] == explicit_res['soft_advisories']


# ---------------------------------------------------------------------------
# Blocker 2 -- UMP soft feasibility softens legacy DBB84 hard thresholds
#              and directly drives infeasibility on severe physiological risk
# ---------------------------------------------------------------------------

def test_legacy_onset_pressure_failure_is_softened_when_ump_sol_is_acceptable():
    # Anchor at 02:00 UTC after a short wake since 22:00 UTC (a 4 h wake gap
    # into the circadian low at 03:00 UTC): DBB84 homeostatic pressure S is
    # below the 0.40 hard onset threshold, yet UMP predicts short SOL (< 15 min)
    # and viable spontaneous sleep duration at the circadian trough.
    now = datetime(2027, 1, 6, 2, 0, tzinfo=UTC)
    events = [
        {'id': 'sleep-prev-1', 'kind': 'sleep_actual',
         'start_utc': iso(datetime(2027, 1, 4, 23, 0, tzinfo=UTC)),
         'end_utc': iso(datetime(2027, 1, 5, 7, 0, tzinfo=UTC)),
         'source': 'synthetic_observation', 'episode_id': 'ep-1'},
        {'id': 'sleep-eve', 'kind': 'sleep_actual',
         'start_utc': iso(datetime(2027, 1, 5, 16, 0, tzinfo=UTC)),
         'end_utc': iso(datetime(2027, 1, 5, 22, 0, tzinfo=UTC)),
         'source': 'synthetic_observation', 'episode_id': 'ep-2'},
        {'id': 'home', 'kind': 'environment', 'location': 'home',
         'availability': 'available', 'confirmed': True, 'timezone': 'UTC',
         'start_utc': iso(now - timedelta(days=5)),
         'end_utc': iso(now + timedelta(days=2))},
    ]
    snapshot = {
        'snapshot_id': 'fix2-soften-onset', 'revision': 1,
        'now_utc': iso(now), 'horizon_end_utc': iso(now + timedelta(days=2)),
        'profile': {'home_timezone': 'UTC', 'habit_bed_local': '23:00',
                    'habit_wake_local': '07:00', 'sleep_need_hours': 8},
        'initial_state': {}, 'events': events,
    }
    # Proposed sleep 03:00-09:00 UTC (6 h at circadian trough, matching ~6.75 h natural sleep).
    onset = datetime(2027, 1, 6, 3, 0, tzinfo=UTC)
    block = opportunity(onset, onset + timedelta(hours=6), identifier='circadian-low-sleep')
    result = reactive_review.review(snapshot, [block], (iso(now), iso(now + timedelta(days=1))))

    # Confirm legacy DBB84 hard threshold actually fired on this proposal.
    legacy_types = {i['type'] for i in result['legacy_hard_issues']}
    assert 'sleep_onset_pressure_low' in legacy_types

    # UMP soft evaluation shows acceptable SOL and non-infeasible grade -> softened!
    row = result['soft_feasibility']['proposals'][0]
    assert row['sleep_latency_minutes'] < SOFT_LATENCY_INFEASIBLE_MINUTES
    assert row['soft_grade'] != 'infeasible'
    assert result['feasible'] is True
    assert not any(i['type'] == 'sleep_onset_pressure_low' for i in result['issues'])

    softened = [a for a in result['soft_advisories'] if a['type'] == 'softened_pressure_threshold']
    assert softened
    assert softened[0]['legacy_rule'] == 'sleep_onset_pressure_low'
    assert softened[0]['sol_minutes'] == pytest.approx(row['sleep_latency_minutes'])
    assert softened[0]['spontaneous_duration_hours'] == row['spontaneous_sleep_duration_hours']


def test_legacy_maintenance_pressure_failure_is_softened_when_ump_is_acceptable():
    # Habitual 23:00 onset after 16 h awake, planned for 11 h (23:00-10:00):
    # DBB84 end-of-sleep pressure dips below 0.05 (maintenance failure), while
    # UMP SOL (~6 min) and spontaneous duration (~7 h) are completely healthy.
    now = datetime(2027, 1, 5, 12, 0, tzinfo=UTC)
    snapshot = habit_snapshot(now=now)
    onset = datetime(2027, 1, 5, 23, 0, tzinfo=UTC)
    block = opportunity(onset, onset + timedelta(hours=11), identifier='long-night')
    result = reactive_review.review(snapshot, [block], (iso(now), iso(now + timedelta(days=1))))

    legacy_types = {i['type'] for i in result['legacy_hard_issues']}
    assert 'sleep_maintenance_pressure_low' in legacy_types

    row = result['soft_feasibility']['proposals'][0]
    assert row['soft_grade'] != 'infeasible'
    assert result['feasible'] is True
    assert not any(i['type'] == 'sleep_maintenance_pressure_low' for i in result['issues'])
    assert any(a['type'] == 'softened_pressure_threshold'
               and a['legacy_rule'] == 'sleep_maintenance_pressure_low'
               for a in result['soft_advisories'])


def test_ump_infeasible_wmz_high_sol_drives_review_infeasible():
    # Well-rested person attempting to sleep in the evening wake-maintenance
    # zone right after a daytime recovery sleep ending at 22:00: under the
    # Issue #13 clock calibration the C(t) trough (WMZ) sits at ~22:30 local,
    # so the 22:30 UTC attempt lands on it with a just-woken (low-S) state:
    # UMP SOL exceeds SOFT_LATENCY_INFEASIBLE_MINUTES (> 30 min) and drives
    # feasible = False with continuous metrics on the issue.
    now = datetime(2027, 1, 5, 22, 0, tzinfo=UTC)
    events = [
        {'id': 'sleep-prev', 'kind': 'sleep_actual',
         'start_utc': iso(datetime(2027, 1, 4, 23, 0, tzinfo=UTC)),
         'end_utc': iso(datetime(2027, 1, 5, 7, 0, tzinfo=UTC)),
         'source': 'synthetic_observation', 'episode_id': 'ep-1'},
        {'id': 'sleep-day', 'kind': 'sleep_actual',
         'start_utc': iso(datetime(2027, 1, 5, 15, 0, tzinfo=UTC)),
         'end_utc': iso(datetime(2027, 1, 5, 22, 0, tzinfo=UTC)),
         'source': 'synthetic_observation', 'episode_id': 'ep-2'},
        {'id': 'home', 'kind': 'environment', 'location': 'home',
         'availability': 'available', 'confirmed': True, 'timezone': 'UTC',
         'start_utc': iso(now - timedelta(days=5)),
         'end_utc': iso(now + timedelta(days=2))},
    ]
    snapshot = {
        'snapshot_id': 'fix2-wmz-infeasible', 'revision': 1,
        'now_utc': iso(now), 'horizon_end_utc': iso(now + timedelta(days=2)),
        'profile': {'home_timezone': 'UTC', 'habit_bed_local': '23:00',
                    'habit_wake_local': '07:00', 'sleep_need_hours': 8},
        'initial_state': {}, 'events': events,
    }
    onset = datetime(2027, 1, 5, 22, 30, tzinfo=UTC)
    block = opportunity(onset, onset + timedelta(hours=2), identifier='wmz-block')
    result = reactive_review.review(snapshot, [block], (iso(now), iso(now + timedelta(days=1))))

    row = result['soft_feasibility']['proposals'][0]
    assert row['sleep_latency_minutes'] > SOFT_LATENCY_INFEASIBLE_MINUTES
    assert row['soft_grade'] == 'infeasible'
    assert result['soft_feasibility']['soft_feasible'] is False
    assert result['feasible'] is False

    sol_issues = [i for i in result['issues'] if i['type'] == 'soft_onset_latency']
    assert sol_issues
    issue = sol_issues[0]
    assert issue['sol_minutes'] == pytest.approx(row['sleep_latency_minutes'])
    assert issue['spontaneous_duration_hours'] == row['spontaneous_sleep_duration_hours']
    assert issue['truncation_deficit_hours'] == row['truncation_deficit_hours']
    assert issue['cliff_margin_hours'] == row['cliff_margin_hours']


def test_ump_severe_truncation_drives_review_infeasible_even_when_legacy_dbb84_passes():
    # Habitual 23:00 onset after 16 h awake, but truncated to only 3.0 h
    # (23:00-02:00 UTC): DBB84 onset & maintenance both pass, yet UMP predicts
    # ~7 h natural sleep -> truncation_deficit >= 3.0 h drives feasible = False.
    now = datetime(2027, 1, 5, 12, 0, tzinfo=UTC)
    snapshot = habit_snapshot(now=now)
    onset = datetime(2027, 1, 5, 23, 0, tzinfo=UTC)
    block = opportunity(onset, onset + timedelta(hours=3), identifier='severely-truncated')
    result = reactive_review.review(snapshot, [block], (iso(now), iso(now + timedelta(days=1))))

    assert result['legacy_hard_issues'] == []
    row = result['soft_feasibility']['proposals'][0]
    assert row['truncation_deficit_hours'] >= SOFT_SEVERE_TRUNCATION_HOURS
    assert row['soft_grade'] == 'infeasible'
    assert result['feasible'] is False

    trunc_issues = [i for i in result['issues'] if i['type'] == 'soft_truncation_deficit']
    assert trunc_issues
    issue = trunc_issues[0]
    assert issue['sol_minutes'] == pytest.approx(row['sleep_latency_minutes'])
    assert issue['spontaneous_duration_hours'] == pytest.approx(row['spontaneous_sleep_duration_hours'])
    assert issue['truncation_deficit_hours'] == pytest.approx(row['truncation_deficit_hours'])
    assert issue['cliff_margin_hours'] == row['cliff_margin_hours']


# ---------------------------------------------------------------------------
# Small cleanup checks (R2 Standards)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Fix 3 -- preserve unknown feasibility (None) when model_unavailable occurs
#          after compute() succeeds and UMP soft evaluation runs cleanly
# ---------------------------------------------------------------------------

def test_model_unavailable_preserves_unknown_feasibility_when_ump_has_no_hard_failure(monkeypatch):
    def _boom(*args, **kwargs):
        raise ValueError('simulated deficit failure')

    monkeypatch.setattr(reactive_review, 'check_sleep_deficit', _boom)

    now = datetime(2027, 1, 5, 12, 0, tzinfo=UTC)
    snapshot = habit_snapshot(now=now)
    onset = datetime(2027, 1, 5, 23, 0, tzinfo=UTC)
    block = opportunity(onset, onset + timedelta(hours=8), identifier='normal-night')
    result = reactive_review.review(snapshot, [block], (iso(now), iso(now + timedelta(days=1))))

    assert result.get('model_unavailable') == 'simulated deficit failure'
    assert 'soft_feasibility' in result
    assert result['feasible'] is None


def test_model_unavailable_still_reports_infeasible_when_ump_finds_hard_failure(monkeypatch):
    def _boom(*args, **kwargs):
        raise ValueError('simulated deficit failure')

    monkeypatch.setattr(reactive_review, 'check_sleep_deficit', _boom)

    now = datetime(2027, 1, 5, 12, 0, tzinfo=UTC)
    snapshot = habit_snapshot(now=now)
    onset = datetime(2027, 1, 5, 23, 0, tzinfo=UTC)
    block = opportunity(onset, onset + timedelta(hours=3), identifier='severely-truncated')
    result = reactive_review.review(snapshot, [block], (iso(now), iso(now + timedelta(days=1))))

    assert result.get('model_unavailable') == 'simulated deficit failure'
    assert 'soft_feasibility' in result
    assert any(i['type'] == 'soft_truncation_deficit' for i in result['issues'])
    assert result['feasible'] is False
