"""Behavioral contract tests for the sleep-model v2 design.

The A-number comments map each test to the accepted decisions in
docs/sleep-model-design-decisions.md.  Tests use only synthetic UTC facts.
"""
from datetime import datetime, timedelta, timezone
import math
import re

import numpy as np
import pytest

from app.sleep_model import circadian, homeostat


UTC = timezone.utc
NOW = datetime(2027, 1, 5, 12, tzinfo=UTC)


def iso(value):
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def synthetic_snapshot(*, duty=True):
    """Three complete historical nights, a confirmed home, and an optional duty."""
    events = []
    for days_ago in (3, 2, 1):
        wake = NOW - timedelta(days=days_ago) + timedelta(hours=19)
        events.append({
            "id": f"sleep-{days_ago}", "kind": "sleep_actual",
            "start_utc": iso(wake - timedelta(hours=8)), "end_utc": iso(wake),
            "source": "synthetic_observation", "episode_id": f"episode-{days_ago}",
        })
    events.append({
        "id": "home", "kind": "environment", "location": "home",
        "availability": "available", "confirmed": True, "timezone": "UTC",
        "start_utc": iso(NOW - timedelta(days=4)),
        "end_utc": iso(NOW + timedelta(days=2)),
    })
    if duty:
        events.append({
            "id": "duty-1", "kind": "duty", "start_utc": iso(NOW + timedelta(hours=2)),
            "end_utc": iso(NOW + timedelta(hours=6)), "timezone": "UTC",
        })
    return {
        "snapshot_id": "synthetic-sleep-v2", "revision": 1,
        "now_utc": iso(NOW), "horizon_end_utc": iso(NOW + timedelta(days=2)),
        "profile": {"home_timezone": "UTC", "habit_bed_local": "23:00",
                    "habit_wake_local": "07:00", "sleep_need_hours": 8},
        "initial_state": {}, "events": events,
    }


def opportunity(start, end, *, role="main", identifier="sleep-next"):
    return {"id": identifier, "start_utc": iso(start), "end_utc": iso(end),
            "timezone": "UTC", "environment_id": "home", "role": role}


def evaluate(snapshot, sleep_blocks=None, **kwargs):
    from app.sleep_model.api import compute
    return compute(snapshot, sleep_blocks, **kwargs)


# A1, A15: normalized Process S follows the exact exponential wake/sleep updates.
def test_process_s_uses_exact_hour_scale_updates():
    assert homeostat.advance(.5, 18.2, asleep=False) == pytest.approx(1 - .5 / math.e, abs=1e-12)
    assert homeostat.advance(.5, 4.2, asleep=True) == pytest.approx(.5 / math.e, abs=1e-12)


# A1, A2, A5, A6, A7: Forger99 exposes the coupled oscillator RHS with continuous state.
def test_forger_rhs_is_finite_and_zero_light_has_no_photic_drive():
    state = np.array([.2, -.4, .3])
    actual = circadian.rhs(0.0, state, 0.0)
    expected = np.array([
        np.pi / 12 * state[1],
        np.pi / 12 * (.23 * (state[1] - 4 / 3 * state[1] ** 3)
                      - state[0] * (24 / (.99669 * 24.2)) ** 2),
        60 * (-.0075 * state[2]),
    ])
    assert actual.shape == (3,)
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


# A20, A22, A25, A55, A56, A58, A59, A60, A63: state and prediction are explicit outputs.
def test_evaluation_returns_trace_predictions_and_provenance():
    snap = synthetic_snapshot()
    block = opportunity(NOW + timedelta(hours=10), NOW + timedelta(hours=19))
    result = evaluate(snap, [block], start_utc=iso(NOW), end_utc=iso(NOW + timedelta(days=1)))
    assert result['status'] in {'complete', 'partial'}
    assert result['trace'] and result['predicted_sleep'] and result['provenance']
    for point in result['trace']:
        assert {'time_utc', 'S', 'C', 'inertia', 'asleep', 'x', 'xc', 'n'} <= point.keys()
    assert all('predicted' in str(item).lower() for item in result['predicted_sleep'])


# A25, A38, A58: a sleep opportunity is forecast, not observed sleep.
def test_sleep_opportunity_is_forecast_not_observed_sleep():
    snap = synthetic_snapshot(duty=False)
    block = opportunity(NOW + timedelta(hours=8), NOW + timedelta(hours=16))
    result = evaluate(snap, [block], start_utc=iso(NOW), end_utc=iso(NOW + timedelta(days=1)))
    predicted = result["predicted_sleep"]
    assert len(predicted) == 1
    assert predicted[0]["start_utc"] == block["start_utc"]
    assert predicted[0]["end_utc"] == block["end_utc"]
    assert predicted[0].get("source") != "observed"


# A20, A43, A51, A54: naps affect state consistently and wake inertia remains explicit.
def test_nap_contributes_predicted_sleep_without_role_specific_scoring():
    snap = synthetic_snapshot(duty=False)
    nap = opportunity(NOW + timedelta(hours=3), NOW + timedelta(hours=5), role="nap", identifier="nap-1")
    result = evaluate(snap, [nap], start_utc=iso(NOW), end_utc=iso(NOW + timedelta(hours=8)))
    assert result["predicted_sleep"]
    assert result["predicted_sleep"][0].get("role") == "nap"
    assert any(float(point["inertia"]) > 0 for point in result["trace"]
               if point["time_utc"] > result["predicted_sleep"][0]["end_utc"])


# A33, A45: hard availability conflicts cannot be compensated by a high score.


# A38, A46: structured preferences are reported separately and shortfall stays soft.


# A25, A55, A59, A60: missing duty leaves task-duty burden unknown rather than zero.


# A2, A25, A63: future candidate changes cannot rewrite the committed now state.
def test_changing_future_opportunity_preserves_now_state_and_is_deterministic():
    snap = synthetic_snapshot(duty=False)
    first = evaluate(snap, [], start_utc=iso(NOW), end_utc=iso(NOW + timedelta(days=1)))
    block = opportunity(NOW + timedelta(hours=10), NOW + timedelta(hours=18))
    second = evaluate(snap, [block], start_utc=iso(NOW), end_utc=iso(NOW + timedelta(days=1)))
    repeated = evaluate(snap, [block], start_utc=iso(NOW), end_utc=iso(NOW + timedelta(days=1)))
    initial_a = min(first["trace"], key=lambda p: abs((datetime.fromisoformat(p["time_utc"].replace("Z", "+00:00")) - NOW).total_seconds()))
    initial_b = min(second["trace"], key=lambda p: abs((datetime.fromisoformat(p["time_utc"].replace("Z", "+00:00")) - NOW).total_seconds()))
    for name in ("S", "x", "xc", "n", "inertia"):
        assert initial_a[name] == pytest.approx(initial_b[name], abs=1e-10)
    assert second == repeated


# A44: three normal nights with separate episode IDs are not mislabeled as fragmentation.


# ---------------------------------------------------------------------------
# Decision-level behavioral coverage for accepted sleep-model decisions.
# Each test names the A-number(s) it exercises. Facts and histories are
# synthetic; assertions verify the declared computation, not individual accuracy.
# ---------------------------------------------------------------------------

def test_process_s_state_is_bounded_and_piecewise_sleep_reduces_it():
    """A1, A15: actual segments update continuous Process S without resetting it."""
    snap = synthetic_snapshot(duty=False)
    block = opportunity(NOW + timedelta(hours=1), NOW + timedelta(hours=5))
    result = evaluate(snap, [block], start_utc=iso(NOW), end_utc=iso(NOW + timedelta(hours=8)))
    before = next(p for p in result["trace"] if p["time_utc"] == block["start_utc"])
    asleep = next(p for p in result["trace"] if p["time_utc"] == result["predicted_sleep"][0]["start_utc"])
    after = next(p for p in result["trace"] if p["time_utc"] == result["predicted_sleep"][0]["end_utc"])
    assert 0 <= before["S"] <= 1
    assert after["S"] < asleep["S"]
    assert all(0 <= p["S"] <= 1 for p in result["trace"])


def test_circadian_state_moves_continuously_and_emits_cbtmin_dlmo_proxy():
    """A2, A5, A6: phase markers are model markers with a fixed seven-hour proxy gap."""
    from app.sleep_model.api import phase_markers
    result = evaluate(synthetic_snapshot(duty=False), [], start_utc=iso(NOW),
                      end_utc=iso(NOW + timedelta(days=2)))
    markers = phase_markers(result["trace"])
    assert markers
    for marker in markers:
        cbt = datetime.fromisoformat(marker["cbtmin_utc"].replace("Z", "+00:00"))
        dlmo = datetime.fromisoformat(marker["dlmo_proxy_utc"].replace("Z", "+00:00"))
        assert (cbt - dlmo).total_seconds() == pytest.approx(7 * 3600)
        assert marker["method"]


def test_observed_light_changes_future_circadian_state():
    """A7: photopic light is a circadian input, not just descriptive metadata."""
    base = synthetic_snapshot(duty=False)
    start, end = NOW, NOW + timedelta(hours=12)
    dim = dict(base, events=base["events"] + [{
        "id": "light", "kind": "light", "metric": "photopic_lux", "lux": 0,
        "start_utc": iso(start), "end_utc": iso(end),
    }])
    bright = dict(base, events=base["events"] + [{
        "id": "light", "kind": "light", "metric": "photopic_lux", "lux": 1000,
        "start_utc": iso(start), "end_utc": iso(end),
    }])
    a = evaluate(dim, [], start_utc=iso(start), end_utc=iso(end))
    b = evaluate(bright, [], start_utc=iso(start), end_utc=iso(end))
    assert a["status"] in {"complete", "partial"} and b["status"] in {"complete", "partial"}
    assert abs(a["final_state"]["n"] - b["final_state"]["n"]) > 1e-5
    assert abs(a["final_state"]["x"] - b["final_state"]["x"]) > 1e-7


def test_retrospective_observed_sleep_is_counted_as_it_happened_without_latency():
    """A25: retrospective actual sleep covers its observed interval, without forecast latency."""
    from app.sleep_model.api import compute as evaluate_model
    snap = synthetic_snapshot(duty=False)
    start, end = NOW - timedelta(hours=12), NOW
    snap["events"] = [e for e in snap["events"] if e["kind"] != "sleep_actual"]
    actual = {"id": "actual-window", "kind": "sleep_actual",
              "start_utc": iso(NOW - timedelta(hours=10)),
              "end_utc": iso(NOW - timedelta(hours=4)), "episode_id": "actual-episode"}
    snap["events"].append(actual)
    result = evaluate_model(snap, [], start_utc=iso(start), end_utc=iso(end), mode="retrospective")
    assert result["status"] in {"complete", "partial"}
    assert result["predicted_sleep"] == []
    assert len(result["actual_sleep"]) == 1
    assert result["actual_sleep"][0]["start_utc"] == actual["start_utc"]
    assert result["actual_sleep"][0]["end_utc"] == actual["end_utc"]


def test_legal_classification_cannot_change_physiological_state():
    """A36: legal classification stays separate from physiological state evolution."""
    a = synthetic_snapshot(duty=False)
    b = synthetic_snapshot(duty=False)
    a["regulatory_adaptation"] = "adapted"
    b["regulatory_adaptation"] = "not_adapted"
    left = evaluate(a, [], start_utc=iso(NOW), end_utc=iso(NOW + timedelta(hours=6)))
    right = evaluate(b, [], start_utc=iso(NOW), end_utc=iso(NOW + timedelta(hours=6)))
    for key in ("S", "x", "xc", "n", "inertia"):
        assert left["final_state"][key] == pytest.approx(right["final_state"][key], abs=1e-12)


def test_no_history_degrades_with_explicit_assumptions():
    """A55, A56, A59: no wearable or history is runnable but explicitly assumed."""
    snap = synthetic_snapshot(duty=False)
    snap["events"] = [e for e in snap["events"] if e["kind"] != "sleep_actual"]
    result = evaluate(snap, [], start_utc=iso(NOW), end_utc=iso(NOW + timedelta(hours=6)))
    assert result["status"] in {"complete", "partial"}
    assert result["trace"]
    assert any("prior" in str(value).lower() or "unobserved" in str(value).lower()
               for value in result["assumptions"])


def test_version_units_and_hashes_are_explicit_and_repeatable():
    """A46, A60, A63: model version and content hashes are auditable."""
    from app.sleep_model.api import compute as evaluate_model
    snap = synthetic_snapshot(duty=False)
    args = (snap, [],)
    kwargs = {"start_utc": iso(NOW), "end_utc": iso(NOW + timedelta(hours=6))}
    one = evaluate_model(*args, **kwargs)
    two = evaluate_model(*args, **kwargs)
    assert one["model_version"] == one["provenance"]["model_version"]
    assert one["provenance"]["model_config_hash"] == two["provenance"]["model_config_hash"]
    assert one["provenance"]["trace_hash"] == two["provenance"]["trace_hash"]
    assert re.fullmatch(r"[0-9a-f]{64}", one["provenance"]["input_hash"])
    assert "configuration" in one["provenance"]
    assert one["provenance"]["equation_source"]


def test_nap_changes_later_process_s_but_is_not_given_special_fixed_reward():
    """A20, A51: a nap changes downstream S through the same sleep update as main sleep."""
    snap = synthetic_snapshot(duty=False)
    start, end = NOW + timedelta(hours=1), NOW + timedelta(hours=3)
    nap = opportunity(start, end, role="nap", identifier="nap")
    main = opportunity(start, end, role="main", identifier="main")
    a = evaluate(snap, [nap], start_utc=iso(NOW), end_utc=iso(NOW + timedelta(hours=6)))
    b = evaluate(snap, [main], start_utc=iso(NOW), end_utc=iso(NOW + timedelta(hours=6)))
    after = iso(end)
    pa = next(p for p in a["trace"] if p["time_utc"] == after)
    pb = next(p for p in b["trace"] if p["time_utc"] == after)
    assert pa["S"] == pytest.approx(pb["S"], abs=1e-10)

