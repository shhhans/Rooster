"""Decision-level behavioral coverage for accepted sleep-model decisions.

Each test names the A-number(s) it exercises.  Facts and histories are synthetic;
the assertions verify the declared computation, not individual accuracy.
"""
from datetime import timedelta
import re

import pytest

from app.sleep_model.api import compute as evaluate_model, phase_markers
from tests.test_sleep_model_v2 import NOW, evaluate, iso, opportunity, synthetic_snapshot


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
    result = evaluate(synthetic_snapshot(duty=False), [], start_utc=iso(NOW),
                      end_utc=iso(NOW + timedelta(days=2)))
    markers = phase_markers(result["trace"])
    assert markers
    for marker in markers:
        from datetime import datetime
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
