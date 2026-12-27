"""Counterfactual cutoff, actuator carry-over and late overlap contracts."""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest

from . import cross_replan as r


def record(key):
    return json.loads((r.ROOT/"matches"/(key+".json")).read_bytes())


def test_sensor_projection_does_not_need_opponent_identity_or_future_samples():
    d = record("stand_return_tap")
    old = r.snapshot(d)
    assert old["fix"]["time_s"] == .35 and old["old"] == [750.,1000.]
    subset = {"rows":d["rows"][:7],"moving_samples":d["moving_samples"][:7]}
    now = subset["moving_samples"][6]["motion"]
    subset["moving_samples"][6] = dict(motion={k:now[k] for k in
        ("applied","guard","odom_mm","initial_m_s")})
    assert r.snapshot(subset) == old
    # A fix seen in any later image cannot masquerade as the previous camera anchor.
    subset["rows"][3]["observation"]["fix"]["time_s"] = .95
    with pytest.raises(ValueError,match="unavailable"):
        r.snapshot(subset)


@pytest.mark.parametrize("arm",["native","wait","tap","renew"])
def test_actuator_prefix_and_first_native_dispatch(arm):
    data = record("rolling_continue_"+arm)
    state = r.snapshot(data)
    clock,v = r.restore(state)
    prev = data["moving_samples"][5]["motion"]
    raw = data["moving_samples"][6]["motion"]
    assert clock.applied[-1] == prev["sampled_body"][-1]
    assert np.asanyarray(clock.body)*[1000,-1000] == pytest.approx(prev["field_targets_mm_s"][-1])
    assert v.tolist() == raw["initial_m_s"] and clock.xy == raw["odom_mm"]
    actual = r.branch(clock,v,state,None)
    assert actual["path"][30].tolist() == raw["end_mm"]
    assert clock.xy == raw["odom_mm"] and len(clock.applied) == 90
    if arm == "renew":
        decision = r.admission(state,clock,v)
        assert not decision["admit"] and decision["reason"] == "prior_clear"
    broken = deepcopy(state)
    broken["initial"][0] += .01
    with pytest.raises(ValueError,match="actuator state"):
        r.restore(broken)


def test_admission_uses_the_observed_speed_and_signed_braking_margin():
    state = r.snapshot(record("stand_continue_wait"))
    other = r.snapshot(record("stand_return_wait"))
    clock,v = r.restore(state)
    choice = r.admission(state,clock,v)
    assert choice["age_ms"] == 550 and choice["admit"] and choice["margin_mm"] > 0
    assert r.admission(other,*r.restore(other)) == choice
    now = deepcopy(state)
    now["fix"]["velocity"][1] *= -1
    assert r.admission(now,clock,v)["reason"] == "not_outward_crossing"
    now = deepcopy(state)
    now["fix"]["time_s"] = .20
    assert r.admission(now,clock,v)["reason"] == "outside_extra_tick"
    now = deepcopy(state)
    now["fix"]["xy"][0] = clock.xy[0]+330.
    rejected = r.admission(now,clock,v)
    assert rejected["margin_mm"] < 0. and not rejected["admit"]
    clear = r.branch(clock,v,state,1)
    assert clear["orders"][0][0] > 0 and clear["orders"][1:] == [[0.,0.]]*(r.COUNT-1)
    assert clear["speeds"][30,0] > 0 and np.linalg.norm(clear["speeds"][-1]) < r.SPEED


def test_stopped_car_remains_exposed_even_within_valid_camera_depth():
    truth = np.array([r.drive.c.path("return",475,t/1000) for t in range(r.START,r.END+1,5)])
    curve = dict(path=np.tile([640.,1000.],(len(truth),1)),speeds=np.zeros_like(truth),
                 orders=[[0.,0.]]*r.COUNT)
    stats = r.metrics(curve,truth,[750.,1000.],[640.,520.])
    assert stats["depth_limit_ms"] is None and stats["rest_ms"] == 910
    assert stats["entry328_ms"] == 1150 and stats["entry294_ms"] == 1210
    assert stats["guard_after_rest"] and stats["hit_after_rest"] and stats["old_gain_mm"] is None
    curve["path"][2:,0] = 644.  # 925 - 644 - 116 == 165, at the strict camera cutoff
    result = r.metrics(curve,truth,[750.,1000.],[640.,520.])
    assert result["depth_limit_ms"] == 910 and result["last_supported_ms"] == 900
    assert result["entry294_ms"] == 1210 and result["old_gain_1050_mm"] is None


def test_all_archives_and_matched_denominators():
    report = json.loads((r.ROOT/"replan.json").read_bytes())
    assert report == r.report() and report["sent_frames"] == 0
    manifest = (r.ROOT/"matches"/"summary.json").read_bytes()
    assert report["input_sha256"] == sha256(manifest).hexdigest()
    assert len(report["cases"]) == 24
    groups = report["cohorts"]
    assert groups["replanned"]["replan"]["n"] == 16 and groups["no_fix"]["replan"]["n"] == 8
    assert groups["no_fix"]["gated"]["comparable"] == 0
    for key,case in report["cases"].items():
        if key.startswith("free_"):
            assert case["decision"]["reason"] == "no_fix" and case["gated_choice"] == "replan"
            assert case["scores"]["replan"]["last_supported_ms"] == case["archive_end_ms"] == 980
        if case["decision"]["admit"]:
            assert case["gated_choice"] == "old_1" and "one_resume" in case["scores"]
        for item in case["scores"].values():
            if item["depth_limit_ms"] is not None or item["entry294_ms"] is not None:
                assert item["old_gain_mm"] is item["new_gain_mm"] is None


def test_archived_tradeoff_and_stopping_after_camera_cutoff():
    saved = json.loads((r.ROOT/"replan.json").read_bytes())
    admitted = saved["cohorts"]["admitted"]
    group = saved["cohorts"]["replanned"]
    assert admitted["gated"]["comparable"] == admitted["gated"]["n"] == 12
    assert admitted["gated"]["mean_extra_old_mm"] == 114.764
    assert admitted["stop"]["mean_extra_old_mm"] == 103.615
    assert admitted["gated"]["mean_extra_new_mm"] == -255.705
    assert group["gated"]["comparable"] == 16 and group["gated"]["guard"] == 0
    assert group["old_2"]["guard"] == 1 and group["old_2"]["overlap"] == 0
    assert group["old_3"]["overlap"] == group["old_3"]["outside_depth"] == 2
    assert group["old_7"]["overlap"] == 8 and group["old_7"]["outside_depth"] == 14
    assert saved["cohorts"]["no_fix"]["stop"]["after_rest"] == 4
    for arm in r.guard.ARMS:
        scores = saved["cases"]["free_return_"+arm]["scores"]
        stopped = scores["stop"]
        assert scores["replan"]["last_supported_ms"] == 980
        assert stopped["depth_limit_ms"] == 1040 and stopped["rest_ms"] == 1125
        assert stopped["entry328_ms"] == 1150 and stopped["entry294_ms"] == 1210
        assert stopped["hit_after_rest"] and stopped["old_gain_mm"] is None
    example = saved["cases"]["stand_return_renew"]
    assert example["decision"]["reason"] == "prior_clear"
    assert example["scores"]["old_2"]["entry328_ms"] == 1310
    assert example["scores"]["old_3"]["entry294_ms"] == 1400
