"""Offline no-fix opening. Branch inputs stop at a decision, not at the end of its motion."""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest

from . import cross_nofix as n


def archive(name):
    return json.loads((n.ROOT/(name+".json")).read_bytes())


def test_deadline_uses_only_consumed_pairs_and_completed_motion():
    raw = archive("matches/free_return_native")
    other = archive("matches/free_continue_renew")
    for t in n.DEADLINES:
        k = t//150
        local = dict(rows=raw["rows"][:k+1],moving_samples=[
            dict(motion=dict(applied=s["motion"]["applied"]))
            for s in raw["moving_samples"][:k]])
        obs = n.prefix(local,t)
        assert obs == n.prefix(raw,t) == n.prefix(other,t)
        assert set(obs) == {"deadline_ms","exposures_ms","own","goal","history"}
        assert len(obs["history"]) == k
        assert obs["exposures_ms"] == list(range(50,t,150))
        assert obs["own"] == pytest.approx(raw["moving_samples"][k]["motion"]["odom_mm"],abs=.001)
        assert obs["goal"] == [750.,1000.]
    raw["rows"][5]["policy_use"]["fix"] = {"future":True}
    raw["moving_samples"][4]["motion"]["applied"]["vx_m_s"] = -7.0
    assert n.prefix(raw,600) == n.prefix(other,600)
    with pytest.raises(ValueError,match="known target"):
        n.prefix(raw,750)


def test_rejects_memory_and_inconsistent_camera_receipts_even_at_earlier_ticks():
    raw = archive("matches/free_continue_tap")
    for field in ("ready_ns","delivered_ns"):
        broken = deepcopy(raw)
        broken["rows"][2]["policy_use"]["camera"][field] += 1
        with pytest.raises(ValueError,match="unpaired image"):
            n.prefix(broken,900)
    raw["rows"][2]["observation"]["exposure_ns"]["rear"] -= 1
    with pytest.raises(ValueError,match="unpaired image"):
        n.prefix(raw,600)
    raw = archive("matches/free_continue_tap")
    raw["rows"][1]["policy_execution"]["route_input"]["car_v2"][6] = 1.
    with pytest.raises(ValueError,match="known target"):
        n.prefix(raw,300)
    with pytest.raises(ValueError,match="intervention"):
        n.prefix(raw,125)


def test_momentum_gmr_history_and_clear_are_causal():
    raw = archive("matches/free_continue_wait")
    case = n.prefix(raw,750)
    branch = n.rollout(case)
    weak = n.rollout(case,mode="brake80")
    old = n.rollout(n.prefix(raw,900),baseline=True)
    ref = raw["moving_samples"][5]["motion"]
    assert branch["state"] == weak["state"]
    assert branch["state"]["xy_mm"] == ref["odom_mm"]
    assert branch["state"]["v_mm_s"] == pytest.approx(
        [1000*q for q in ref["initial_m_s"]],abs=.0001)
    assert branch["state"]["wire_body"] == ref["sampled_body"][0]
    # At 750 ms the previous command is already in flight. The actual motor
    # sampler keeps that target for 10 ms even when the next request is zero.
    k = (750+10)//n.DT+1
    assert np.array_equal(old["xy"][:k],branch["xy"][:k])
    assert np.array_equal(old["xy"][:k],weak["xy"][:k])
    assert old["xy"][900//n.DT,0] > branch["xy"][900//n.DT,0]
    assert weak["xy"][-1,0] >= branch["xy"][-1,0] > ref["odom_mm"][0]
    case["own"][0] -= 1.
    with pytest.raises(ValueError,match="pose prefix"):
        n.rollout(case)


def test_swept_square_and_10ms_camera_depth_are_different_gates():
    # The 5 ms segment clips the corner even though neither endpoint is inside.
    xy = np.zeros((1+n.r.END//n.DT,2))
    run = dict(xy=xy,cut=150,rest=160)
    truth = np.tile([295.,293.],(len(xy),1))
    truth[101:] = [293.,295.]
    result = n.score(run,truth)
    assert result["entry328_ms"] == 0 and result["entry294_ms"] == 505
    assert result["hit_after_rest"] and result["last_supported_ms"] == 500
    assert result["depth_limit_ms"] is None and result["stopped_clear_progress_mm"] is None
    truth[:] = [282.,500.]
    truth[101,0] = n.r.DEPTH
    assert n.score(run,truth)["depth_limit_ms"] is None
    truth[102,0] = n.r.DEPTH
    result = n.score(run,truth)
    assert result["depth_limit_ms"] == 510 and result["last_supported_ms"] == 500
    assert result["entry328_ms"] is None and result["stopped_clear_progress_mm"] is None


def test_archived_900ms_branch_matches_original_replan_study():
    data = archive("nofix")
    old = archive("replan")
    assert data == n.report()
    assert data["sent_frames"] == 0 and data["source"] == "synthetic_open_loop"
    assert data["input_sha256"] == sha256((n.ROOT/"matches"/"summary.json").read_bytes()).hexdigest()
    assert len(data["sources"]) == 8
    for name,source in data["sources"].items():
        case = old["cases"][name]
        assert source["sha256"] == case["sha256"] and source["archive_end_ms"] == 980
        rival = name.split("_")[1]
        pairs = [(data["baseline"][rival],case["scores"]["replan"]),
                 (data["profiles"]["nominal"]["scores"]["900"][rival],case["scores"]["stop"])]
        for current,prior in pairs:
            for tag in ("entry328_ms","entry294_ms","depth_limit_ms","last_supported_ms",
                        "rest_ms","guard_after_rest","hit_after_rest"):
                assert current[tag] == prior[tag]
            assert current["free_end_mm"] == pytest.approx(
                prior["free_end_mm"][0]-n.r.drive.c.OWN[0],abs=.0006)


@pytest.mark.parametrize("mode,buffer,rest,late_buffer,late_depth",[
    ("nominal",39.9247,825,-4.8097,1040),
    ("brake80",33.955,860,-10.7896,1020)])
def test_hindsight_stops_before_reversal_guard_and_before_camera_cutoff(
        mode,buffer,rest,late_buffer,late_depth):
    group = archive("nofix")["profiles"][mode]
    joint = group["posthoc_joint"]
    assert joint["all"] == joint["entry328_ms"] == dict(
        latest_ms=600,earlier_than_900_ms=300,lead_to_baseline_depth_ms=390)
    assert joint["depth_limit_ms"] == joint["entry294_ms"] == dict(
        latest_ms=750,earlier_than_900_ms=150,lead_to_baseline_depth_ms=240)
    assert group["posthoc_by_rival"]["continue"]["all"]["latest_ms"] == 750
    assert group["posthoc_by_rival"]["return"]["all"]["latest_ms"] == 600
    for deadline,arms in group["scores"].items():
        assert set(arms) == {"continue","return"}
        left,right = arms["continue"],arms["return"]
        for field in ("at_timeout_mm","free_runout_mm","free_end_mm","rest_ms","clear_seen_by_ms"):
            assert left[field] == right[field]
        assert right["clear_seen_by_ms"] == int(deadline)+10
        if int(deadline) <= 600:
            assert right["stopped_clear_progress_mm"] == right["free_end_mm"]
    early = group["scores"]["600"]["return"]
    assert early["min_buffer_mm"] == buffer and early["rest_ms"] == rest
    later = group["scores"]["750"]["return"]
    assert later["guard_after_rest"] and later["entry328_ms"] == 1150
    assert later["depth_limit_ms"] is None and later["entry294_ms"] is None
    assert later["min_buffer_mm"] == late_buffer and later["stopped_clear_progress_mm"] is None
    last = group["scores"]["900"]["return"]
    assert last["hit_after_rest"] and last["entry294_ms"] == 1210
    assert last["depth_limit_ms"] == late_depth and last["last_supported_ms"] == late_depth-10
    assert last["guard_after_rest"] == (mode == "nominal")
