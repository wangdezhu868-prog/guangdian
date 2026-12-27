"""Only archived observations and small clock fixtures, no inference or vehicle."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

from . import reaction as a

ROOT = Path(__file__).parent / "results" / "consumption"
M = a.MS


def read(name="playback"):
    return json.loads((ROOT/(name+".json")).read_text("utf8"))


def test_every_archived_fix_is_matched_by_its_origin():
    for r in read():
        out = a.audit(r)
        assert out["scope"] == "hypothetical_gates" and out["transmitted"] == 0
        assert out["network_forward"] == "unrecorded" and out["causal_effect"] == "unknown"
        assert out["delivered"] == out["used"] == len(out["events"]) == 10
        expected = [row for row in r["rows"] if (row["policy_use"] or {}).get("fix")]
        for event,row in zip(out["events"],expected,strict=True):
            assert event["used_ns"] == row["decision_ns"]
            assert event["ready_ns"] == row["policy_use"]["fix"]["ready_ns"]
            assert event["forward_ns"] is None
            for name in a.GATES:
                checks = [s for s in r[name]["trace"] if s["origin"] == row["decision_ns"]]
                first = lambda good: next((s["slot_ns"] for s in checks if (s["status"]=="ok")==good),None)
                assert event[name]["first_gate_ns"] == (checks[0]["slot_ns"] if checks else None)
                assert event[name]["first_ok_ns"] == first(True)
                assert event[name].get("first_block_ns") == first(False)
        assert all(sum(out["schedules"][name]["outcomes"].values()) == 10 for name in a.GATES)


def test_early_front_and_flagged_reenable_are_not_a_new_request():
    regular,gold = map(a.audit,read())
    first = gold["events"][0]
    assert first["exposure_ns"] == 1180*M
    assert first["ready_ns"] == 1_296_363_900
    assert first["used_ns"] == first["delivered_ns"] == 1350*M
    assert first["done_ns"] == first["heartbeat_ready"]["first_ok_ns"] == 1_350_263_700
    assert first["heartbeat"]["first_ok_ns"] == 1360*M
    assert first["request_changed"] is False
    assert first["heartbeat"]["first_slot_change_ns"] == 1360*M
    assert first["heartbeat"]["first_changed_ok_ns"] is None
    assert first["heartbeat"]["outcome"] == "unchanged"
    assert first["heartbeat"]["block_reason"] == "old_feedback"
    assert regular["events"][0]["request_changed"] is None
    assert regular["events"][0]["heartbeat"]["outcome"] == "no_prior_ok"


def test_live_call_samples_and_no_synthetic_gate():
    for r,n in zip(read("probe"),(12,15),strict=True):
        out = a.audit(r)
        assert out["scope"] == "shadow_no_gates" and out["schedules"] == {}
        assert out["call_count"] == out["call_ms"]["n"] == n
        assert out["call_ms"]["p95"] == pytest.approx(r["policy_usage"]["stages_ms"]["policy_to_done"]["p95"],
                                                     abs=.00006)
        assert out["calls"][0]["new_fix"] is (not r["golden"])
        assert all(e["request_changed"] is None and "heartbeat" not in e for e in out["events"])


def test_fix_delivery_can_precede_use_or_never_be_used():
    def row(t,obs=None,use=None):
        return dict(tick_ns=t*M,done_ns=(t+1)*M,observation=obs,policy_use=use,
                    action="push" if use else "stop",reason=None if use else "pose_timeout",
                    ages_s={"camera":.125,"radar":.15} if use else None)
    def obs(t):
        return dict(exposure_ns=dict(front=t*M,rear=(t+25)*M),ready_ns=(t+40)*M,
                    fix=dict(cameras=["front"],time_s=t/1000,xy=[700,1000],velocity=[20,0]))
    first,last = obs(100),obs(300)
    record = dict(source="synthetic",run_id="test",start_ns=0,deadline_ns=120*a.NS,
                  golden=False,shadow_only=True,sent_frames=0,policy_trace_version=1,
                  fresh=2,fixes=2)
    use = dict(camera=dict(exposure_ns=last["exposure_ns"],ready_ns=340*M,delivered_ns=350*M),
               fix=dict(exposure_ns=300*M,ready_ns=340*M,delivered_ns=350*M))
    record["rows"] = [row(150,first),row(350,last),row(450,use=use),dict(row(600),reason="end")]
    result = a.audit(record)
    assert result["first_delivered_exposure_ns"] == 100*M and result["first_used_exposure_ns"] == 300*M
    assert result["not_used"] == 1 and result["events"][0]["used_ns"] is None
    assert result["events"][1]["used_after_delivery"] and result["events"][1]["ready_to_use_ms"] == 110.
    record["rows"][2]["policy_use"]["fix"]["ready_ns"] -= M
    with pytest.raises(ValueError,match="policy input"):
        a.audit(record)


def test_gate_changes_blocked_and_unserved_are_distinct():
    rows = [dict(tick_ns=t*M,done_ns=(t+5)*M,preview_gate="ok") for t in (0,20,70,110,150,170)]
    labels = [(0,None,"no_valid_decision",0),(40,20,"ok",140),(80,70,"ok",-100),
              (120,110,"old_pose",0),(160,150,"ok",-100)]
    slots = [dict(slot_ns=t*M,origin=None if j is None else j*M,status=s,
                  body_mm_s_mrad_s=[x,0,0],periodic=True) for t,j,s,x in labels]
    gate = dict(transmitted=0,on_ready=False,trace=slots,slots=len(slots),distinct_ok=3,
                gates=dict(Counter(s["status"] for s in slots)),disabled_latched=False)
    index = a.gate_index({"heartbeat":gate},"heartbeat",0,195*M,rows)
    def outcome(t,next_t):
        event = dict(used_ns=t*M,ready_ns=t*M,exposure_ns=t*M,done_ns=(t+5)*M)
        return a.gate_outcome(index,event,next_t*M,195*M)
    assert outcome(0,25)["outcome"] == "overwritten"
    assert outcome(20,75)["outcome"] == "no_prior_ok"
    assert outcome(70,115)["first_changed_ok_ns"] == 80*M
    assert outcome(110,155)["outcome"] == "blocked"
    assert outcome(150,175)["outcome"] == "unchanged"
    assert outcome(170,195)["outcome"] == "end_before_gate"


@pytest.mark.parametrize("fault",["origin","vector","time","transmitted","legacy","jobs","slot","count"])
def test_reject_inconsistent_archives(fault):
    r = read()[1]
    h = r["heartbeat_ready"]
    if fault == "origin":
        h["trace"][0]["origin"] = r["rows"][0]["decision_ns"]
    elif fault == "vector":
        next(s for s in h["trace"] if s["status"] == "ok" and not s["periodic"])["body_mm_s_mrad_s"][0] += 1
    elif fault == "time":
        next(row for row in r["rows"] if row["fix"])["fix"]["time_s"] += .02
    elif fault == "transmitted":
        r["heartbeat"]["transmitted"] = 1
    elif fault == "legacy":
        del r["policy_trace_version"]
    elif fault == "jobs":
        r["jobs"][0]["ready_ns"] += 1
    elif fault == "slot":
        h["trace"].pop()
    else:
        r["fixes"] += 1
    with pytest.raises(ValueError):
        a.audit(r)


def test_cli_no_overwrite(tmp_path,monkeypatch):
    path = ROOT/"playback.json"
    out = tmp_path/"audit.json"
    monkeypatch.setattr(sys,"argv",["reaction",str(path),"--out",str(out)])
    a.main()
    result = json.loads(out.read_text())
    assert result["input_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert len(result["runs"]) == 2
    with pytest.raises(FileExistsError):
        a.main()


@pytest.mark.parametrize("name",["probe","playback"])
def test_archived_audit_matches_full_run(name):
    results=read("reaction_"+name)
    assert results["input_sha256"]==sha256((ROOT/(name+".json")).read_bytes()).hexdigest()
    assert results["runs"]==json.loads(json.dumps([a.audit(r) for r in read(name)],allow_nan=False))
