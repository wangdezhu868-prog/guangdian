"""Observe real CPU ONNX calls on synthetic inputs. No camera or serial hardware."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import closed_loop as replay
from .live_shadow import LiveShadow
from .policy_trace import PolicyTrace, annotate
from .reaction import audit


@pytest.mark.parametrize("stem",["traced","paced"])
def test_execution_archive(stem):
    root=Path(__file__).resolve().parent/"results"/"consumption"
    raw=(root/f"{stem}.json").read_bytes()
    records=json.loads(raw.decode("utf-8-sig"))
    if not isinstance(records,list):
        records=[records]
    result=json.loads((root/f"{stem}_audit.json").read_text(encoding="utf8"))
    assert result["input_sha256"]==sha256(raw).hexdigest()
    assert result["runs"]==[audit(r) for r in records]


@pytest.fixture(scope="module")
def runs():
    cv2.setNumThreads(1)
    opts = dict(lag_ms=75., alternate=True, timed_gold=True, front_lead_ms=20.)
    with replay.models() as models:
        plain = replay.demo(models,**opts)
        traced = replay.demo(models,**opts,trace_policy=True)
    return plain,traced


def test_identical_fixed_clock_requests_and_preview_bytes(runs):
    plain,traced = runs
    for baseline,record in zip(plain,traced,strict=True):
        assert "policy_execution_version" not in baseline and record["policy_execution_version"] == 1
        assert baseline["session_sha256"] == record["session_sha256"]
        for before,after in zip(baseline["rows"],record["rows"],strict=True):
            assert "policy_execution" not in before
            assert before == {k:v for k,v in after.items() if k!="policy_execution"}
            assert (after["policy_execution"] is None) == (after["policy_use"] is None)
        assert baseline["heartbeat"] == record["heartbeat"]
        assert baseline["heartbeat_ready"] == record["heartbeat_ready"]
        assert audit(baseline)["network_forward"] == "unrecorded"
        report = audit(record)
        summary = report["execution_summary"]
        assert report["network_forward"] == "observed_policy_head"
        assert report["call_ms"] is None
        assert summary["forwards"] > 0 and summary["reused_selections"] > 0
        assert sum(summary["routes"].values()) == report["call_count"]
        assert sum(summary["fixes_by_forward"].values()) == report["used"]
        assert all(c["execution"]["clock"] == "local_offset_ns" for c in report["calls"])
        assert all(e["forward_ns"] is None for e in report["events"])
        assert record["sent_frames"] == 0
    early = audit(traced[1])["events"][0]
    assert early["execution"]["forward"] is None and early["execution"]["reused_selection"]
    assert early["forward_relation"] == "later_with_new_fix"
    assert early["next_forward"]["decision_ns"] > early["used_ns"]
    assert audit(traced[0])["events"][0]["forward_relation"] == "same_call"


def test_live_observer_timestamps_and_no_velocity_output(tmp_path):
    motion,*rig = replay.synthetic(tmp_path)
    raw = replay.session.load(tmp_path)
    clock = [motion["start_ns"]]
    with replay.models() as root:
        live = LiveShadow(*rig,root,team="red",golden=True,alternate=True,timed_gold=True,
                          trace_policy=True,synthetic_clock=lambda:clock[0])
        live.begin()
        for i in range(5):
            t = motion["start_ns"] + i*replay.STEP_NS
            clock[0] = t
            live.pose(t,450.,1000.,0.)
            assert live.poll()
            if i == 4:
                break
            clock[0] = t+60_000_000
            live.pose(t+50_000_000,450.,1000.,0.)
            for e in raw["events"][2*i:2*i+2]:
                profile = raw["profiles"][e["camera"]]
                image = replay.session.load_image(tmp_path/e["image"], profile["size"])
                assert live.image(e,profile,image)
            assert live.process()
        record = live.finish()
    result = audit(record)
    assert result["scope"] == "shadow_no_gates" and result["schedules"] == {}
    assert any(e["forward_ns"] == e["used_ns"] for e in result["events"])
    for row in record["rows"]:
        assert not any(k in row for k in ("request_m_s","vx_m_s","vy_m_s","preview_frame_hex"))
        ex = row["policy_execution"]
        if ex is not None and ex["forward"] is not None:
            assert row["tick_ns"] <= ex["forward"]["start_ns"] <= ex["forward"]["done_ns"] <= row["done_ns"]


class Head:
    def __init__(self):
        self.sess = self
        self.calls = 0

    def run(self, names, feed):
        self.calls += 1
        return 10,True

    def step(self):
        obs = np.zeros((1,122))
        obs[0,22] = 1
        return self.sess.run(None,{"obs":obs})


class Skills:
    def __init__(self):
        self.exec_skill = -1
        self.skill_usage = np.zeros(12,dtype=int)
        self.best_aff = np.ones((12,6))

    def execute(self,car,kin,now,chosen,switch):
        if switch:
            self.skill_usage[chosen] += 1
            self.exec_skill = chosen
        return .1,.2


def test_actual_invocation_not_parity_and_restoration():
    head, skills = Head(),Skills()
    bot = SimpleNamespace(onnx_single=head,skills=skills,name="test",mode_kind="onnx",
                          tick_count=1,_last_skill=10)
    trace = PolicyTrace()
    trace.reset()
    def invoke():
        # Deliberately run the actor on an odd call and arbitrate a different skill.
        if bot.tick_count == 1:
            assert head.step() == (10,True)
        x,y = skills.execute(None,None,0.,3,bot.tick_count == 1)
        return dict(vx_m_s=x,vy_m_s=y)
    first = trace.observe(bot,invoke)["policy_execution"]
    assert head.calls == 1 and first["forward"]["skill"] == 10
    assert first["forward"]["opponent_memory_valid"]
    assert first["execute"]["active_skill"] == 3 and first["execute"]["route"] == "committed"
    assert first["request_changed"] is None
    bot.tick_count = 2
    second = trace.observe(bot,invoke)["policy_execution"]
    assert head.calls == 1 and second["forward"] is None and second["reused_selection"]
    assert second["execute"]["route"] == "continued" and second["request_changed"] is False
    def fail():
        head.step()
        raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError,match="interrupted"):
        trace.observe(bot,fail)
    assert head.sess is head and "step" not in vars(head) and "execute" not in vars(skills)
    assert head.step() == (10,True) and head.calls == 3
    trace.reset()
    assert trace.observe(bot,invoke)["policy_execution"]["request_changed"] is None


@pytest.mark.parametrize("fault",["clock","sequence","network","execute","reuse","velocity","marker"])
def test_mutated_evidence_rejected(runs,fault):
    r = deepcopy(runs[1][1])
    entries = [row["policy_execution"] for row in r["rows"] if row["policy_execution"] is not None]
    if fault == "clock":
        entries[0]["clock"] = "observer_ns"
    elif fault == "sequence":
        entries[1]["call"] += 1
    elif fault == "network":
        entries[0]["forward"]["done_ns"] = entries[0]["exit_ns"]+1
    elif fault == "execute":
        entries[0]["execute"] = None
    elif fault == "reuse":
        entries[1]["reused_selection"] = False
    elif fault == "velocity":
        entries[1]["request_changed"] = not entries[1]["request_changed"]
    else:
        del r["policy_execution_version"]
    with pytest.raises(ValueError):
        audit(r)


def test_recovery_does_not_attribute_next_round_forward(runs):
    r = runs[1][1]
    plain = [dict(row,tick_ns=row["decision_ns"],done_ns=row["preview_ns"]) for row in r["rows"]]
    active = [row for row in plain if row["policy_execution"]]
    idx = next(i for i in range(len(active)-1)
               if active[i+1]["policy_execution"]["epoch"] != active[i]["policy_execution"]["epoch"])
    # Exercise the boundary even if this fixture happened to run a head at the last pre-reset tick.
    rows = deepcopy(plain)
    at = active[idx]["tick_ns"]
    item = next(row["policy_execution"] for row in rows if row["tick_ns"] == at)
    if item["forward"] is not None:
        item.update(forward=None,reused_selection=True,
                    selected_skill=active[idx-1]["policy_execution"]["selected_skill"])
    event = {"used_ns":at,"status":"used"}
    annotate(r,rows,[{} for _ in active],[event],False)
    assert event["forward_relation"] == "reset_before_forward" and event["next_forward"] is None
