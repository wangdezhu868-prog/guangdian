from hashlib import sha256
import json
from pathlib import Path

import pytest

from . import moving_clock as clock

DATA=Path(__file__).resolve().parent/"results/consumption"


def test_clocked_archive():
    raw=(DATA/"clocked.json").read_bytes()
    report=clock.audit(json.loads(raw))
    assert dict(input_sha256=sha256(raw).hexdigest(),**report)==json.loads(
        (DATA/"clocked_audit.json").read_text(encoding="utf8"))
    timing=report["conditions"]
    for case,first,request in (("ready",1360,1050),("periodic",1370,1050),("single",1360,1050),("pair",1510,1200)):
        arm=timing[case]
        assert arm["forced_ms"]==750
        times=arm["between"]["first_ms"]
        assert times["skill"]==times["action"]==750
        assert times["request"]==request
        assert times["sampled"]==times["smoothed"]==first
        assert arm["first_integrated_position_ms"]==first+10
        assert times["images"]<times["odom"]
        for treatment in arm["branches"].values():
            assert treatment["stale_ms"]==([440] if case=="pair" else [])
    assert timing["pair"]["branches"]["push"]["versus_ready"]["first_ms"]==dict(
        sampled=450,smoothed=450,images=500,odom=600,request=1050)
    for row in timing["single"]["branches"].values():
        assert row["versus_ready"]["max_decision_separation_mm"]==0.


def test_heartbeat_and_fifo_are_causal():
    cmd=dict(action="return_x",vx_m_s=.65,vy_m_s=0.)
    pair=clock.ClockMotion(.30,"pair")
    ideal=clock.ClockMotion(.30,"ready")
    for k in range(3):
        a,_=pair.advance(cmd,k)
        b,_=ideal.advance(cmd,k)
        assert a["sampled_body"]==b["sampled_body"]
        if k==0:
            assert a["wire_body"]==[298,0,0]
            assert a["sampled_body"][:2]==[[0,0,0],[298,0,0]]
    assert a["slots"][-1]["status"]=="old_feedback"
    assert b["slots"][-1]["status"]=="ok"
    # Zero at 440 reaches the 450 sample. The fresh new request at
    # 450 cannot reach the controller at the very same instant.
    x,_=pair.advance(cmd,3)
    assert x["sampled_body"][:2]==[[0,0,0],[298,0,0]]
    assert x["field_targets_mm_s"][0]==[0.,0.]
    assert x["field_targets_mm_s"][1][0]==pytest.approx(10.)
    with pytest.raises(ValueError,match="out-of-order"):
        pair.advance(cmd,3)
    with pytest.raises(ValueError):
        clock.ClockMotion(.65,"pair")


def test_reject_tampered_gate():
    bad=json.loads((DATA/"clocked.json").read_bytes())["raw"]["pair"]["push"]
    bad["moving_samples"][2]["motion"]["slots"][-1]["status"]="ok"
    with pytest.raises(ValueError,match="control mismatch"):
        clock.m.inspect(bad,"push",.30,22,clock.factory("pair"))
