"""Sensor chronology, paired controls, captured trajectories and CUDA reference cases."""
from copy import deepcopy
import json

import numpy as np
import pytest

from . import cross_probe as p, cross_probe_run as runs, cross_probe_score as score
from . import probe_deadline as earlier
from .front_probe import offsets

ROOT=p.ROOT


def read(name):
    return json.loads((ROOT/name).read_bytes())


def receive(arm="watch",rival="return",seed=726161,dx=475):
    return runs.unpack(ROOT/"matches"/f"{seed}_{dx}_{rival}_{arm}_fixed.json.gz")


def test_schedule_obeys_primary_and_has_no_phantom_prehistory():
    assert offsets(2,0)==offsets(0,150)==()
    assert offsets(1,150)==((150,175),)
    assert offsets(2,150)==((100,155),(150,175))
    for base in range(150,1950,150):
        for exposure,ready in offsets(2,base):
            assert base-100<exposure<base+50 and base<ready<base+60
    with pytest.raises(ValueError):
        offsets(2,149)


def test_primary_and_extra_observations_and_actual_policy_consumption():
    data=receive()
    metrics=score.measure(data,pixels=True)
    assert metrics["first_ms"]==300
    assert data["rows"][1]["policy_use"]["fix"] is None
    row=data["rows"][2]
    assert row["policy_use"]["fix"]["exposure_ns"]==p.m.BEGIN+200*p.m.MS
    assert row["policy_execution"]["route_input"]["car_v2"][6]==1
    assert [a["sensor_ns"] for a in data["extra"][:2]]==[100*p.m.MS,150*p.m.MS]
    assert data["extra"][1]["state"]["hits"]==1
    assert data["paired"][1]["state"]["hits"]==2
    assert metrics["overrides"]["stale"][0]==750
    assert metrics["fixes"][0]["position_error_mm"]<11
    assert metrics["fixes"][0]["velocity_error_mm_s"]>450
    assert metrics["complete_clear"] and metrics["first_328_ms"] is None


@pytest.mark.parametrize("field",["ready_ns","pose","unpublished","tracker","raw","lead"])
def test_reject_forged_evidence(field):
    z=receive()
    world,car,_=p.replay(z)
    if field=="ready_ns":
        z["extra"][1]["ready_ns"]+=1
    elif field=="pose":
        z["extra"][1]["pose"][0]+=1.
    elif field=="unpublished":
        z["rows"][2]["policy_use"]["fix"]=None
    elif field=="tracker":
        z["paired"][1]["state"]["last_ns"]+=1
    elif field=="raw":
        z["extra"][1]["image"]="1"*64
    else:
        z["extra"][1]["detections"][0]["time_s"]=.151
    with pytest.raises(ValueError):
        score.audit_tracker(world,car,z)


def test_old_blind_route_and_current_momentum():
    old=read("../cross_drive/nofix.json")
    for arm,mode in (("fixed","nominal"),("weak","brake80")):
        row=read("score.json")["table"]["726161_475_return_wait_"+arm]
        expected=old["profiles"][mode]["scores"]["600"]["return"]
        assert row["buffer_mm"]==pytest.approx(expected["min_buffer_mm"],abs=.001)
        assert row["end_offset_mm"][0]==pytest.approx(expected["free_end_mm"],abs=.001)
        assert row["first_ms"] is None and not row["released_ms"]
    ref=receive("wait")
    assert ref["moving_samples"][4]["motion"]["sampled_body"][:2]==[[298,0,0],[0,0,0]]
    assert score.measure(receive("native"))["reason"]=="camera_depth"


def test_interval_truncation_and_aligned_switches():
    full=score.report()
    assert full==read("score.json") and len(full["table"])==160 and full["sent_frames"]==0
    group=full["totals"]["new"]
    assert group["native"]["touch"]==1 and group["native"]["end_reasons"]["camera_depth"]==8
    assert group["burst"]["confirmed"]==group["native"]["confirmed"]==6
    assert group["watch"]["complete_clear"]==13 and group["watch"]["reacquired"]==2
    assert group["watch"]["clipped"]==9
    assert group["recover"]["complete_clear"]==12
    assert all(not v["confirmed"] for v in full["totals"]["empty"].values())


def test_early_braking_deadlines_replay():
    report=earlier.run()
    assert len(report["table"])==22
    r=report["table"]["738906_415_return_watch_fixed"]
    assert [r[str(k)]["buffer_mm"] for k in (300,450,600)]==pytest.approx([73.86,27.886,-20.075])
    assert r["600"]["first_328_ms"] is not None
    group=report["totals"]["new"]
    assert group["300"]["complete_clear"]==group["450"]["complete_clear"]==14
    assert group["300"]["med_600_mm"]<group["450"]["med_600_mm"]


def test_fallback_never_uses_future_reply_or_unavailable_reverse():
    z=receive()
    state=z["paired"][1]["state"]
    row=deepcopy(z["rows"][2])
    row["policy_use"]["fix"]["exposure_ns"]+=500*p.m.MS
    with pytest.raises(ValueError,match="future"):
        p.Brake("stale").decide(300,row,{},state,False)
    cmd=z["moving_samples"][4]["cmd"]
    brake=p.Brake("reverse")
    row=receive("wait")["rows"][4]
    assert brake.decide(600,row,cmd,state,True)[0]["action"]=="stop"
    assert brake.decide(750,row,cmd,state,False)[0]["action"]=="stop"
    with pytest.raises(ValueError):
        with earlier.earlier(600):
            pass


def test_bridge_corresponds_to_every_watch_case():
    from .paired_fix import fingerprint
    bridge=read("bridge.json")
    assert len(bridge["rows"])==len(earlier.design()) and bridge["sent_frames"]==0
    for k in earlier.design():
        name=runs.key(k)
        z=runs.unpack(ROOT/"matches"/(name+".json.gz"))
        r=bridge["rows"][name]
        assert fingerprint(z["rows"])==r["row_hash"] and fingerprint(z["commit_heads"])==r["head_hash"]
        assert len(z["extra"])==r["extra"] and len(z["paired"])==r["pairs"]


def test_sampled_dynamics_provenance_and_separation():
    from . import probe_dynamics as dyn
    import hashlib
    raw=read("dynamics.json")
    assert raw["score"]==runs.digest(ROOT/"score.json")
    schedule,_=dyn.clocks()
    assert raw["clock_sha256"]==hashlib.sha256(schedule.tobytes()).hexdigest()
    assert raw["shape"]==[176,400,4] and raw["trajectories"]==281600
    assert raw["checked_cpu"]==60 and max(raw["max_diff"])<.002
    traces=list(dyn.programs(ROOT))
    assert set(raw["table"])=={k[0] for k in traces}
    a=raw["table"]
    assert a["straight_415_return_298_450"]["guard"]==0
    assert a["straight_415_return_648_450"]["guard"]==646
    for t in traces:
        if t[0] in ("straight_415_return_298_450","straight_415_return_298_600"):
            body,other,n=dyn.arrays([t])
            x=dyn.oracle(body[0],schedule[0],other[0],n[0],0)
            assert np.isfinite(x).all()
            assert x[0]==pytest.approx(59.1136 if t[0].endswith("450") else 107.0753,abs=.001)
