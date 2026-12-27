"""No camera, motor, training or file writes. Optional trace tests use committed data."""
from copy import deepcopy

import pytest

from . import phase_gate as gate, phase_loop as lab, phase_run as run, phase_score as score


def packet(t=200):
    return dict(ms=t,pair=True,ready=t+85,side_ready=t+92,
                event=dict(edge=dict(phase="out",side=1),proposal=dict(box=[90.,10.,180.,100.])),
                pieces=[],views=["front","rear"],rear=False)


def observation(t):
    return dict(exposure_ns=dict(front=lab.when(t),rear=lab.when(t)),ready_ns=lab.when(t+85),
                pieces=0,fix=dict(xy=[850.,1090.],cameras=["front"]))


def encounter(t=200):
    ex = dict(execute=dict(active_skill=8),route_input=dict(car_v2=[450.,1000.],remaining_mm=[[750.,1000.]]))
    row = dict(observation=observation(t),policy_use=dict(fix=dict(exposure_ns=lab.when(t))),policy_execution=ex)
    return row,dict(action="active_recon_raid",vx_m_s=.298,vy_m_s=0.)


@pytest.mark.parametrize("t,allowed",[(207,True),(208,True),(209,False),(210,False),(50,False)])
def test_timestamp_and_pair_identity(t,allowed):
    a = packet(t)
    row,cmd = encounter(t)
    packets = {t:a,t-50:dict(a,ms=t-50,pair=False,side_ready=t+12)}
    gatekeeper = gate.Decision("host",packets,surveyed=True)
    actual,event = gatekeeper.decide(300,row,cmd,None,False)
    assert event["used_side"] is allowed
    assert actual==(gate.base.RETREAT if allowed else cmd)


def test_pending_pair_is_impossible_even_with_older_probe():
    a = packet(220)
    with pytest.raises(ValueError,match="uncommitted"):
        gate.packet_at({220:a},observation(220),300)
    a["pair"] = False
    with pytest.raises(ValueError,match="uncommitted"):
        gate.packet_at({220:a},observation(220),450)


def test_retreat_has_no_default_clearance_and_stops_at_stale_limit():
    row,cmd = encounter()
    a = packet()
    for surveyed,rear in ((False,False),(True,True)):
        ctrl = gate.Decision("host",{200:a},surveyed=surveyed)
        actual,event = ctrl.decide(300,row,cmd,None,rear)
        assert event["action"]=="brake" and actual==gate.base.ZERO
    ctrl = gate.Decision("host",{200:a},surveyed=True)
    ctrl.decide(300,row,cmd,None,False)
    row.update(observation=None,policy_use=None)
    actual,event = ctrl.decide(750,row,cmd,None,False)
    assert event["action"]=="stale" and actual==gate.base.ZERO


def test_two_boxes_required_and_never_a_position():
    row,cmd = encounter()
    row["policy_use"] = {}
    ctrl = gate.Decision("host",{50:packet(50),200:packet()},surveyed=True)
    for t in (50,200):
        row["observation"] = dict(observation(t),fix=None)
        out,ev = ctrl.decide(t+100,row,cmd,None,False)
        assert out==(cmd if t==50 else gate.base.ZERO)
        assert ctrl.last is None and ev["age_ms"] is None
    assert ctrl.decide(600,dict(row,observation=None),cmd,None,False)[1]["action"]=="no_fix"


def test_stop_zone_only_stops_and_leaves_command_intact():
    a = packet()
    row,cmd = encounter()
    saved = deepcopy(cmd)
    out,event = gate.Decision("zone",{200:a}).decide(300,row,cmd,None,False)
    assert event["action"]=="zone" and out==gate.base.ZERO and cmd==saved
    assert not gate.in_front(None) and not gate.in_front({"proposal":None})


@pytest.mark.parametrize("phase",[10,20,30,50,60,70])
def test_full_event_sequence(phase):
    events = lab.agenda(phase)
    assert events==sorted(events)
    assert len({v for t,i,k,v in events if k=="pose"})==sum(k=="pose" for t,i,k,v in events)
    for kind in ("work","side","copy"):
        assert [v for t,i,k,v in events if k==kind]==[phase+50*i for i in range(34)]
    assert [t for t,i,k,v in events if k=="poll"]==list(range(0,1950,150))


def test_twins_and_unique_heldout_seeds():
    design = list(run.design())
    assert len(design)==len({run.title(k,c,m) for g,k,c,m in design})
    assert set(run.STARTS).isdisjoint(run.HELD)
    assert len(set(run.HELD))==12
    assert all((g,(*k[:2],"continue",*k[3:]),c,m) in design
               for g,k,c,m in design if k[2]=="return")


def fixture(clock,mode):
    k = (8130000,415,"return","watch","fixed")
    return run.runs.unpack(run.ROOT/"matches"/(run.title(k,clock,mode)+".json.gz"))


def test_delayed_side_does_not_retroactively_enable_a_reverse():
    z = fixture("edge_late","host")
    with run.e.path_context(z["key"]):
        outcome = score.measure(z,pixels=False)
        assert outcome["side_late"]>0 and outcome["room"]==[]
        z["packets"][0]["side_ready"] -= 2
        with pytest.raises(ValueError):
            score.measure(z,pixels=False)


def test_prior_tick_pair_and_absent_input():
    z = fixture("pair_late","host")
    assert not z["trace"]["rows"][1]["observation"]
    assert z["trace"]["rows"][2]["observation"]["exposure_ns"]["front"]==lab.when(70)
    assert z["samples"][2]["motion"]["guard"]["used_side"] is False


def test_rejects_edited_wheel_and_frame():
    z = fixture("nominal","host")
    with run.e.path_context(z["key"]):
        z["samples"][2]["motion"]["sampled_body"][1][0] += 1
        with pytest.raises(ValueError,match="wire"):
            score.measure(z,pixels=False)
        z["samples"][2]["motion"]["sampled_body"][1][0] -= 1
        z["packets"][0]["front_hash"] = "0"*64
        with pytest.raises(ValueError,match="pixel"):
            score.measure(z,pixels=True)
