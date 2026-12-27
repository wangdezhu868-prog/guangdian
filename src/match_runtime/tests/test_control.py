"""D/GMR command generation only. Never opens a serial connection."""
import math
import struct

import pytest

from hardware_v3.electronics import chassis_link as link
from hardware_v3.stop.log import actual_velocity
from src.match_runtime import calibration, control


MS = 1_000_000
T = 1_000_000_000_000
FEEDBACK = link.State(False,0.,0.,0.,(0,0,0),(0,0,0),12.)


def step(controller, now=T, velocity=(.2,.1), **kw):
    defaults = dict(decision_ns=now,feedback_ns=now,pose_ns=now,feedback=FEEDBACK,
                    permit=True,stopped=False,yaw_cw=0.,heading_cw=0.)
    defaults.update(kw)
    return controller.step(dict(action="push",vx_m_s=velocity[0],vy_m_s=velocity[1]),
                           now_ns=now,**defaults)


def qualified(monkeypatch):
    # Isolate the state machine. Calibration evidence is tested separately.
    monkeypatch.setattr(calibration,"load",lambda path:dict(control=dict(
        wheel_limit_m_s=.65,enable_host_neutral_dwell=True)))
    return control.Controller(calibration="test",enable_host_neutral_dwell=True)


def test_default_limits_and_explicit_switch():
    c = control.Controller()
    assert c.wheel_limit == .30 and not c.enable_host_neutral_dwell
    assert c.heartbeat_ns == 40*MS
    packet,status = step(c,velocity=(.45,.45))
    assert status == "ok" and actual_velocity(packet)==(149,-149,0)
    assert control.translate(.45,.45)==(.149,.149)
    assert control.translate(.8,0)==control.translate(math.nan,.1)==(0.,0.)
    for kw in (dict(wheel_limit=.65),dict(wheel_limit=.66),dict(enable_host_neutral_dwell=True),
               dict(enable_host_neutral_dwell="false")):
        with pytest.raises(ValueError):
            control.Controller(**kw)
    with pytest.raises(ValueError):
        control.translate(.5,0,wheel_limit=.65)
    body = b"\x7b\x00"+struct.pack(">9hH",100,-200,0,0,0,0,0,0,0,12000)
    xor = 0
    for byte in body:
        xor ^= byte
    stream = control.Stream()
    assert stream.feed(body[:5])==[]
    state, = stream.feed(body[5:]+bytes([xor,0x7d]))
    assert (state.forward,state.left,state.battery_v)==(.1,-.2,12.)


def test_tensor_and_scalar_agree():
    import torch
    inputs = torch.tensor([[.4,.2],[.25,-.13],[.5,.5],[.298,0.],[-.73,0.],[.8,0.]],dtype=torch.float64)
    out,bad = control.translated(inputs)
    assert bad.tolist()==[False]*5+[True]
    for (x,y),value in zip(inputs.tolist(),out.tolist(),strict=True):
        assert list(control.translate(x,y,0)) == value
        assert list(control.translate(x,y,1)) == value
        assert [-a for a in control.translate(-x,-y,1)] == value


def test_signed_axes_and_d_adapter():
    for angle,sign in ((0.,1),(math.pi,-1)):
        p,status = step(control.Controller(),velocity=(.14,.09),yaw_cw=angle,heading_cw=angle)
        assert status=="ok" and actual_velocity(p)==(140*sign,-90*sign,0)
    p,status = step(control.Controller(),velocity=(.44,.19),yaw_cw=.08)
    assert p==link.tx(*link.body_velocity(.44,.19,.08,0.,.30))
    x,y,z = actual_velocity(p)
    assert status=="ok" and abs(x)+abs(y)+.178*abs(z)<=300 and z>0


@pytest.mark.parametrize("params",[
    {"feedback":None}, {"permit":False}, {"stopped":True},
    {"decision_ns":T-220*MS}, {"feedback_ns":T-120*MS}, {"pose_ns":T-100*MS},
    {"feedback_ns":T+1}, {"decision_ns":T+1}, {"pose_ns":None},
    {"yaw_cw":math.pi/4}, {"velocity":(float("inf"),0.)}])
def test_gate_suppresses_unsafe_motion(params):
    p,status = step(control.Controller(),**params)
    assert p==link.ZERO and status!="ok"


def test_expiry_is_not_rearmed_by_feedback():
    c = control.Controller()
    assert step(c,feedback_ns=T-120*MS)==(link.ZERO,"stale")
    assert step(c,T+40*MS,decision_ns=T)==(link.ZERO,"cancelled")
    assert step(c,T+41*MS)[1]=="ok"
    assert step(c,T+41*MS)==(link.ZERO,"bad_time")
    assert step(c,T+42*MS,decision_ns=T)==(link.ZERO,"cancelled")


def test_axis_neutral_rechecks_latest_command(monkeypatch):
    c = qualified(monkeypatch)
    assert c.wheel_limit==.30
    assert not control.Controller(calibration="test").enable_host_neutral_dwell
    assert step(c,velocity=(.15,.1))[1]=="ok"
    frame,status = step(c,T+40*MS,(-.15,.1))
    assert status=="neutral" and actual_velocity(frame)==(0,-100,0)
    assert step(c,T+49*MS,(-.15,.1),decision_ns=T+40*MS)[1]=="neutral"
    assert step(c,T+50*MS,(-.15,.1),decision_ns=T+40*MS)==(link.tx(-.15,-.1,0.),"ok")
    assert step(c,T+90*MS,(.15,-.1))==(link.ZERO,"neutral")
    assert step(c,T+130*MS,(.15,-.1),decision_ns=T+90*MS,permit=False)==(link.ZERO,"inhibit")
    assert step(c,T+170*MS,(.15,-.1),decision_ns=T+90*MS)==(link.ZERO,"cancelled")


def test_streaming_dwell_equals_full_offline_rule(monkeypatch):
    from rival_vision import phase_dwell
    c = qualified(monkeypatch)
    history = []
    seen = []
    speeds = [(.1,.1),(-.1,.1),(-.1,-.1),(.1,-.1),(0.,0.),(-.1,.1)]
    now = T
    for i in range(90):
        now += (500_000,1_000_000,2_000_000,7_000_000,40_000_000)[i%5]
        v = speeds[i%len(speeds)]
        raw,status = step(control.Controller(),now,v)
        history.append(dict(slot_ns=now,origin=now,status=status,
                            body_mm_s_mrad_s=list(actual_velocity(raw))))
        seen.append(list(actual_velocity(step(c,now,v)[0])))
    assert [r["body_mm_s_mrad_s"] for r in phase_dwell.neutral(history)] == seen
    assert len(c._dwell.rows)<=1+math.ceil(phase_dwell.hb.TICK/phase_dwell.hb.UART)
