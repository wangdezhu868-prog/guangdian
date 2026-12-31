"""Single-car boundary and seat symmetry. The actor must be the frozen export."""
import numpy as np
import pytest

from src.match_runtime import control
from src.match_runtime.planner import Candidates, STATION, NATIVE
from src.match_runtime.policy.actor import Actor, features
from src.match_runtime.runtime import Runtime, MS, Replay


def test_home_feature_equivalence_and_masking():
    b = Candidates.empty()
    red = features((950,895,1110,1070,60,-10,1),0,(-.64,.03),b,6.)
    white = features((2050,895,1890,1070,-60,-10,1),1,(.64,.03),b,6.)
    assert np.array_equal(red,white)
    rotated = features((2050,1105,1890,930,-60,10,1),1,(.64,-.03),b,6.)
    assert np.array_equal(red,rotated)
    actor = Actor()
    assert actor.select(red,[False,False,True,True])==actor.select(white,[False,False,True,True])
    assert actor.select(red,[False,False,False,True])==3
    with pytest.raises(ValueError):
        actor.select(red,[False]*4)


@pytest.mark.parametrize("side,golden", [(0,False),(1,True)])
def test_sensor_to_wire_clock_and_stopped_state(side,golden):
    scene = Replay(team=("red","white")[side])
    app = Runtime(scene.rig,side=side,golden=golden)
    state = control.State(False,0.,0.,0.,(0,0,0),(0,0,0),12.)
    def packet(t,**kw):
        return app.packet(now_ns=t,feedback_ns=t,pose_ns=t,yaw_cw=np.pi*side,feedback=state,**kw)
    assert packet(0)==(control.ZERO,"expired")
    # Deterministic mock transport clock, actual three ONNX sessions.
    for _ in range(4):
        scene.step((0.,0.),50)
        t = scene.time_ns
        app.vision.infer(scene.frames(scene.pose,t),t,scene.pose,ready_ns=t+80*MS)
        scene.step((0.,0.),100)
        row = app.decide(scene.time_ns,scene.pose[:2])
        assert row["timing"]["age_ms"]==100.
        assert row["active"] in (12,13,STATION,NATIVE)
        assert packet(scene.time_ns)[0]==control.ZERO
    t = scene.time_ns
    assert row["opponent_seen_ns"] is not None
    assert packet(t+200*MS,permit=True,stopped=False)==(control.ZERO,"expired")
    assert app.decide(t+300*MS,scene.pose[:2])["request"]==(0.,0.)
    assert app.decide(app.deadline,scene.pose[:2])["reason"]=="period_over"
    assert packet(app.deadline,permit=True,stopped=False)[0]==control.ZERO


def test_passing_on_guard_does_not_block_later_cluster_or_break_transport():
    from src.match_runtime.tests.test_planner import scene
    from src.match_runtime.policy.actor import Options
    from src.match_runtime.planner import PLATE

    class Probe:
        def select(self,x,mask,rng):
            assert rng is None
            return 0 if mask[0] else 3

    policy = Options(0,Probe())
    car,kin,kw = scene()
    early = (850,1600,1270,1680,0,0,1)
    empty = np.full_like(kw["frame"],-1)
    assert policy.step(1,early,(*early[2:6],.1),(.45,0.),empty,True,False)==(.45,0.)
    assert policy.used=={"guard"} and policy.chosen==NATIVE
    request = (.45,0.)
    assert policy.step(2,car,kin,request,kw["frame"],True,True)==request
    assert policy.used=={"guard"} and len(policy.transitions)==1
    changed = policy.step(3,car,kin,request,kw["frame"],True,False)
    assert policy.chosen==PLATE and policy.continuing and changed[0]<0
    assert len(policy.transitions)==2 and policy.matches>=2
    assert policy.step(4,car,kin,request,None,False,False)[0]<0
    assert policy.planner.pushing and policy.used=={"guard","plate"}


def test_packet_expires_by_earlier_exposure_and_does_not_resume():
    from src.match_runtime.runtime import Runtime
    app = Runtime.__new__(Runtime)
    app.side,app.deadline,app.controller = 0,120*10**9,control.Controller()
    feedback = control.State(False,0.,0.,0.,(0,0,0),(0,0,0),12.)
    app.latest = (200*MS,50*MS,dict(action="push",vx_m_s=.4,vy_m_s=.1))
    def wire(t):
        return app.packet(now_ns=t,feedback_ns=t,pose_ns=t,feedback=feedback,
                          yaw_cw=0.,permit=True,stopped=False)
    assert wire(349*MS)[1]=="ok"
    assert wire(350*MS)==(control.ZERO,"expired")
    assert wire(351*MS)==(control.ZERO,"expired")


def test_br2_receives_no_invented_position_and_stale_camera_stops():
    from src.match_runtime.perception.native import Native,UNKNOWN
    native = Native(0,False,direct_br2=True)
    assert native.car.regular.action_filter is None
    obs = dict(units="mm",frame="field",decision_ns=150*MS,start_ns=0,
               time_s=.05,earliest_ns=50*MS,new_cam=True,opponent_xy=None,
               pieces=[],detections=[],visible_regions_mm=[])
    out = native.step(obs,(220.,1750.),.15)
    assert out.kin==UNKNOWN and "radar" not in out.raw["sample_age_s"]
    assert out.raw.get("decision_reason")!="tracker_timeout"
    assert np.isfinite(out.native).all()
    obs.update(new_cam=False,decision_ns=400*MS)
    assert native.step(obs,(230.,1750.),.4).native==(0.,0.)
