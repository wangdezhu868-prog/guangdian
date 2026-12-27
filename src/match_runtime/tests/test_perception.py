"""Sensor-only tests and a fixed-board integration check with all three CPU models."""
import pytest

from src.match_runtime.perception import Perception, Replay, MS, planner_frame
from src.match_runtime.perception.memory import Memory

CAR = (1500.,1000.)
AREA = [[[850.,600.],[1400.,600.],[1400.,1400.],[850.,1400.]]]


def piece(x=1150.,y=960.,kind="pawn"):
    return dict(x=x,y=y,kind=kind,team="red",detector_score=.98,value=1)


def test_missed_piece_and_later_new_detections_rejoin_candidates():
    m = Memory()
    m.update(50*MS,CAR,[piece()],AREA)
    before = m.predict(150*MS,CAR,{50*MS},0)
    assert len(before)==1 and before[0]["observed"]
    m.update(200*MS,CAR,[],AREA)
    m.update(350*MS,CAR,[],AREA)
    assert not m.predict(450*MS,CAR,set(),0)
    m.update(500*MS,CAR,[piece(),piece(1220.,830.,"rook")],AREA)
    after = m.predict(600*MS,CAR,{500*MS},0)
    assert m.removed==1 and m.births==2 and len(after)==2
    assert all(p["seen_ns"]==500*MS and p["id"]!=before[0]["id"] for p in after)
    assert {p["value"] for p in after}=={1,5}


def test_empty_first_batch_and_full_inventory_do_not_lock_the_pool():
    m = Memory()
    m.update(0,CAR,[],AREA)
    m.update(150*MS,CAR,[piece(500.+i%8*80.,300.+i//8*80.) for i in range(32)],[])
    rows = m.predict(150*MS,CAR,{150*MS},0)
    assert len(rows)==32
    m.update(300*MS,CAR,[piece(1210.,850.,"king")],[])
    rows = m.predict(350*MS,CAR,{300*MS},0)
    assert len(rows)==32 and sum(p["observed"] for p in rows)==1
    assert any(p["kind"]=="king" and p["value"]==10 for p in rows)


def test_blind_contact_motion_preserves_age_and_fresh_odometry_can_arrive_later():
    m = Memory()
    t = 50*MS+371
    m.update(t,CAR,[piece(1318.,1000.)],[])
    a = m.predict(t+150*MS,(1460.,1000.),set(),0)[0]
    assert a["x"]<1300. and not a["observed"] and a["age_s"]==pytest.approx(.15)
    # No decision-time prediction is committed as a future sensor sample.
    m.update(t+110*MS,(1470.,1000.),[],[])
    b = m.predict(t+200*MS,(1450.,1000.),set(),0)[0]
    assert b["seen_ns"]==t and b["age_s"]==pytest.approx(.2)
    assert m.predict(t+3000*MS,CAR,set(),0)==[]
    with pytest.raises(ValueError):
        m.update(t+110*MS,CAR,[],[])
    m.reset()
    assert not m.predict(0,CAR,set(),0)


def test_real_onnx_clocked_pair_then_opposite_view_and_reset():
    from src.match_runtime.perception.native import Native, UNKNOWN
    scene = Replay()
    vision = Perception(*scene.rig)
    assert vision.chess.runtime==vision.foot.net.get_providers()==(
        vision.edge.session.get_providers())==["CPUExecutionProvider"]
    scene.step((0.,0.),50)
    t = scene.time_ns
    images = scene.frames(scene.pose[:2],t)
    timing = vision.infer(images,t,scene.pose,ready_ns=t+85*MS)
    assert timing["chess_views"]==["rear"] and timing["foot_views"]==["front"]
    assert all(timing[k]>0. for k in ("foot_ms","edge_ms","chess_ms"))
    assert not vision.observe(t+85*MS-1,scene.pose[:2])["new_cam"]
    scene.step((0.,0.),100)
    first = vision.observe(scene.time_ns,scene.pose[:2])
    assert first["new_cam"] and first["source"]=="synthetic" and len(first["pieces"])>=2
    assert first["opponent_xy"] is None  # even a valid first fix needs confirmation
    assert all(p["seen_ns"]==t and p["age_s"]==pytest.approx(.1) for p in first["pieces"])
    native = Native(0,True,fast_switch=True)
    out = native.step(first,scene.pose[:2],scene.time_ns/1e9)
    assert out.kin==UNKNOWN and out.raw["phase"]=="golden"
    assert out.raw["switch_gate"]=="native"
    with pytest.raises(ValueError):
        vision.infer(images,t,scene.pose,ready_ns=t+120*MS)
    scene.step((-.30,0.),50)
    u = scene.time_ns
    view = scene.frames(scene.pose[:2],u)
    assert vision.infer(view,u,scene.pose,ready_ns=u+80*MS)["chess_views"]==["front"]
    scene.step((-.3,0.),100)
    second = vision.observe(scene.time_ns,scene.pose[:2])
    assert second["new_cam"] and second["memory"]["predicted"]>0
    assert any(p["seen_ns"]==t and not p["observed"] for p in second["pieces"])
    out = native.step(second,scene.pose[:2],scene.time_ns/1e9)
    if second["opponent_observed"]:
        assert out.kin==(*second["opponent_xy"],*second["opponent_vxy"],second["opponent_age_s"])
    assert len(planner_frame(second))==32
    repeat = vision.observe(scene.time_ns+1,scene.pose[:2])
    assert not repeat["new_cam"] and not repeat["detections"]
    assert not any(p["observed"] for p in repeat["pieces"])
    aged = vision.observe(u+300*MS,scene.pose[:2])
    assert aged["opponent_xy"] is aged["opponent_vxy"] is aged["edge"] is None
    assert native.step(aged,scene.pose[:2],aged["decision_ns"]/1e9).native==(0.,0.)
    native.reset(False)
    stopped = native.step(first,CAR,.15)
    assert stopped.kin==UNKNOWN and native.car.regular.tick_count==1
    assert stopped.raw.get("decision_reason")!="radar_timeout"
    with pytest.raises(ValueError,match="clock"):
        native.step(second,CAR,.31)
    vision.reset()
    assert not vision.observe(0,CAR)["pieces"]
    skew = {"front":t,"rear":t+10*MS}
    with pytest.raises(ValueError):
        vision.infer(images,skew,scene.pose,ready_ns=t+90*MS)
    vision.infer(images,skew,dict.fromkeys(skew,(*CAR,0.)),ready_ns=t+90*MS)
    rearm = vision.observe(t+100*MS,CAR)
    assert rearm["timing"]["chess_views"]==["rear"]
    assert all(p["seen_ns"]==t+10*MS for p in rearm["pieces"])
    assert all(p["age_s"]==pytest.approx(.09) for p in rearm["pieces"])


def test_opponent_camera_rechecks_fresh_track_without_redating_it(monkeypatch):
    from types import SimpleNamespace
    scene = Replay()
    eye = Perception(*scene.rig)
    monkeypatch.setattr(eye.foot,"detect",lambda image,k,t: [])
    eye.fix = SimpleNamespace(time_s=.05,xy=(2326,870),velocity=(-40.,66.))
    for t,next_view in ((200,"front"),(350,"rear")):
        scene.step((0.,0.),t-scene.time_ns//MS)
        images = scene.frames(scene.pose,scene.time_ns)
        rec = eye.infer(images,scene.time_ns,scene.pose,ready_ns=(t+80)*MS)
        obs = eye.observe((t+100)*MS,scene.pose[:2])
        assert rec["foot_views"]==["front"] and eye.foot_view==next_view
        assert obs["opponent_seen_ns"]==50*MS and not obs["opponent_observed"]
        assert (obs["opponent_xy"] is None)==(t==350)


def test_controlled_push_contacts_and_score_are_not_given_to_inference():
    scene = Replay()
    before = scene.truth()
    assert scene.pose==(*CAR,0.) and scene.score()==scene.goals()==0
    with pytest.raises(ValueError):
        scene.frames(CAR,5*MS)
    with pytest.raises(ValueError):
        scene.step((-.65,0.))
    for _ in range(27):
        scene.step((-.30,0.))
        if scene.goals():
            break
    assert scene.score()>0 and scene.goals()>0
    assert scene.truth()["pieces"]!=before["pieces"] and scene.pose[0]<CAR[0]
    assert set(scene.frames(scene.pose[:2],scene.time_ns))=={"front","rear"}


def test_planner_keeps_field_coordinates_and_prediction_age_without_fabricating_a_hit():
    from copy import deepcopy
    old = dict(piece(2100.,785.,"king"),team="white",observed=False,seen_ns=50*MS,age_s=.25)
    recent = dict(piece(980.,945.),observed=True,seen_ns=200*MS,age_s=.1)
    packet = dict(units="mm",frame="field",decision_ns=300*MS,pieces=[old,recent],
                  detections=[recent])
    before = deepcopy(packet)
    table = planner_frame(packet)
    assert packet==before
    assert table.shape==(32,4) and table[:2].tolist()==[[2100.,785.,1.,10.],[980.,945.,0.,1.]]
    assert (table[2:,0]==-1).all() and (table[2:,3]==0).all()
    packet["decision_ns"] += 150*MS
    for h in packet["pieces"]:
        h["age_s"] += .15
    assert planner_frame(packet)[0].tolist()==[2100.,785.,1.,10.]
    old["age_s"] = 0.
    with pytest.raises(ValueError,match="exposure"):
        planner_frame(packet)


def test_real_head_only_and_protection_at_first_push_waypoint():
    import numpy as np
    from strategy_v2.mini_push import BLITZ,PushSkillLibraryCPU
    from src.match_runtime.perception.native import _filter
    skills = PushSkillLibraryCPU(0)
    own = np.asarray(CAR)
    skills.exec_skill,skills.exec_phase,skills.exec_pphase = 0,2,3
    skills.exec_meta[1] = 2.
    skills.exec_route[:] = [1100.,1000.]
    skills.best_aff[BLITZ,0] = 1.
    assert _filter(skills,own,.3,BLITZ,False,True)==(BLITZ,True,"early_commit")
    assert _filter(skills,own,.3,BLITZ,False,False)==(BLITZ,False,"native")
    skills.exec_route[2] = own
    assert _filter(skills,own,.3,BLITZ,True,True)==(0,False,"protected")
    skills.exec_phase = 3
    assert _filter(skills,own,.3,BLITZ,False,True)==(0,False,"protected")
