"""Local CPU tests. Real camera and motor APIs are never called."""
from __future__ import annotations
from types import SimpleNamespace as NS
import numpy as np
import cv2
import pytest
from hardware_v3.rival.tracker import PoseBuffer
from hardware_v3.field import d54
from hardware_v3.field.test_d54 import fixture
from strategy_v2.mind_camera import combine
from .geometry import LENSES,nominal,to_world,margin,shadow,coverage,samples
from .observer import GateObserver,ErrorBudget
from .guard import GuardAudit,challenge
from .line_lock import render,inspect
from .parallax import assess,simulated
from .stress import trial

cv2.setNumThreads(1)
POSE=(750.,1000.,180.)
POS=lambda t: POSE


def frame(t,x=292.,y=970.,*,kind="rook",team="red",duplicate=False,none=False,pose=POSE):
    poly=to_world(pose,nominal()["front"]).tolist()
    rows=[] if none else [dict(x=x,y=y,kind=kind,team=team,confidence=.9,
                                 team_confidence=.9,kind_confidence=.9)]
    if duplicate: rows.append(dict(rows[0],x=x+40))
    v=dict(frame="field",units="mm",visible_polygon_mm=poly,pieces=rows)
    return 7,combine({"front":(t,v)}),[],{"front":t}


def tracker():
    return GateObserver("red",LENSES,generation=7)


@pytest.mark.parametrize("team,x,y",[
    ("red",366.5,1000.),("red",33.5,1000.),("red",200.,733.5),
    ("white",2633.5,1000.),("white",2966.5,1000.),("white",2800.,1266.5)])
def test_full_disc_strict(team,x,y):
    assert margin((x,y),team)==0.


def test_guard_visibility_and_shadow():
    grid=samples(5.)
    reg=nominal()
    all_views=[reg["front"],reg["near"]]
    assert coverage(grid["throat"],(383.5,1000,180),all_views)["center_free_pct"]==0.
    assert coverage(grid["goal"],POSE,all_views)["full_free_pct"]==100.
    assert shadow((810.,1000.),(122.,900.),(460.,948.))
    assert not shadow((810.,1000.),(122.,900.),(460.,1310.))


def test_only_own_color_and_no_duplicate_count():
    for args in (dict(team="white"),dict(duplicate=True)):
        obs=tracker()
        for i in range(6):
            t=i*.05
            out=obs.ingest(frame(t,**args),POS,t+.05)
            assert out["observed_points"]==dict(red=0,white=0)
            assert out["lead"] is None


def test_inventory_limit_cannot_stack_kings():
    obs=tracker()
    for i in range(6):
        t=i*.05
        b=frame(t,kind="king")
        b[1]["pieces"].append(dict(b[1]["pieces"][0],y=1090.))
        out=obs.ingest(b,POS,t+.03)
    assert out["observed_points"]["red"]==0
    assert {v["state"] for v in out["tracks"]}=={"inventory_conflict"}


def test_replay_without_retimestamp_or_ghost_exit():
    obs=tracker()
    for i in range(5):
        t=i*.05
        out=obs.ingest(frame(t),POS,t+.02)
    assert out["observed_points"]["red"]==5
    assert not out["events"]
    assert not obs.ingest(frame(.20),POS,.23)["accepted"]
    missing=obs.ingest(frame(.25,none=True),POS,.27)
    assert missing["lead"] is None and missing["tracks"]==[] and not missing["events"]
    for i in range(6):
        t=.7+i*.05
        out=obs.ingest(frame(t,x=436.),POS,t+.02)
        assert not out["events"]


def test_opponent_box_veto_weak_identity_and_stale_tracks():
    obs=tracker()
    for i in range(5):
        t=i*.05
        b=frame(t,x=120.,pose=(900.,1000.,180.))
        out=obs.ingest(b,lambda ts:(900.,1000.,180.),t+.02,rival_at=lambda ts:(480.,980.))
        assert not out["tracks"]
    assert obs.diagnostics["rival_shadow"]==5
    for i in range(7):
        t=.4+i*.05
        out=obs.ingest(frame(t,kind=("rook","king")[i%2]),POS,t+.02)
        assert out["observed_points"]["red"]==0


def test_departure_challenges_model_without_claiming_lead():
    obs=tracker()
    events=[]
    for i,x in enumerate([290]*6+list(np.arange(300,441,10))+[440]*3):
        t=i*.05
        out=obs.ingest(frame(t,float(x)),POS,t+.02)
        events+=out["events"]
    assert len(events)==1 and events[0]["direction"]=="leave"
    assert events[0]["bracket_s"][0]<events[0]["bracket_s"][1]
    assert challenge(out,t+.025,.71,.22)["status"]=="positive_forecast_after_observed_departure"
    assert challenge(out,t+.025,.71,.22)["lead"] is None
    assert challenge(out,t+.2,.71,.22)["status"]=="insufficient_or_expired"


@pytest.mark.parametrize("error",["old_generation","future","stale","wrong_exposure","pose","bind","skew"])
def test_packet_validation(error):
    b=frame(.20)
    now=.23
    obs=tracker()
    if error=="old_generation": obs.reset(generation=8)
    if error=="future": now=.17
    if error=="stale": now=.42
    if error=="wrong_exposure": b[1]["pieces"][0]["last_seen"]=.11
    if error=="bind": b[1]["views"]=["near"]
    if error=="skew":
        b[1]["views"].append("near")
        b[1]["visible_regions_mm"]*=2
        b[3]["near"]=.17
    pose=PoseBuffer() if error=="pose" else POS
    out=obs.ingest(b,pose,now)
    assert not out["accepted"] and out["observed_points"] is None


def test_multi_camera_recent_stage_and_generation(tmp_path,monkeypatch):
    pair=d54.Pair(*fixture(tmp_path,monkeypatch),synthetic=True)
    class Rival:
        threshold=.7
        def detect(self,*args): return []
    class Chess:
        def detect(self,image,cal,pose):
            poly=[cal.to_field(p,pose).tolist() for p in cal.target_polygon]
            return dict(frame="field",units="mm",visible_polygon_mm=poly,
                 pieces=[dict(team="red",kind="rook",team_confidence=.98,kind_confidence=.93,
                               confidence=.93,x=311.,y=1014.)])
    centers={"front":(116,0,240),"near":(137,47,240)}
    stack=pair.stack(centers["front"],detector=Rival(),chess=Chess())
    guard=GuardAudit("red",stack,centers)
    for views,ready in pair.frames():
        b=stack.infer(views,POS)
        out=guard.observe(views,b,POS,lambda:ready+.01)
        assert out["accepted"] and len(out["tracks"])==1
        assert out["tracks"][0]["time_s"]==views["near"][0]
    assert out["observed_points"]["red"]==5
    assert out["confirmed_score"] is None
    stack.reset()
    assert not guard.observe(views,b,POS,lambda:ready+.01)["accepted"]


@pytest.mark.parametrize("team",["red","white"])
def test_line_consistency(team):
    shift=(20.,-17.)
    image,cal,center,pose,team=render(team,shift)
    result=inspect(image,cal,center,pose,team)
    assert result["suspect_pose"]
    assert np.linalg.norm(np.array(result["projected_minus_field_mm"])-shift)<2.
    assert inspect(*render(team,occluded=True)) is None


def test_line_veto_reaches_observer():
    image,cal,center,pose,_=render(offset=(18.,-14.))
    guard=GuardAudit("red",NS(generation=7,maps={"front":cal}),{"front":center})
    views={"front":(.2,image)}
    diag=guard.observe(views,frame(.2,pose=pose),lambda t:pose,lambda:.25)
    assert diag["reason"]=="field_line_disagreement"
    assert guard.observe(views,frame(.2,pose=pose),POS,lambda:.25)["reason"]=="pose_changed_since_projection"


def test_height_test_rejects_gaps_drift_and_movement():
    rows,poses,c,t=simulated(8,34.,sigma=.5)
    assert assess(rows,poses,c,t)["status"]=="raised_veto"
    assert assess(*simulated(8,17.,sigma=.5))["status"]=="plane_consistent"
    assert assess(*simulated(8,17.,moving=True))["status"]=="unknown"
    assert assess(rows[:10]+rows[18:],poses,c,t)["status"]=="unknown"
    assert assess(rows,poses,c,t+.5)["status"]=="unknown"
    # Correlated pose error can completely mask the height signal.
    assert assess(*simulated(8,34.,drift=True,sigma=.5))["status"]=="plane_consistent"


def test_crossing_coverage_and_bias_limits():
    for seed in [42800,42801]:
        clean=list(trial(seed,"clear"))[1][1]
        assert clean["correct"]==2
        assert list(trial(seed,"occlusion"))[1][1]["correct"]==0
        assert list(trial(seed,"near_miss"))[1][1]["extra"]==0
    with pytest.raises(ValueError): ErrorBudget(position_mm=-1)
