"""Pixel-level controls, information boundaries, and simulated wheel reversals."""
from copy import deepcopy
from types import SimpleNamespace
import json

import cv2
import numpy as np
import pytest

from . import edge_data as d,edge_view as view,edge_signal as signal,edge_loop as e
from . import edge_score as score,edge_stress as stress,edge_stop,edge_joint
from . import test_front_shadow as fixture
from .edge_shadow import EdgeShadow
from .scenes import scene

rig = fixture.rig


@pytest.mark.parametrize("pose,present",[
    ((305.,45.,0.),True),((260.,425.,0.),True),((190.,-825.,0.),True),((405.,150.,0.),False)])
def test_unchanged_pixels_and_exact_erasure(pose,present):
    seed = 8130000
    original,tag = scene(seed,target=present,pose=pose)
    im,label,mask = d.render(seed,pose,present)
    blank,other,raw = d.render(seed,pose,present,erase=True)
    np.testing.assert_array_equal(original,im)
    np.testing.assert_array_equal(tag,label)
    np.testing.assert_array_equal(label,other)
    np.testing.assert_array_equal(mask,raw)
    influence = cv2.dilate(mask,np.ones((11,11),np.uint8))
    assert np.array_equal(im[influence==0],blank[influence==0])
    if mask.any():
        assert present and np.any(im!=blank)
    else:
        assert np.array_equal(im,blank)


def test_visible_and_ground_labels_never_mix():
    raw = np.zeros(15)
    m = np.zeros((192,320),np.uint8)
    assert d.target(raw,m)[7]==0
    raw[7] = 1.
    assert d.target(raw,m)[7]==1
    m[:100,315:] = 1
    assert d.target(raw,m)[7]==2
    m[:100,290:] = 1
    tag = d.target(raw,m)
    assert tag[7]==3 and tag[0]==1 and tag[1:3].tolist()==[305,50]
    out = np.zeros((7,12,20),np.float32)
    out[:,3,19] = [1,.0625,.125,-15/16,-50/16,2.,50/16]
    hit = view.decode(out)
    assert set(hit)=={"score","box"} and view.iou(hit["box"],tag[3:7])==1.
    out[1,3,19] = np.nan
    assert view.decode(out) is None
    assert view.decode(np.zeros((7,24,40))) is None


@pytest.mark.parametrize("side",[-1,1])
def test_trend_requires_real_clock_and_is_symmetric(side):
    tr = signal.Trend()
    assert tr.step(50,160+side*50) is None
    assert tr.step(100,160+side*60) is None
    assert tr.step(150,160+side*70)["phase"]=="out"
    assert tr.step(200,None) is None
    assert tr.step(400,160+side*70) is None
    assert tr.step(450,160+side*60) is None
    assert tr.step(500,160+side*50)["phase"]=="in"
    with pytest.raises(ValueError):
        tr.step(500,160.)


def test_rear_and_front_guards_fail_closed():
    xy = (450.,1000.)
    packet = dict(views=["front","rear"],pieces=[[790.,1000.]])
    clear = lambda known,rear=False:e.policy.rear_check(known,xy,rear,{"pieces":1},packet)
    assert clear(False)=="unknown" and clear(True,True)=="rear_view" and clear(True)=="open"
    packet["pieces"][0] = [200.,1050.]
    assert clear(True)=="piece"
    packet["pieces"][0] = [float("nan"),1050.]
    assert clear(True)=="invalid"
    assert not e.policy.trigger(None,xy,dict(side=1,phase="out"))
    assert not e.policy.trigger(dict(cameras=["rear"],xy=[840.,1100.]),xy,dict(side=1,phase="out"))
    ahead = dict(cameras=("front",),xy=[840.,1100.])
    assert e.policy.trigger(ahead,xy,dict(side=1,phase="out"))
    assert not e.policy.trigger(ahead,xy,dict(side=1,phase="in"))


def test_unready_signal_and_old_camera_cannot_brake_or_launch_motion():
    events = [dict(ms=t,ready=t+92,proposal=True,edge=dict(phase="out")) for t in (50,200,350)]
    assert edge_stop.notice(events,300)
    events[1]["ready"] = 301
    assert not edge_stop.notice(events,300)
    events[1]["ready"] = 292
    gate = edge_stop.Caution("stale",events,"edge")
    cmd = dict(action="active_recon_raid",vx_m_s=.298,vy_m_s=0.)
    unseen = dict(policy_use=None)
    assert gate.decide(150,unseen,cmd,None,False)[0]==cmd
    assert gate.decide(300,unseen,cmd,None,False)[0]==e.policy.ZERO
    assert gate.decide(600,unseen,cmd,None,False)[1]["action"]=="no_fix"


def test_clear_flips_only_one_sample_and_preserves_hold():
    seq = np.zeros((1,13,2),np.int32)
    seq[0,:3] = [[200,100],[-200,100],[-200,-100]]
    orig = seq.copy()
    raw = np.array([[1,10000,2,2,3,-3,2]],np.int32)
    packed = stress.code_pairs(raw)
    table = stress.lookup(seq,np.array([True]))
    moved = table[0,packed[0,raw[0]!=10000]-1]
    np.testing.assert_array_equal(moved,[[200,100],[0,100],[-200,100],[-200,0],[0,0],[-200,100]])
    assert packed[0,1]==10000
    np.testing.assert_array_equal(seq,orig)
    assert np.array_equal(moved,stress.oracle_series(seq[0],raw[0],True)[0])


def test_replay_rejects_future_frames_and_stale_control():
    k = (8130000,415,"return","watch","fixed")
    z = e.runs.unpack(e.name(d.ROOT/"matches","room",k))
    expected = score.evidence(z)
    assert expected["edge_out"]==300
    bad = deepcopy(z)
    bad["evidence"][3]["ready"] += 1
    with pytest.raises(ValueError,match="retimed"):
        score.evidence(bad)
    with e.path_context(k),e.policy.vehicle(z["evidence"],"room",False):
        with pytest.raises(ValueError):
            e.p.replay(z)
    for s in z["moving_samples"]:
        g = s["motion"]["guard"]
        if g["action"]=="room":
            assert g["age_ms"]<450 and g["rear"]=="open"


def test_reversal_sensitivity_keeps_both_415_cases():
    obj = json.loads((d.ROOT/"stress.json").read_bytes())
    for seed in (8130000,8240006):
        k = str(seed)+"_415_return_watch_fixed"
        line = obj["table"][k]
        assert line["flip"]["full"] and line["room"]["full"]
        assert (line["flip"]["guard"]==0)==(seed==8130000)
        assert line["room"]["guard"]>0


def test_joint_only_uses_ready_prefix_before_first_stop():
    k = (8240008,510,"return","watch","fixed")
    z = e.runs.unpack(e.name(d.ROOT/"matches","watch",k))
    assert edge_joint.selects_early(z)
    z["evidence"] = [v for v in z["evidence"] if v["ready"]<=300]
    assert edge_joint.selects_early(z)
    next(v for v in z["evidence"] if v["ms"]==200)["ready"] = 301
    assert not edge_joint.selects_early(z)


def test_joint_rejects_later_motion_substitution():
    k = (8240008,510,"return","watch","fixed")
    z = e.runs.unpack(e.name(d.ROOT/"matches","watch",k))
    branch = e.runs.unpack(e.name(d.ROOT/"stop","edge",k))
    edge_joint.replay(z,branch,"room")
    assert branch["moving_samples"][2]["motion"]["applied"]==e.policy.ZERO
    branch["moving_samples"][-1]["motion"]["applied"] = e.policy.RETREAT.copy()
    with pytest.raises(ValueError,match="recapture needed"):
        edge_joint.replay(z,branch,"room")


def test_side_channel_is_bounded_independent_and_expires(monkeypatch,rig):
    model = SimpleNamespace(cut=.4,digest="dummy",detect=lambda im:None)
    monkeypatch.setattr(fixture,"FrontShadow",lambda *a,**kw:EdgeShadow(*a,visible=model,**kw))
    feed = fixture.Feed(rig)
    live = feed.live
    feed.pair(50)
    assert live.process()
    mail = live.mail
    feed.extra(100)
    assert live.process() and live.side_counts["replaced"]==1
    assert live.side_step() and not live.side_step()
    assert not live.side_events[-1]["paired"] and live.mail is mail
    feed.extra(150)
    assert live.process()
    feed.advance(450)
    assert live.side_step() and live.side_counts["expired"]==1
    out = live.finish()
    assert out["sent_frames"]==0 and len(out["edge_shadow"]["events"])==1


def test_late_computation_cannot_seed_the_next_side_frame(monkeypatch,rig):
    model = SimpleNamespace(cut=.4,digest="dummy")
    monkeypatch.setattr(fixture,"FrontShadow",lambda *a,**kw:EdgeShadow(*a,visible=model,**kw))
    feed = fixture.Feed(rig)
    live = feed.live
    def slow(im):
        feed.advance(350)
        return dict(box=[0.,0.,100.,90.],score=.8)
    model.detect = slow
    feed.pair(50)
    assert live.process() and live.side_step()
    assert not live.side_events and live.monitor.visible.last==-1
    assert live.side_counts["expired"]==1
    live.finish()
