"""Synthetic sensor ingress, real ONNX stack, no physical devices or port."""
from queue import Queue
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from hardware_v3.field import record,session
from .closed_loop import models,synthetic,replay,WholePolicy,STEP_NS
from .live_shadow import LiveShadow
from .shadow_eval import evaluate


@pytest.fixture()
def case(tmp_path):
    cv2.setNumThreads(1)
    motion,*rig = synthetic(tmp_path)
    obj = session.load(tmp_path)
    start = motion["start_ns"]
    clock = [start]
    with models() as root:
        def build(**kw):
            return LiveShadow(*rig,root,team="red",synthetic_clock=lambda:clock[0],**kw)
        def send(live,e):
            k = e["camera"]
            p = obj["profiles"][k]
            image = session.load_image(tmp_path/e["image"],p["size"])
            assert live.image(e,p,image)
            image.fill(0)
        yield SimpleNamespace(build=build,send=send,clock=clock,start=start,root=root,
                              motion=motion,rig=rig,obj=obj,tmp_path=tmp_path)


@pytest.mark.parametrize("gold,alt",[(False,True),(True,False)])
def test_stream_matches_replay(case,gold,alt):
    c=case
    shadow=c.build(golden=gold,alternate=alt)
    shadow.begin()
    for i in range(18):
        t=c.start+i*STEP_NS
        c.clock[0]=t
        assert shadow.pose(t,450.,1000.,0.)
        assert shadow.poll() and not shadow.poll()
        c.clock[0]=t+60_000_000
        assert shadow.pose(t+50_000_000,450.,1000.,0.)
        for e in c.obj["events"]:
            if e["sensor_ns"]==t+50_000_000:
                c.send(shadow,e)
        assert shadow.process()==(i not in range(6,10))
        assert not shadow.process()
        c.clock[0]=t+100_000_000
        shadow.pose(c.clock[0],450.,1000.,0.)
    result=shadow.finish()
    other=WholePolicy("red", record_only=True,models_root=c.root)
    expected=replay(c.tmp_path,dict(c.motion,golden=gold),*c.rig,other,75.,alternate=alt)
    rows=result["rows"]
    assert result["sent_frames"]==0 and result["shadow_only"]
    assert result["counters"]["processed"]==14
    assert [r["action"] for r in rows]==[r["action"] for r in expected["rows"]]
    assert sum(bool((r["observation"] or {}).get("fix")) for r in rows)==expected["fixes"]>0
    audited = evaluate(result, lambda _:(None,None), {})["policy_usage"]
    for name in ("calls","cameras","fixes","late_calls","delayed"):
        assert audited[name] == expected["policy_usage"][name]
    if not gold:
        assert rows[1]["observation"] and rows[1]["policy_use"] is None
        assert audited["cameras"] < result["fresh"]
    assert rows[10]["action"]=="stop" and rows[-1]["reason"]=="end"
    assert not shadow.pose(c.clock[0],1.,1.,1.)
    with pytest.raises(ValueError,match="one round"):
        shadow.begin()
    session.write(c.tmp_path/"shadow.json",result)


def test_clock_and_rig(case):
    c=case
    with pytest.raises(ValueError):
        LiveShadow(*c.rig,c.root,team="red")
    m=c.build(phase_ms=50.)
    m.begin()
    assert not m.poll()
    with pytest.raises(ValueError,match="future"):
        m.pose(c.start+1,0.,0.,0.)
    c.clock[0]+=60_000_000
    assert m.poll()
    assert m.pose(c.start,450.,1000.,0.)
    with pytest.raises(ValueError,match="out of order"):
        m.pose(c.start,450.,1000.,0.)
    a,b=c.obj["events"][:2]
    with pytest.raises(ValueError,match="profile"):
        m.image(a,{},np.zeros((192,320,3),np.uint8))
    c.send(m,a)
    with pytest.raises(ValueError,match="duplicate"):
        c.send(m,a)
    c.send(m,b)
    assert not m.process()  # no later pose
    c.clock[0]+=90_000_000
    m.pose(c.clock[0],450.,1000.,0.)
    assert not m.process()  # gap over 100 ms
    c.clock[0]=c.start+350_000_000
    assert not m.process() and m.stats["expired_input"]==2
    assert m.poll() and m.stats["skipped_ticks"]==1
    c.clock[0]=m.end
    assert m.poll() and m.closed
    assert m.finish()["rows"][-1]["action"]=="stop"


def test_early_front_fix_live_and_replay(case):
    c = case
    shadow = c.build(golden=True, timed_gold=True, alternate=True)
    shadow.begin()
    for i in range(4):
        t = c.start + i*STEP_NS
        c.clock[0] = t
        shadow.pose(t,450.,1000.,0.)
        assert shadow.poll()
        if i == 3:
            break
        c.clock[0] = t + 60_000_000
        shadow.pose(t + 50_000_000,450.,1000.,0.)
        for event in c.obj["events"][2*i:2*i+2]:
            if event["camera"] == "front":
                event = dict(event, sensor_ns=event["sensor_ns"] - 20_000_000)
            c.send(shadow,event)
        assert shadow.process()
    live = shadow.finish()
    assert live["timed_gold"] and live["sent_frames"] == 0
    assert evaluate(live,lambda _:(None,None),{})["policy_usage"]["fixes"] == live["fixes"]
    assert live["fixes"] > 0 and not live["rejected"].get("gold_unsynced")
    for row in live["rows"]:
        obs = row["observation"]
        if obs and obs["fix"]:
            assert obs["fix"]["cameras"] == ("front",)
            assert row["gold_clock"]["used_s"] == obs["fix"]["time_s"]
            assert row["gold_clock"]["last_age_ms"] == 120.

    path = c.tmp_path/"skewed"
    path.mkdir()
    motion,*rig = synthetic(path,front_lead_ms=20.)
    car = WholePolicy("red",record_only=True,models_root=c.root)
    expected = replay(path,dict(motion,golden=True),*rig,car,75.,timed_gold=True,alternate=True)
    assert expected["timed_gold"] and expected["sent_frames"] == 0
    assert not expected["rejected"].get("gold_unsynced")
    assert [r["gold_clock"] for r in expected["rows"][:4]] == [
        r["gold_clock"] for r in live["rows"][:4]]


def test_skew_replaced_and_expired(case):
    c=case
    m=c.build()
    m.begin()
    a,b=c.obj["events"][:2]
    m.pose(c.start,450.,1000.,0.)
    c.clock[0]+=100_000_000
    m.pose(c.clock[0],450.,1000.,0.)
    c.send(m,a)
    c.send(m,dict(b,sensor_ns=c.start+86_000_000,received_ns=c.clock[0],copied_ns=c.clock[0]))
    assert not m.process()
    for i in range(1,4):
        t=c.start+i*STEP_NS
        c.clock[0]=t+60_000_000
        m.pose(t+50_000_000,450.,1000.,0.)
        for e in c.obj["events"][2*i:2*i+2]:
            c.send(m,e)
        assert m.process()
    assert m.stats["replaced_observation"]==2
    c.clock[0]+=300_000_000
    assert m.poll() and m.stats["expired_mail"]==1
    assert m.rows[-1]["observation"] is None and m.rows[-1]["action"]=="stop"


def test_recorder_tap(monkeypatch):
    req=SimpleNamespace(request=SimpleNamespace(sequence=1),
        get_metadata=lambda:dict(SensorTimestamp=100,ScalerCrop=[0,0,64,48]),
        make_array=lambda key:np.zeros((48,64,3),np.uint8),release=lambda:None)
    camera=SimpleNamespace(wait=lambda job,timeout:job,capture_request=lambda wait:req)
    monkeypatch.setattr(record,"now",lambda:200)
    opts=SimpleNamespace(size=(64,48),frames=1,optics="lens",lens=None,save_every=2)
    calls=[]
    def receive(e,p,img):
        calls.append(e["sensor_ns"])
        assert not img.flags.writeable
        p["crop"].clear()
        e.clear()
    q=Queue(1)
    profile,events=record.collect(camera,"front","sensor",opts,q,on_frame=receive)
    assert calls==[100] and profile["crop"]==[0,0,64,48]
    assert events[0]["storage"]=="saved" and q.get_nowait()[1].flags.writeable


def test_workers_and_explicit_pi(case,monkeypatch):
    from threading import Event
    c=case
    m=c.build()
    with pytest.raises(ValueError,match="new Pi observer"):
        m.capture(SimpleNamespace(pi=True))
    event=Event()
    original=m.process
    def process():
        result=original()
        if result:
            event.set()
        return result
    monkeypatch.setattr(m,"process",process)
    with m.workers():
        m.begin()
        c.clock[0]+=60_000_000
        m.pose(c.start+50_000_000,450.,1000.,0.)
        for e in c.obj["events"][:2]:
            c.send(m,e)
        assert event.wait(5.)
    assert m.closed and m.finish()["sent_frames"]==0 and m.stats["processed"]==1


def test_worker_error_is_visible(case,monkeypatch):
    from threading import Event
    m=case.build()
    started=Event()
    def fail():
        started.set()
        raise RuntimeError("detector failure")
    monkeypatch.setattr(m,"process",fail)
    with pytest.raises(RuntimeError,match="detector failure"):
        with m.workers():
            assert started.wait(5.)
    assert m.closed and m.rows[-1]["action"]=="stop"
