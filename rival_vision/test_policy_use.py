"""Single-slot camera, first-use and serial policy timing regressions. No devices."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import closed_loop as c
from . import shadow_eval as ev

MS = 1_000_000
START = 1_000_000_000
GOOD = (bytes([123])+bytes(21)+bytes([123,125])).hex()
DISABLED = (bytes([123,1])+bytes(20)+bytes([122,125])).hex()


def test_consumption_archive_recomputes_from_probe():
    folder = Path(__file__).resolve().parent / "results" / "consumption"
    reports = json.loads((folder/"probe.json").read_text("utf8"))
    audited = [ev.evaluate(r, *ev.probe_reference(r)) for r in reports]
    assert json.loads(json.dumps(audited, allow_nan=False)) == json.loads((folder/"eval.json").read_text("utf8"))
    assert [(r["fresh"], s["policy_usage"]["cameras"], s["policy_usage"]["fixes"])
            for r,s in zip(reports,audited)] == [(13,11,10),(13,13,10)]
    for row in json.loads((folder/"playback.json").read_text("utf8")):
        base,extra = row["heartbeat"],row["heartbeat_ready"]
        assert row["source"] == "synthetic"
        assert base["transmitted"] == extra["transmitted"] == 0
        assert base["distinct_ok"] == extra["distinct_ok"] > 0
        assert {t["slot_ns"] for t in base["trace"]} < {t["slot_ns"] for t in extra["trace"]}


class Car:
    setting = "observe"
    regular = SimpleNamespace(side=0)
    reports = ()
    def reset(self, *, golden):
        self.golden = golden

    def command(self, packet, **kwargs):
        return dict(action="push", vx_m_s=.1, vy_m_s=0.)


def observation(t):
    return dict(time_s=t,frame="field",units="mm",pieces=[],views=list(c.VIEWS))


def run(tmp_path, monkeypatch, times=(50,), hits=(True,), *, golden=False,
        lag=10., slow=None, disable=False):
    # Session parsing and camera inference have independent integration tests.
    # Keep real mailbox, control loop, feedback codec and replay scheduling here.
    clock = [0.]
    responses = iter(hits)
    delays = iter([slow] if slow else [])
    class Stack:
        tracker = SimpleNamespace(rejected={})
        def infer(self, frames, at):
            clock[0] += .002
            return 1, observation(frames["front"][0]), [], c.VIEWS

        def publish(self, staged, batch, at, now):
            packet = batch[1]
            t = packet["time_s"]
            fix = (SimpleNamespace(time_s=t,cameras=["front"],xy=(600.,1000.),velocity=(10.,0.))
                   if next(responses) else None)
            staged.camera(t, packet, fix.xy if fix and staged.golden else None)
            if fix and not staged.golden:
                staged.radar(t, fix.xy, fix.velocity)
            return fix

    class TimedCar(Car):
        def command(self, packet, **kwargs):
            clock[0] += next(delays,.002)
            return super().command(packet,**kwargs)

    views = dict.fromkeys(c.VIEWS)
    events = [dict(camera=k,sensor_ns=START+t*MS,received_ns=START+(t+1)*MS,
                   copied_ns=START+(t+2)*MS,storage="saved") for t in times for k in c.VIEWS]
    obj = dict(profiles=views,origin_ns=START,source="synthetic",events=events)
    path = tmp_path/"session.json"
    path.write_text("test")
    monkeypatch.setattr(c.session,"load",lambda _:obj)
    monkeypatch.setattr(c,"camera_stack",lambda *a:(views,Stack()))
    monkeypatch.setattr(c.calibrate,"frame",lambda *a:None)
    monkeypatch.setattr(c,"perf_counter",lambda:clock[0])
    def stream(t,**payload):
        return dict(sample_ns=START+t*MS,ready_ns=START+t*MS,**payload)
    m = dict(session_sha256=c.digest(path),clock=c.session.CLOCK,source="synthetic",
             start_ns=START,end_ns=START+750*MS,team="red",golden=golden,heading_cw_deg=0.,
             poses=[stream(t,pose=[500,1000,0]) for t in range(0,751,10)],
             feedback=[stream(t,feedback_hex=DISABLED if disable and t==180 else GOOD)
                       for t in range(0,751,10)])
    return c.replay(tmp_path,m,views,views,views,TimedCar(),lag)


def test_only_newest_complete_batch_reaches_consumer(tmp_path,monkeypatch):
    r = run(tmp_path,monkeypatch,(20,70),(True,False))
    assert r["dropped"]["replaced_observation"] == 1
    assert [j["published_ns"] for j in r["jobs"]] == [None,START+150*MS]
    row = r["rows"][1]
    assert row["camera_ns"]["front"] == START+70*MS
    assert row["fix"] is None and row["reason"] == "radar_timeout"
    assert row["policy_use"] is None and r["policy_usage"]["calls"] == 0


@pytest.mark.parametrize("golden",[False,True])
def test_mail_expires_at_poll_in_both_phases(tmp_path,monkeypatch,golden):
    r = run(tmp_path,monkeypatch,(0,),golden=golden,lag=251.)
    assert r["dropped"]["expired_mail"] == 1
    assert r["jobs"][0]["published_ns"] is None
    assert r["fixes"] == r["policy_usage"]["calls"] == 0


def test_late_policy_is_serial_and_stopped(tmp_path,monkeypatch):
    r = run(tmp_path,monkeypatch,lag=None,slow=.32)
    rows = r["rows"]
    assert rows[1]["action"] == "stop" and rows[1]["reason"] == "late_policy"
    assert rows[1]["request_m_s"] == [0.,0.] and rows[1]["preview_frame_hex"] == c.ZERO.hex()
    assert r["policy_usage"]["late_calls"] == 1 and r["dropped"]["skipped_ticks"] == 1
    assert rows[2]["decision_ns"] == rows[1]["preview_ns"]
    assert all(a["preview_ns"] <= b["decision_ns"] for a,b in zip(rows,rows[1:]))
    assert rows[-1]["decision_ns"] == START+750*MS


def test_prepreview_feedback_latches_even_after_reenable(tmp_path,monkeypatch):
    r = run(tmp_path,monkeypatch,lag=None,slow=.055,disable=True)
    first = r["rows"][1]
    assert first["action"] == "push" and first["preview_gate"] == "inhibit"
    assert first["feedback_ns"] == START+150*MS
    assert first["preview_feedback_ns"] == first["preview_pose_ns"] == START+200*MS
    assert all(row["preview_frame_hex"] == c.ZERO.hex() for row in r["rows"])


@pytest.mark.parametrize("retry_ms",[250,350])
def test_delivery_is_not_use_and_stale_recovery_is_rejected(retry_ms):
    diagnostics = Counter()
    trace = c.InputTrace(c.session.STALE_NS,diagnostics)
    loop = c.SensorLoop(c.Policy(Car(),trace=trace))
    fix = dict(time_s=.05,cameras=["front"],xy=(600.,1000.),velocity=(10.,0.))
    obs = dict(exposure_ns=dict.fromkeys(c.VIEWS,START+50*MS),ready_ns=START+90*MS,fix=fix)
    packet = c.Pending(False)
    packet.camera(.05,observation(.05),None)
    packet.radar(.05,fix["xy"],fix["velocity"])
    assert trace.deliver(loop,packet,obs["exposure_ns"],obs["ready_ns"],START+100*MS,fix)
    rows = []
    for t in (100,retry_ms,retry_ms+50):
        stamp = START+t*MS
        if t > 100:
            loop.pose(t/1000,(500.,1000.))
        cmd = trace.tick(loop,stamp,t/1000)
        rows.append(dict(tick_ns=stamp,done_ns=stamp+MS,observation=obs if t==100 else None,
                         policy_use=cmd.get("policy_use"),ages_s=cmd.get("sample_age_s"),
                         action=cmd["action"],reason=cmd.get("decision_reason")))
    assert rows[0]["reason"] == "pose_timeout" and rows[0]["policy_use"] is None
    end = START+600*MS
    rows.append(dict(tick_ns=end,done_ns=end,observation=None,policy_use=None,
                     action="stop",reason="end",ages_s=None))
    report = dict(source="synthetic",start_ns=START,deadline_ns=START+120*ev.NS,
                  golden=False,shadow_only=True,sent_frames=0,rows=rows,fresh=1,fixes=1,
                  policy_trace_version=1,policy_usage=c.usage(rows,c.session.quant))
    def audit(data):
        return ev.evaluate(data,lambda t:(None,None),{})["policy_usage"]
    result = audit(report)
    if retry_ms == 350:
        assert rows[1]["reason"] == "camera_timeout" and result["calls"] == 0
        assert diagnostics["expired_before_use_camera"] == diagnostics["expired_before_use_radar"] == 1
        return
    assert rows[1]["observation"] is None and rows[1]["policy_use"]["camera"]["ready_ns"] == obs["ready_ns"]
    assert rows[2]["policy_use"] == dict(camera=None,fix=None)
    assert result["calls"] == 2 and result["delayed"] == dict(camera=1,fix=1)
    assert result["stages_ms"]["ready_to_policy"]["p50"] == 160.
    bad = deepcopy(report)
    bad["rows"][2]["policy_use"] = bad["rows"][1]["policy_use"]
    with pytest.raises(ValueError,match="reused"):
        audit(bad)
