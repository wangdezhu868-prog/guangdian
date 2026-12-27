"""Replay, reset, age and no-motor tests using the local ONNX package."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import closed_loop as c


def test_causality():
    rows = [dict(sample_ns=10, ready_ns=40, pose=[220,470,1]),
            dict(sample_ns=30, ready_ns=65, pose=[240,470,2])]
    stream = c.records(rows, "pose")
    assert c.latest(stream, 39) == (None, None)
    assert c.latest(stream, 64)[0] == 10
    assert c.latest(stream, 65)[0] == 30
    for bad in (dict(rows[1], sample_ns=9), dict(rows[1], ready_ns=28),
                dict(rows[1], pose=[200, 400, float("nan")]),
                dict(rows[1], opponent_xy=[101,205])):
        with pytest.raises(ValueError):
            c.records([rows[0], bad], "pose")


def test_age_tracks_individual_views():
    class Stub:
        setting = "observe"
        def command(self, p, **meta):
            return p
    packet = dict(visible_regions_mm=[1,2], pieces=[dict(last_seen=.1), dict(last_seen=.13)])
    out = c.Policy(Stub()).command(packet, elapsed_s=.23)
    assert [p["age_s"] for p in out["pieces"]] == pytest.approx([.13,.1])
    assert out["visible_regions_mm"] == [1,2]
    assert "age_s" not in packet["pieces"][0]


def test_reject_spliced_sessions(tmp_path):
    m, l, p, centers = c.synthetic(tmp_path)
    car = SimpleNamespace(regular=SimpleNamespace(side=0))
    for changes in (dict(source="pi"), dict(session_sha256=""), dict(team="white"),
                    dict(radar=[[100, 400]]), dict(poses=[]), dict(golden=0),
                    dict(feedback=[dict(sample_ns=m["start_ns"], ready_ns=m["start_ns"],
                                        feedback_hex="00")])):
        with pytest.raises(ValueError):
            c.replay(tmp_path, dict(m, **changes), l, p, centers, car, 75)
    p["front"]["lens_spec"] = {}
    with pytest.raises(ValueError, match="rectification"):
        c.replay(tmp_path, m, l, p, centers, car, 75)


def test_full_onnx_shadow_loop():
    cv2.setNumThreads(1)
    with c.models() as root:
        regular, golden = c.demo(root)
    assert not regular["golden"] and golden["golden"]
    for report in (regular, golden):
        rows = report["rows"]
        assert report["source"] == "synthetic" and report["sent_frames"] == 0
        assert len(rows) == 19 and report["processed"] == 14
        assert report["fixes"] > 0 and report["preview_gates"].get("ok",0) > 0
        assert rows[0]["action"] == "stop" and rows[1]["fix"] is None
        assert rows[10]["action"] == "stop"
        assert rows[11]["fix"] is None
        assert rows[14]["preview_gate"] == "stale"
        assert any(r["fix"] is not None for r in rows[12:])
        for r in rows:
            if r["action"] == "stop" or r["preview_gate"] != "ok":
                assert r["preview_frame_hex"] == c.ZERO.hex()
            if r["camera_ns"]:
                assert max(r["camera_ns"].values()) < r["decision_ns"] - 75_000_000
    assert regular["policy_stops"].get("radar_timeout", 0)
    assert golden["policy_stops"].get("camera_timeout", 0)


def test_worker_drops_backlog_and_waits_for_pose():
    times = [10,20,30,40,50]
    groups = [[dict(sensor_ns=t, copied_ns=t+1)] for t in times]
    poses = ([15,23,33,45,55], [(t,(400,600,0)) for t in times])
    worker, drops = [0], c.Counter()
    jobs = c.schedule(groups, poses, 0, 60, lambda x:x/1e9, worker, drops)
    assert next(jobs)[0] == 15
    worker[0] = 42
    begin, group, _ = next(jobs)
    assert begin == 42 and group == groups[2] and drops["superseded"] == 1
    worker[0] = 65
    assert list(jobs) == [] and drops["pending_at_end"] == 2


def test_heartbeat_uses_original_time_and_cancels_expired_command():
    zero = (bytes([123])+bytes(21)+bytes([123,125])).hex()
    def stream(name, times, val):
        return c.records([dict(sample_ns=t*10**6, ready_ns=t*10**6, **{name:val})
                          for t in times],name)
    def row(t):
        return dict(preview_ns=t*10**6,decision_ns=t*10**6,action="push",
                    request_m_s=[.2,0],preview_gate="ok")
    pose=stream("pose",range(0,400,40),[500.,500.,0.])
    fb=stream("feedback_hex",[0,150,200,240,280],zero)
    r=c.heartbeat_audit([row(0),row(270)],pose,fb,0.,0,320_000_000)
    assert r["slots"]==8 and r["transmitted"]==0 and r["max_ok_age_ms"]==80
    assert r["gates"]==dict(ok=4,old_feedback=1,cancelled=2,old_decision=1)
    # A disabled frame arriving between two beats cannot be hidden by a newer good frame.
    disabled=(bytes([123,1])+bytes(20)+bytes([122,125])).hex()
    fb=c.records([dict(sample_ns=t,ready_ns=t,feedback_hex=v) for t,v in
                  ((0,zero),(5,disabled),(8,zero))],"feedback_hex")
    h=c.heartbeat_audit([row(0)],pose,fb,0.,0,100_000_000)
    assert h["gates"]==dict(ok=1,disabled=2) and h["disabled_latched"]


def test_measured_path_never_publishes_early(tmp_path, monkeypatch):
    # 100 ms per synthetic clock read makes each detector job 200 ms.
    # The next decision 90 ms after copy is therefore too early to consume it.
    from itertools import count
    clock = count()
    monkeypatch.setattr(c, "perf_counter", lambda: next(clock)/10.)
    m, lenses, planes, centers = c.synthetic(tmp_path)
    with c.models() as root:
        car = c.WholePolicy("red", record_only=True, models_root=root)
        report = c.replay(tmp_path, m, lenses, planes, centers, car, None, alternate=True)
    assert report["dropped"]["superseded"] > 0
    assert report["rows"][1]["camera_ns"] is None
    assert report["rows"][2]["camera_ns"] == report["jobs"][0]["camera_ns"]
    for task in report["jobs"]:
        if task["published_ns"] is not None:
            assert task["begin_ns"] < task["ready_ns"] <= task["published_ns"]
    for row in report["rows"]:
        if row["ready_ns"] is not None:
            assert row["ready_ns"] <= row["decision_ns"] <= row["preview_ns"]
        if row["decision_ns"] < m["end_ns"]:
            assert row["decision_ns"] < row["preview_ns"]


def test_motion_export_and_shifted_polling(tmp_path):
    from .motion_log import MotionLog
    m, lenses, planes, centers = c.synthetic(tmp_path)
    log = MotionLog(m["start_ns"], "red", False, 0., source="synthetic")
    for row in m["poses"]:
        log.pose(row["sample_ns"], row["ready_ns"], *row["pose"])
    for row in m["feedback"]:
        log.feedback(row["sample_ns"], row["ready_ns"], bytes.fromhex(row["feedback_hex"]))
    with pytest.raises(ValueError):
        log.feedback(m["end_ns"], m["end_ns"], bytes(24))
    destination = tmp_path/"motion.json"
    log.export(tmp_path, m["end_ns"], destination)
    with pytest.raises(FileExistsError):
        log.export(tmp_path, m["end_ns"], destination)
    actual = c.read(destination)
    assert actual == m
    with c.models() as root:
        car = c.WholePolicy("red", record_only=True, models_root=root)
        for invalid in (-1., 150.):
            with pytest.raises(ValueError, match="phase"):
                c.replay(tmp_path, actual, lenses, planes, centers, car, 100., phase_ms=invalid)
        report = c.replay(tmp_path, actual, lenses, planes, centers, car, 100.,
                          alternate=True, phase_ms=30.)
    rows = report["rows"]
    assert rows[1]["decision_ns"] == m["start_ns"] + 180_000_000
    assert rows[1]["ready_ns"] == m["start_ns"] + 160_000_000
    assert rows[14]["preview_gate"] == "stale" and rows[14]["preview_frame_hex"] == c.ZERO.hex()
    assert rows[-1]["decision_ns"] == rows[-1]["preview_ns"] == m["end_ns"]
    assert rows[-1]["action"] == "stop" and rows[-1]["preview_frame_hex"] == c.ZERO.hex()


def test_chess_coverage_and_unseen_tracks():
    from .near_eval import example, make_bank, render
    from strategy_v2.mind_camera import MultiBelief
    from strategy_v2.portable_runtime import _camera_rows
    cv2.setNumThreads(1)
    front = example("front")
    rear = dict(front, plane_points_mm=(-np.array(front["plane_points_mm"])).tolist())
    _, images = render(11, make_bank(["C:/Windows/Fonts/simfang.ttf"]))
    raw = images["front"]
    frames = {"front":(.10,raw), "rear":(.11,raw)}
    pose = lambda t:(1500.,1000.,0.)
    config = dict(front=front, rear=rear)
    common = dict(detector=c.GroundDetector(threads=1), chess=c.YoloDetector(threads=1))
    both = c.CameraStack(config, **common).infer(frames, pose)
    alt = c.AlternatingStack(config, **common)
    a = alt.infer(frames, pose)
    b = alt.infer(frames, pose)
    assert len(both[1]["pieces"]) > 0
    assert len(both[1]["pieces"]) == len(a[1]["pieces"]) + len(b[1]["pieces"])
    assert a[1]["chess_views"] == ["front"] and b[1]["chess_views"] == ["rear"]
    for result in (a, b):
        assert result[3] == both[3] and len(result[1]["visible_regions_mm"]) == 1
        assert sorted(result[2], key=lambda d:d["camera"]) == sorted(both[2], key=lambda d:d["camera"])
    belief = MultiBelief(0)
    car = np.array([1500.,1000.,-1.,-1.,0.,0.,0.])
    belief.regions = a[1]["visible_regions_mm"]
    belief.update(car, _camera_rows(a[1]["pieces"], .11, -1.), True)
    present = np.flatnonzero(belief.tracks[:,4] >= 0.)
    assert len(present) > 0
    belief.regions = b[1]["visible_regions_mm"]
    for _ in range(2):
        belief.update(car, [], True)
    assert np.all(belief.misses[present] == 0)
    assert np.all(belief.tracks[present,4] > 0.)
    alt.reset()
    assert alt.next_view == 0
