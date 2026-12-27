"""Shared prefix, reachability and independent local/decision clock checks."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from . import crossing as c

ROOT = Path(__file__).resolve().parent/"results"/"crossing"


def test_acceleration_bounded_common_prefix_without_teleports():
    for arm in c.ARMS:
        times = [ms/1000 for ms in range(0, 150*c.TICKS+1, 5)]
        xy = np.asarray([c.path(arm,475,t) for t in times])
        speed = np.asarray([c.transverse_speed(arm,t) for t in times])
        assert np.all(xy[:,0] == 925.) and np.all((xy[:,1] > 150.) & (xy[:,1] < 1850.))
        assert np.max(np.abs(np.diff(xy[:,1])/.005)) <= 650.+1e-8
        assert np.max(np.abs(np.diff(speed)/.005)) <= 1800.+1e-8
        assert xy[0,1] < 1000. and xy[100,1] > 1000.
        assert c.transverse_speed(arm,.6) > 0
    for ms in range(0, 501, 5):
        assert c.path("continue",475,ms/1000) == c.path("return",475,ms/1000)
    assert c.path("continue",475,.60)[1] == pytest.approx(1350.)
    assert c.path("return",475,.60)[1] == pytest.approx(1341.)
    assert c.transverse_speed("return",1.35) < 0 and c.transverse_speed("continue",1.35) >= 0


def test_identical_old_fix_cannot_distinguish_two_future_paths():
    def compare(arm, ms):
        future = [c.path(arm,475,t/1000) for t in (ms,ms+150,ms+300)]
        return c.crossing_judge.replay_segment(
            [*c.OWN,-1.,-1.,0.,0.,0.], [937.,1176.,0.,0.,(ms-350)/1000],
            [750.,1000.], dict(xy=[937.,1176.],velocity=[0.,560.]), ms-350, future)
    for ms in (600,900,1050):
        a, b = (compare(arm, ms) for arm in c.ARMS)
        assert a["hypothetical_release"] == b["hypothetical_release"]
        assert not a["blocked_now"] and not b["blocked_now"]
        assert a["estimate_m_s"] == b["estimate_m_s"] == [0.,-.38]
        assert a["direct_m_s"] == b["direct_m_s"] == [.65,0.]
        assert not a["within_328"] and not a["within_294"]
        assert b["within_328"] == (ms >= 900)
        assert b["within_294"] == (ms >= 1050)


def test_stand_does_not_apply_policy_request():
    fixed = c.Stand(.30)
    receipt, points = fixed.advance(dict(action="return_x",vx_m_s=.65,vy_m_s=0.),0)
    assert receipt["wire_body"][0] > 0
    assert receipt["held"] and receipt["end_mm"] == receipt["odom_mm"] == list(c.OWN)
    assert len(points) == 15 and all(p == list(c.OWN) for p in points)


def test_paired_archive_prefix_planner_and_local_execution():
    raw = (ROOT/"paired.json").read_bytes()
    saved = json.loads((ROOT/"audit.json").read_bytes())
    assert sha256(raw).hexdigest() == saved.pop("input_sha256")
    data = json.loads(raw)
    report = c.audit(data, verify_pixels=True)
    assert report == saved and report["sent_frames"] == 0
    assert report["dx"] == 475 and report["seed"] == 726161
    for arm in c.ARMS:
        r = report["arms"][arm]
        assert r["detours_ms"] == [450,600,750]
        assert r["historical_detours_ms"] == [600,750]
        assert r["committed_rejections_ms"] == [900]
        fresh, one, two, replanned = r["calls"][2:6]
        assert fresh["new"] and fresh["reference"] and fresh["actual"]
        assert (one["age"],two["age"],replanned["age"]) == (250.,400.,550.)
        assert not one["forward"] and two["forward"] and not replanned["forward"]
        for old in (one,two):
            assert old["target"] == [750.,1000.] and old["status"] == "continued"
            assert old["actual"] and not old["reference"] and old["matches"]
            assert old["velocity"] == [0.,-.38] and old["search"]["rejects_clear_alternative"]
            assert old["fixed_plus_x"]["direct_m_s"] == [.65,0.]
        assert replanned["status"] == "committed" and not replanned["actual"]
        assert replanned["prior_deadline_s"] <= .90 and replanned["skill"] == 8
    assert report["arms"]["continue"]["reconfirmed_ms"] is None
    assert not report["arms"]["continue"]["fixed_328_after_ms"]
    back = report["arms"]["return"]
    assert back["fixed_328_after_ms"][0] == 900
    assert back["fixed_294_after_ms"][0] == 1050
    assert back["original_route_risk_ms"][0] == 1200 and back["reconfirmed_ms"] == 1650
    data["arms"]["return"]["frame_trace"][6]["image_sha256"] = "0"*64
    with pytest.raises(ValueError, match="different prefixes"):
        c.audit(data)
