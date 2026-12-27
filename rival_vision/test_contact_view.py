"""Isolated CPU timing, pixels and exposure/decision measurement contracts."""
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pytest

from . import contact_view as c
from .moving_view_scene import Scene


def test_xy_force_limit_contact_and_exposure_time():
    # The layout is the seed 11 near_eval board seen through the rear camera.
    cv2.setNumThreads(1)
    world = c.ContactScene()
    model = world.motion
    cmd = dict(action="gold_blitz", vx_m_s=-.65, vy_m_s=0.)
    free = c.m.Motion(.30)
    for i in range(8):
        packet, points = model.advance(cmd, i)
        free.advance(cmd, i)
        exposure, decision = model.history[-2:]
        assert exposure["ms"] == 150*i+50 and decision["ms"] == 150*i+150
        assert exposure["own_mm"] == points[4]
        assert packet["end_mm"] == points[-1] == decision["own_mm"]
        assert exposure["rival_mm"] == pytest.approx(Scene.rival(.15*i+.05))
        if i == 0:
            assert packet["sampled_body"][:2] == [[0,0,0],[-298,0,0]]
            assert free.xy[0] < points[-1][0] < c.m.ORIGIN[0]
        if i == 1:
            with pytest.raises(ValueError, match="wrong exposure"):
                world.frames(points[-1], .2)
    assert any(e["plate"] for e in model.contacts)
    assert any(e["pairs"] for e in model.contacts)
    assert all(e["ms"] % 5 == 0 for e in model.contacts)
    assert decision["xy_mm"][0][0] < world.pieces[0][0]
    assert free.xy[0] < model.xy[0]
    with pytest.raises(ValueError, match="single-use"):
        world.factory(.30)


def test_post_contact_texture_has_no_ghost_or_cumulative_warp():
    cv2.setNumThreads(1)
    world = c.ContactScene()
    state = world.motion.snapshot(0)
    original = world.draw(state, 0.)["rear"]
    assert np.array_equal(original, world.texture)
    state["xy_mm"][0] = [950., 1000.]
    state["yaw_rad"][0] = .6
    moved = world.draw(state, 0.)["rear"]

    def patch(frame, point):
        xy = (np.array(point)-world.origin).reshape(1, 1, 2)
        u, v = np.rint(cv2.perspectiveTransform(xy, world.projection["rear"])[0, 0]).astype(int)
        return frame[v-7:v+8, u-7:u+8]

    old, new = world.pieces[0], state["xy_mm"][0]
    assert np.array_equal(patch(moved, old), patch(world.empty, old))
    assert not np.array_equal(patch(moved, new), patch(world.empty, new))
    assert np.array_equal(world.draw(state, 0.)["rear"], moved)
    assert np.array_equal(world.draw(world.motion.snapshot(0), 0.)["rear"], original)


def test_exposure_vs_decision_and_one_to_one_errors():
    frame = dict(ms=50, xy_mm=[[1100., 1000.], [1100., 1070.]], rival_mm=[2300., 1000.])
    now = dict(ms=150, xy_mm=[[1070., 1000.], [1070., 1070.]], rival_mm=[2296., 1006.])
    hit = dict(x=1101., y=1000., team="red", kind="pawn")
    packet = dict(ms=50, pieces=[hit, dict(hit, x=1102.)],
                  regions=[[[1050,950],[1150,950],[1150,1060],[1050,1060]]])
    stamp = c.m.BEGIN+50*c.m.MS
    fix = dict(time_s=.05, xy=[2303.,1004.], velocity=c.RIVAL_V)
    ex = dict(forward=None, execute=dict(active_skill=10), plan=dict(
        opp_kin=[2296.,1008.,0.,0.,.1],
        tracks=[[1101.,1000.,0.,0.,.1,.99], [1070.,1070.,0.,0.,-.1,.99]]))
    use = dict(camera=dict(exposure_ns=dict(front=stamp, rear=stamp)), fix=dict(exposure_ns=stamp))
    row = dict(tick_ns=stamp+100*c.m.MS, policy_use=use, policy_execution=ex,
               observation=dict(pieces=2, fix=fix))
    labels = ["red_pawn", "white_pawn"]
    result = c.sample(packet, row, frame, now, labels, {0})
    assert result["extra_hits"] == result["unmatched_slots"] == 1
    assert result["rival_error_mm"] == 5 and result["rival_v_error_mm_s"] == 0
    assert result["planning_rival_error_mm"] == 2
    summary = c.summarize([result], [1])
    assert summary["first_plate_group"]["n"] == 1
    assert summary["first_plate_group"]["hits"]["n"] == summary["first_plate_covered"] == 0
    assert summary["touched_covered"] == summary["full_disc"]["n"] == 1
    assert summary["all"]["hits"]["n"] == summary["all"]["correct"] == 1
    assert summary["all"]["hits"]["mean"] == 1
    assert summary["all"]["planning"]["n"] == 0
    assert summary["touched"]["movement_100ms_mm"]["mean"] == 30
    assert c.summarize([])["rival_mm"] == dict(n=0, mean=None, p95=None)
    fix["time_s"] = .15
    with pytest.raises(ValueError, match="rival exposure"):
        c.sample(packet, row, frame, now, labels, {0})
    fix["time_s"] = .05
    use["camera"]["exposure_ns"]["rear"] += 1
    with pytest.raises(ValueError, match="unconsumed"):
        c.sample(packet, row, frame, now, labels, {0})


def test_polygon_inset_and_center_tolerance_are_different_tests():
    covered = c._camera_coverage(dict(visible_polygon_mm=[[0,0], [100,0], [100,100], [0,100]]))
    assert covered(33.5, 50.) and not covered(33.499, 50.) and not covered(50., 66.501)
    state = dict(xy_mm=[[1100., 1000.]])
    hit = dict(x=1125., y=1000., team="red", kind="horse")
    matched, extra = c.centers([hit], state)
    assert not extra and matched[0]["error"] == 25.
    missed, extra = c.centers([dict(hit, x=1125.001)], state)
    assert extra == 1 and missed[0]["error"] is None


def test_contact_archive_reproduces_cohorts_and_opponent_gap():
    folder = Path(__file__).resolve().parent/"results"/"consumption"
    raw = (folder/"contact_red.json").read_bytes()
    saved = json.loads((folder/"contact_red_audit.json").read_bytes())
    assert sha256(raw).hexdigest() == saved.pop("input_sha256")
    data = json.loads(raw)
    result = c.audit(data)
    assert result == saved
    assert result["sent_frames"] == 0 and result["new_fixes"] == 12
    assert result["first_plate_ms"] == 725 and result["first_disk_pair_ms"] == 740
    assert result["first_plate_disks"] == [0, 1, 2, 3, 4]
    before, cross, after = (result[k] for k in ("before", "straddling", "after"))
    assert (before["pairs"], cross["pairs"], after["pairs"]) == (4, 1, 12)
    assert before["first_plate_group"]["hits"]["n"] == 20
    assert cross["first_plate_group"]["hits"]["n"] == cross["first_plate_covered"] == 0
    assert cross["first_plate_group"]["planning"]["n"] == 5
    assert after["first_plate_group"]["n"] == 60
    assert after["first_plate_group"]["hits"]["n"] == after["first_plate_covered"] == 0
    assert after["first_plate_group"]["planning"]["n"] == 7
    full = after["full_disc"]
    assert (full["n"], full["hits"]["n"], full["correct"], full["planning"]["n"]) == (45, 42, 41, 6)
    assert after["rival_mm"]["n"] == 8 and after["longest_without_fix"] == 4
    assert all(r["rival_error_mm"] is None and r["planning_rival_error_mm"] is not None
               for r in result["rows"][-4:])
    data["reference"]["contacts"][0]["ms"] += 5
    with pytest.raises(ValueError, match="trajectory"):
        c.audit(data)


def test_inference_contact_replay_and_truth_integrity():
    with c.closed_loop.models() as root:
        data = json.loads(json.dumps(c.generate(root, ticks=10), allow_nan=False))
    result = c.audit(data, verify_pixels=True)
    assert result["sent_frames"] == 0 and result["source"] == "synthetic"
    assert result["before"]["pairs"] > 0 and result["after"]["pairs"] > 0
    assert len(result["rows"]) == 9
    assert result["after"]["touched"]["n"] > 0
    for section in ("before", "straddling", "after"):
        stats = result[section]
        assert stats["first_plate_group"]["n"] == len(result["first_plate_disks"])*stats["pairs"]
    assert result["after"]["touched"]["movement_100ms_mm"]["mean"] > 0
    assert any(r["forward"] for r in result["rows"])
    data["reference"]["snapshots"][-2]["xy_mm"][0][0] += .1
    with pytest.raises(ValueError, match="trajectory"):
        c.audit(data)
