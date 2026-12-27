"""Motor timing, feedback causality and offline records. Only the inference test loads ONNX."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from . import moving_view as m

ARCHIVE = Path(__file__).resolve().parent/"results"/"consumption"


def test_axis_mapping_and_controller_samples():
    motion = m.Motion(.30)
    cmd = dict(action="return_x", vx_m_s=0., vy_m_s=.65)
    data, pts = motion.advance(cmd, 0)
    assert data["wire_body"] == [0,-298,0] and data["status"] == "ok"
    assert len(pts) == len(data["field_targets_mm_s"]) == 15
    expected = m.gmr.replay([data["wire_body"]]*15)
    assert np.allclose(np.asarray(data["field_targets_mm_s"]), expected[:,:2]*[1000., -1000.])
    assert pts[4] == pytest.approx([1500., 1001.5], abs=.00001)
    assert data["end_mm"] == pytest.approx([1500., 1012.], abs=.00001)
    next_step, _ = motion.advance(dict(cmd, vx_m_s=.65, vy_m_s=0.), 1)
    assert next_step["odom_mm"] == data["end_mm"]
    assert next_step["field_targets_mm_s"][0] == pytest.approx([10.,0.])
    stop, _ = motion.advance(dict(cmd, action="stop"), 2)
    assert stop["status"] == "stationary" and stop["wire_body"] == [0,0,0]
    assert stop["end_mm"] == stop["odom_mm"]
    assert m.longest([False,True,True,False,True]) == 2
    assert m.longest([]) == 0


def test_saturation_hides_different_requests_and_partial_horizon():
    cmd = dict(action="gold_blitz", vx_m_s=0., vy_m_s=.65)
    first, _ = m.Motion(.3).advance(cmd, 0)
    second, _ = m.Motion(.3).advance(dict(cmd, vy_m_s=.62848), 0)
    assert first == second
    limited, points = m.Motion(.3).advance(cmd, 0, n=4)
    assert limited["end_mm"] == points[-1]
    assert limited["field_targets_mm_s"] == first["field_targets_mm_s"][:4]
    with pytest.raises(ValueError):
        m.Motion(.66)
    with pytest.raises(ValueError):
        m.Motion(.3).advance(cmd, 0, n=16)


def check_white(difference):
    assert difference["first_forced_ms"] == 750
    assert difference["first_change_ms"] == dict(active_skill=750, request_m_s=1050,
        wire_body=1350, odom_mm=1500, image_sha256=1400)
    assert difference["first_smoothed_target_change_ms"] == 1350
    assert difference["first_integrated_position_change_ms"] == 1360
    assert difference["first_changed_pair_ready_ms"] == 1485
    assert difference["first_changed_pair_decision_ms"] == 1500


@pytest.mark.parametrize("team", ["white", "red"])
def test_archive_sha_and_feedback_replay(team):
    raw = (ARCHIVE/f"moving_{team}.json").read_bytes()
    saved = json.loads((ARCHIVE/f"moving_{team}_audit.json").read_text(encoding="utf8"))
    assert sha256(raw).hexdigest() == saved.pop("input_sha256")
    data = json.loads(raw.decode("utf8"))
    result = m.audit(data)
    assert result == saved and result["team"] == team
    assert result["source"] == "synthetic" and result["sent_frames"] == 0
    assert set(result["arms"]) == set(m.ARMS)
    for arm, observed in result["arms"].items():
        assert observed["camera_pairs"] == observed["decisions"]-1
        assert observed["longest_consecutive_fixes"] <= observed["new_fixes"] <= observed["camera_pairs"]
        assert all(not r["new_fix"] or r["fix_age_ms"] == 100. for r in observed["calls"])
        assert all(r["odom_mm"] == s["motion"]["odom_mm"] for r,s in
                   zip(observed["calls"], data["arms"][arm]["moving_samples"], strict=True))
        if team == "white":
            assert observed["first_fix_ms"] == 300
            assert observed["new_fixes"] == observed["longest_consecutive_fixes"] == 20
            if arm != "push":
                check_white(result["comparison"][arm])


def test_archive_refuses_wrong_exposure_and_different_capped_request():
    data = json.loads((ARCHIVE/"moving_white.json").read_text(encoding="utf8"))
    report = data["arms"]["push"]
    sample = report["moving_samples"][7]
    sample["cmd"]["vy_m_s"] = .65
    with pytest.raises(ValueError, match="executed skill"):
        m.inspect(report, "push", data["wheel_limit"], data["ticks"])
    sample["cmd"]["vy_m_s"] = .62848
    sample["exposure"]["odom_mm"] = sample["motion"]["end_mm"]
    with pytest.raises(ValueError, match="exposure position"):
        m.inspect(report, "push", data["wheel_limit"], data["ticks"])


def test_inference_first_changed_pair_and_contact_cutoff():
    import cv2
    from .closed_loop import models
    from .moving_view_scene import Scene
    cv2.setNumThreads(1)
    world = Scene()
    assert world.boundary((1500., 1000.), 0.) is None
    assert world.boundary((147., 1000.), 0.) == "wall"
    assert world.boundary(world.pieces[0], 0.) == "piece"
    assert world.boundary(world.rival(.05), .05) == "rival"
    with models() as root:
        raw = {arm:m.run_arm(root, world, "white", arm, 12, .30) for arm in m.ARMS[:2]}
    checked = {k:m.inspect(r, k, .30, 12) for k,r in raw.items()}
    check_white(m.compare(checked["push"], checked["twice"], raw["push"], raw["twice"]))
    for report in raw.values():
        exp = report["moving_samples"][9]["exposure"]
        frames = world.frames(exp["odom_mm"], 1.4)
        assert exp["image_sha256"] == {k:sha256(v.tobytes()).hexdigest() for k,v in frames.items()}
        assert report["sent_frames"] == 0
