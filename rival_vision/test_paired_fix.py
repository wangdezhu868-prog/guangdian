"""The same image record reaches both instances of the actual CPU gold policy."""
from copy import deepcopy
from pathlib import Path

import cv2
import pytest

from . import closed_loop as c
from . import paired_fix as paired


@pytest.fixture(scope="module")
def arms(tmp_path_factory):
    cv2.setNumThreads(1)
    folder = tmp_path_factory.mktemp("synthetic")
    motion, *config = c.synthetic(folder)
    original = c.camera_stack
    with c.models() as root:
        pair = [paired.run(folder, dict(motion, golden=True), config, root, 75.,
                           with_fix=keep) for keep in (True, False)]
    assert c.camera_stack is original
    return pair


def test_identical_exposures_real_inference_and_stops(arms):
    data = paired.compare(*arms)
    z = data["summary"]
    assert z["decisions"] == 19 and z["policy_calls"] == 16
    assert len(data["frames"]) == 28 and z["forwards"] == 9
    assert z["applied_with"] == z["delivered_fixes"] == 10 and z["applied_without"] == 0
    assert z["first_applied_ns"] == data["start_ns"] + 300_000_000
    assert data["transmitted"] == 0
    for arm in ("with_fix", "without_fix"):
        assert data["rows"][10][arm]["reason"] == "camera_timeout"
        assert data["rows"][14][arm]["gate"] == "stale"
        assert data["rows"][-1][arm]["gate"] == "ended"
    assert any(r["with_fix"]["forward"] and r["with_fix"]["forward"]["memory_valid"]
               and not r["without_fix"]["forward"]["memory_valid"] for r in data["rows"])
    assert z["action_changes"] == z["request_changes"] == 0
    assert z["first_changed_ns"] is None
    # Leave the original recording and its derived evidence unchanged.
    archive = Path(__file__).parent/"results/consumption/paired_fix.json"
    assert data == c.read(archive)


@pytest.mark.parametrize("fault", ["raw", "stamp", "pose", "piece", "memory", "first", "send"])
def test_reject_mismatched_arms(arms, fault):
    on, off = arms[0], deepcopy(arms[1])
    if fault == "raw":
        off["frames"][0]["rival_sha256"] = "0"*64
    if fault == "stamp":
        off["report"]["jobs"][0]["ready_ns"] += 1
    if fault == "pose":
        off["calls"][0]["inputs"]["own_xy"][0] += 1
    if fault == "piece":
        off["calls"][0]["inputs"]["pieces_sha256"] = "0"*64
    if fault == "memory":
        off["calls"][0]["forward"]["memory_valid"] = True
    if fault == "first":
        off["calls"][0]["applied"] = True
    if fault == "send":
        off["report"]["sent_frames"] = 1
    with pytest.raises(ValueError):
        paired.compare(on, off)


def test_fixed_delay_only():
    for latency in (None, 0, float("nan")):
        with pytest.raises(ValueError):
            paired.demo(None, latency)


@pytest.mark.skipif(not Path("C:/Windows/Fonts/simfang.ttf").is_file(), reason="synthetic glyph font")
def test_board_real_chess_inputs_and_rear_projection():
    cv2.setNumThreads(1)
    with c.models() as root:
        data = paired.demo(root, board=True)
    board, z = data["board"], data["summary"]
    archive = Path(__file__).parent/"results/consumption"
    standard = c.read(archive/"paired_fix.json")
    assert data == c.read(archive/"paired_board.json")
    assert data["session_sha256"] != board["original_session_sha256"] == standard["session_sha256"]
    assert any(f["camera"] == "front" for f in data["frames"])
    for a, b in zip(data["frames"], standard["frames"], strict=True):
        assert (a["camera"], a["elapsed_ns"]) == (b["camera"], b["elapsed_ns"])
        if a["camera"] == "front":
            assert (a["image_sha256"], a["rival_sha256"]) == (b["image_sha256"], b["rival_sha256"])
    assert z["applied_with"] == z["delivered_fixes"] == 10 and z["applied_without"] == data["transmitted"] == 0
    assert z["decisions"] == 19 and z["policy_calls"] == 16 and z["forwards"] == 9
    assert z["first_applied_ns"] == data["start_ns"] + 300_000_000
    assert z["forward_skill_changes"] == z["action_changes"] == z["request_changes"] == 0
    assert len(board["expected_xy_mm"]) == 14 and board["matched_per_call"] == [14]*13
    assert any(r["with_fix"]["forward"] and r["with_fix"]["forward"]["memory_valid"]
               and not r["without_fix"]["forward"]["memory_valid"]
               and r["with_fix"]["forward"]["obs_sha256"] != r["without_fix"]["forward"]["obs_sha256"]
               for r in data["rows"])
    fresh = [r["inputs"] for r in data["rows"] if r["inputs"] and r["inputs"]["new_cam"]]
    assert len(fresh) == board["fresh_camera_calls"]
    assert all(r["own_xy"] == board["pose"][:2] and r["pieces"] >= len(r["rear_xy_mm"]) > 0
               for r in fresh)
    assert z["request_changes"] == sum(r["request_changed"] for r in data["rows"])
    assert z["action_changes"] == sum(r["action_changed"] for r in data["rows"])
    assert z["changes_both_preview_ok"] <= z["request_changes"]
