"""Short interface checks. No training, physics or latency benchmark."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from strategy_v2.portable.bundle import resolve_member_path
from strategy_v2.portable_runtime import PortableLivePolicy, _camera_rows


RESULTS = Path(__file__).resolve().parents[1] / "results"
PACKET = {"units": "mm", "frame": "field", "pieces": []}
POSE = (400., 1000.)


def test_portable_standalone_import_and_relative_bundle(tmp_path):
    # No training modules, active project directory, or original absolute paths.
    model = RESULTS / "ppo_generalist" / "policy_best.onnx"
    dest = tmp_path / "models"
    dest.mkdir()
    (dest / model.name).write_bytes(model.read_bytes())
    manifest = tmp_path / "bpr_bundle.json"
    manifest.write_text(json.dumps({
        "portfolio_entries": [{"kind": "nn", "name": "sample", "onnx_path": "models/policy_best.onnx"}],
        "archetype_best_member": [0] * 6,
    }), encoding="utf8")
    script = """
import sys
sys.path.insert(0, sys.argv[1])
for mod in ('torch', 'warp', 'mujoco', 'mujoco_warp', 'win_lab'):
    sys.modules[mod] = None
from strategy_v2.portable_runtime import PortableLivePolicy
bot = PortableLivePolicy('red', model=sys.argv[2])
out = bot.command({'units': 'mm', 'frame': 'field', 'pieces': []},
                  own_xy=(400., 1000.), elapsed_s=0.)
assert out['action'] != 'stop'
"""
    subprocess.run([sys.executable, "-c", script, str(RESULTS.parents[1]), str(manifest)],
                   cwd=dest, check=True)


def test_legacy_windows_archive_uses_the_correct_member(tmp_path):
    folder = tmp_path / "psro_league"
    folder.mkdir()
    bundle = folder / "bpr_bundle.json"
    wrong = folder / "policy_best.onnx"
    wrong.touch()
    for subdir in ("ppo_generalist", "psro_league/br_round_1", "psro_league/br_round_2"):
        local = tmp_path / subdir / wrong.name
        local.parent.mkdir(parents=True, exist_ok=True)
        entry = {"name": subdir, "onnx_path": "Z:\\old\\results\\" + subdir.replace("/", "\\") + "\\" + wrong.name}
        with pytest.raises(FileNotFoundError):
            resolve_member_path(bundle, entry, "onnx_path")
        local.touch()
        assert resolve_member_path(bundle, entry, "onnx_path") == local


def test_bpr_sixth_archetype_and_odd_tick_reevaluation(monkeypatch):
    bot = PortableLivePolicy("red", RESULTS / "psro_league" / "bpr_bundle.json")
    post = np.array([.04, .04, .04, .04, .04, .80], dtype=np.float32)
    kin = np.array([-1., -1., 0., 0., 99., 0., 0., .2], dtype=np.float32)
    monkeypatch.setattr(bot.opp_model, "update", lambda *args, **kwargs: (post, kin))
    out = bot.command(PACKET, own_xy=POSE, elapsed_s=0.)
    assert bot.bpr_active_idx == bot.bpr_spec["archetype_best_member"][5]
    assert out["bpr_member"] == bot.bpr_spec["portfolio_names"][bot.bpr_active_idx]
    hidden = [(m, m.h.copy()) for m in bot.bpr_models if m is not None]
    # A completed route on an odd tick should recompute geometry without
    # consuming another step of recurrent memory.
    bot.skills.exec_phase = 6
    bot.skills.best_aff.fill(np.nan)
    bot.command(PACKET, own_xy=POSE, elapsed_s=.15)
    assert np.isfinite(bot.skills.best_aff).all()
    for model, previous in hidden:
        np.testing.assert_array_equal(model.h, previous)
    assert bot.command({}, own_xy=None, elapsed_s=120.)["action"] == "stop"
    assert bot.command(PACKET, own_xy=POSE, elapsed_s=.30)["action"] == "stop"
    bot.reset(golden=True)
    assert bot.bpr_active_idx == bot.bpr_spec["robust_member_idx"]
    assert all(not m.h.any() for m, _ in hidden)
    assert bot.command({}, own_xy=None, elapsed_s=60.)["action"] == "stop"


def test_cached_frames_and_empty_exposures():
    bot = PortableLivePolicy("red")
    piece = dict(x=900., y=1000., team="white", value=10)
    packet = dict(PACKET, time_s=15., pieces=[piece])
    bot.command(packet, own_xy=POSE, elapsed_s=0.)
    bot.command(packet, own_xy=POSE, elapsed_s=.15)
    assert bot.belief.tracks[0, 4] == pytest.approx(.15)
    assert bot.belief.misses[0] == 0
    cached = dict(piece, observed=False, age_s=.30, last_seen=15.)
    bot.command(dict(PACKET, time_s=15.30, pieces=[cached]), own_xy=POSE, elapsed_s=.30)
    assert bot.belief.misses[0] == 1
    bot.command(PACKET, own_xy=POSE, elapsed_s=.45, new_cam=False)
    assert bot.belief.misses[0] == 1
    bot.command(dict(PACKET, time_s=15.6), own_xy=POSE, elapsed_s=.60)
    assert bot.belief.tracks[0, 4] < 0.


def test_camera_tracker_holds_only_until_next_exposure(monkeypatch):
    bot = PortableLivePolicy("red", opponent_source="camera")
    inputs = []
    update = bot.opp_model.update

    def capture(car, *args, **kwargs):
        inputs.append(car.copy())
        return update(car, *args, **kwargs)

    monkeypatch.setattr(bot.opp_model, "update", capture)
    bot.command(PACKET, own_xy=POSE, opponent_xy=(900., 1000.), elapsed_s=0.)
    bot.command(PACKET, own_xy=POSE, elapsed_s=.15, new_cam=False)
    bot.command(PACKET, own_xy=POSE, opponent_xy=(960., 1000.), elapsed_s=.30)
    bot.command(PACKET, own_xy=POSE, elapsed_s=.45, new_cam=False)
    np.testing.assert_array_equal(inputs[0], inputs[1])
    np.testing.assert_array_equal(inputs[2], inputs[3])
    assert inputs[2][4] == pytest.approx(.55 * 60 / .30)
    bot.command(PACKET, own_xy=POSE, elapsed_s=.60)
    bot.command(PACKET, own_xy=POSE, opponent_xy=(1060., 1000.), elapsed_s=.75)
    assert inputs[4][6] == 0 and inputs[5][4] == 0
    bot.command(PACKET, own_xy=POSE, elapsed_s=1.35, new_cam=False)
    assert inputs[6][6] == 0


def test_alternating_cameras_only_forget_in_exposed_area():
    bot = PortableLivePolicy("red")
    own = (1500., 1000.)
    left = dict(PACKET, visible_polygon_mm=[[0, 0], [1400, 0], [1400, 2000], [0, 2000]])
    right = dict(PACKET, visible_polygon_mm=[[1600, 0], [3000, 0], [3000, 2000], [1600, 2000]])
    hit = dict(x=950., y=1000., team="red", value=5)
    bot.command(dict(left, pieces=[hit]), own_xy=own, elapsed_s=0.)
    for t in (.15, .30):
        bot.command(right, own_xy=own, elapsed_s=t)
    assert bot.belief.misses[0] == 0
    assert bot.belief.tracks[0, 4] == pytest.approx(.30)
    assert bot.belief.aux[0] == pytest.approx(.30)
    bot.command(PACKET, own_xy=own, elapsed_s=.45, new_cam=False)
    assert bot.belief.aux[0] == pytest.approx(.45)
    bot.command(left, own_xy=own, elapsed_s=.60)
    assert bot.belief.misses[0] == 1
    bot.command(left, own_xy=own, elapsed_s=.75)
    assert bot.belief.tracks[0, 4] < 0.


def test_delayed_piece_map_snapshot_retains_detection_age():
    bot = PortableLivePolicy("red")
    hit = dict(x=900., y=1000., team="white", value=10, observed=False, misses=0, last_seen=4.9)
    bot.command(dict(PACKET, time_s=5., pieces=[hit]), own_xy=POSE, elapsed_s=.1)
    assert bot.belief.tracks[0, 4] == pytest.approx(.1)
    assert bot.belief.misses[0] == 0


def test_invalid_inputs_and_freshness_before_capacity():
    bot = PortableLivePolicy("red")
    for pose in (dict(opponent_xy=(0., np.nan)), dict(opponent_xy=(3001., 0.)),
                 dict(opponent_xy=(500., 900.), opponent_vxy=(np.inf, 0.))):
        with pytest.raises(ValueError):
            bot.command(PACKET, own_xy=POSE, elapsed_s=0., **pose)
    assert bot.last_time < 0 and bot._last_opp_xy is None
    p = dict(x=500., y=800., value=5, team="red")
    pieces = [dict(p, x=np.nan), dict(p, age_s=np.nan), dict(p, x=3010.)]
    pieces.extend(dict(p, x=600.+i, age_s=.4) for i in range(32))
    pieces.append(dict(p, team_confidence=np.nan, kind_confidence=np.nan))
    rows = _camera_rows(pieces, 1., -1.)
    assert len(rows) == 32
    assert rows[0] == (500., 800., -1, 0., 0.)
    assert all(np.isfinite(row).all() for row in rows)
