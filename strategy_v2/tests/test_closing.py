"""Guard threshold, command arbitration, reset, and deployment regressions."""
import json
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import torch
import warp as wp

from strategy_v2.closing import _closing, PROFILES
from strategy_v2.package_portable import build
from strategy_v2.policy_net import load_checkpoint
from strategy_v2.portable_runtime import _bank_ready, _ONNXPolicyCPU
from strategy_v2.strategy_trials import TRAINED
from strategy_v2.trial_stats import points, summarize


@pytest.mark.parametrize("threshold,after,tick", [(4, 0, 1500), (8, 0, 1500), (14, 0, 1500),
                                                 (4, 20, 3990), (4, 20, 4020)])
def test_threshold_gpu_and_board_match_both_colors(threshold, after, tick):
    # Distance to our home wall, y, own estimated score, estimated margin
    examples = [(420, 1000, threshold, 1), (480, 1000, 20, 1),
                (440, 1260, 20, 1), (440, 1261, 20, 1), (400, 1000, 20, 0),
                (300, 760, threshold - .01, 1), (300, 740, threshold + 1, -1)]
    n = len(examples)
    with wp.ScopedDevice("cuda:0"):
        cars = np.zeros((n, 2, 7), np.float32)
        summary = np.zeros((n, 2, 16), np.float32)
        expected = np.zeros((n, 2), bool)
        for w, (x, y, total, margin) in enumerate(examples):
            for s in (0, 1):
                cars[w, s, :2] = (x if s == 0 else 3000 - x, y)
                summary[w, s, 0] = total
                summary[w, s, 2] = margin
                expected[w, s] = _bank_ready(s, cars[w, s, :2], summary[w, s], threshold, tick * .005, after)
        ready = tick * .005 >= after
        np.testing.assert_array_equal(expected[:, 0], [ready, False, ready, False, False, False, False])
        state = wp.zeros((n, 2, 4), dtype=float)
        cmd = wp.full((n, 4), .4, dtype=float)
        sums = wp.array(summary, dtype=float)
        profile = f"after{after}_bank{threshold}" if after else f"bank{threshold}"
        args = [wp.full((n, 2), PROFILES[profile], dtype=int), state,
                wp.full(n, 1, dtype=int), wp.full(n, tick, dtype=int), wp.array(cars, dtype=float),
                wp.zeros((n, 2, 8), dtype=float), sums, wp.full((n, 2), -1, dtype=int),
                wp.full((n, 2), 6, dtype=int), wp.zeros((n, 2, 6, 2), dtype=float), cmd]
        wp.launch(_closing, (n, 2), args)
        np.testing.assert_array_equal(state.numpy()[:, :, 0], expected)
        np.testing.assert_array_equal(cmd.numpy().reshape(n, 2, 2)[:, :, 0] == 0, expected)
        sums.zero_()
        cmd.fill_(.4)
        wp.launch(_closing, (n, 2), args)
        np.testing.assert_array_equal(state.numpy()[:, :, 0], expected)
        np.testing.assert_array_equal(cmd.numpy().reshape(n, 2, 2)[:, :, 1] == 0, expected)


def test_trial_masks_nonsettled_and_rejects_unmatched_boards(tmp_path):
    side = torch.tensor([0, 1, 0, 1], device="cuda")
    d = dict(valid=torch.tensor([1, 1, 1, 0], device="cuda"),
             winner=torch.tensor([0, 0, -1, -1], device="cuda"))
    out = points(d, side)
    assert out[:3].tolist() == [1., 0., .5] and out[3].isnan()
    paths = [tmp_path / "reg", tmp_path / "gold"]
    for i, p in enumerate(paths):
        p.mkdir()
        (p / "manifest.json").write_text(json.dumps(dict(
            layouts=1, opponents=["buzzer"], first_seed=15 + i, golden=bool(i),
            dr=False, gold_offset=800000, models=[])))
    with pytest.raises(ValueError, match="Different seeds"):
        summarize(*paths)


@torch.no_grad()
def test_final_gold_export_and_release(tmp_path):
    final = TRAINED.with_suffix(".onnx")
    policy, _ = load_checkpoint(TRAINED, device="cuda:0")
    ox = _ONNXPolicyCPU(final)
    h = policy.init_hidden(1, device="cuda")
    rng = np.random.default_rng(455)
    for _ in range(4):
        obs = rng.standard_normal((1, policy.obs_dim)).astype(np.float32)
        mask = (rng.random((1, policy.n_skills)) > .3).astype(np.float32)
        skill, switch, _, _, _, h = policy.act(torch.from_numpy(obs).cuda(), torch.from_numpy(mask).cuda(),
                                              h, deterministic=True)
        assert ox.step(obs[0], mask[0]) == (int(skill.item()), bool(switch.item()))
        np.testing.assert_allclose(ox.h, h.cpu().numpy(), atol=2e-5)

    with ZipFile(build(tmp_path / "guard.zip", gold_model=final)) as archive:
        assert archive.read("models/ppo_gold.onnx") == final.read_bytes()
        archive.extractall(tmp_path)
    code = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
for name in ('torch', 'warp', 'mujoco', 'win_lab', 'mujoco_warp'):
    sys.modules[name] = None
from strategy_v2.portable_runtime import PhaseLivePolicy
for team, own, piece in [('red', (440,1000), 215), ('white', (2560,1000), 2785)]:
    car = PhaseLivePolicy(team, bank_threshold=8, golden_model='models/ppo_gold.onnx')
    obs = dict(frame='field', units='mm', pieces=[dict(team=team, x=piece, y=1000, value=10)])
    out = car.command(obs, own_xy=own, elapsed_s=8.)
    assert out['action'] == 'hold_goal' and out['hold_since_s'] == 8.
    out = car.command(dict(obs,pieces=[]), own_xy=own, elapsed_s=119.85)
    assert out['action'] == 'hold_goal' and out['vx_m_s'] == 0 and out['vy_m_s'] == 0
    assert car.command({}, own_xy=None, elapsed_s=120.)['action'] == 'stop'
    car.reset(golden=True)
    assert car.hold_since is None
    assert car.command(obs, own_xy=own, elapsed_s=0.)['action'] != 'hold_goal'
    car.reset()
    assert car.command(dict(obs,pieces=[]), own_xy=own, elapsed_s=0.)['action'] != 'hold_goal'
    timed = PhaseLivePolicy(team, bank_threshold=4, bank_after_s=20.)
    assert timed.command(obs, own_xy=own, elapsed_s=19.95)['action'] != 'hold_goal'
    assert timed.command(obs, own_xy=own, elapsed_s=20.1)['action'] == 'hold_goal'
"""
    subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, check=True)
