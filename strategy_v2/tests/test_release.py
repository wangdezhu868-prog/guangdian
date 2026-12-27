"""Validate the shipped controllers, not just a freshly initialized network."""
import hashlib
import json
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import torch

from strategy_v2.package_portable import DEFAULT, build
from strategy_v2.policy_net import load_checkpoint
from strategy_v2.portable.bundle import resolve_member_path
from strategy_v2.portable_runtime import _ONNXPolicyCPU


@torch.no_grad()
def test_archived_onnx_matches_trained_weights():
    rng = np.random.default_rng(8673028)
    for member in json.loads(DEFAULT.read_text("utf8"))["portfolio_entries"]:
        if member["kind"] != "nn":
            continue
        policy, _ = load_checkpoint(resolve_member_path(DEFAULT, member, "path"), device="cuda:0")
        session = _ONNXPolicyCPU(resolve_member_path(DEFAULT, member, "onnx_path")).sess
        hidden = policy.init_hidden(1, device="cuda")
        state = hidden.cpu().numpy()
        for _ in range(3):
            x = rng.standard_normal((1, policy.obs_dim)).astype(np.float32)
            logits, term, value, hidden = policy.forward_step(torch.from_numpy(x).cuda(), hidden)
            out = session.run(None, {"obs": x, "h_in": state})
            state = out[-1]
            for actual, expected in zip(out, (logits, term, value, hidden), strict=True):
                np.testing.assert_allclose(actual.ravel(), expected.cpu().numpy().ravel(), rtol=1e-4, atol=2e-5)


def test_portable_zip_offline_in_isolated_process(tmp_path):
    dest = tmp_path / "isolated"
    with ZipFile(build(tmp_path / "robot.zip")) as z:
        assert z.testzip() is None
        assert not any(name.endswith(".pt") for name in z.namelist())
        for row in z.read("SHA256SUMS").decode().splitlines():
            digest, name = row.split("  ", 1)
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
        for entry in json.loads(z.read("bpr_bundle.json"))["portfolio_entries"]:
            if entry["kind"] == "nn":
                assert "path" not in entry and entry["onnx_path"] in z.namelist()
        z.extractall(dest)
    script = """
import sys, json, math
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
for name in ('torch','warp','win_lab','mujoco','mujoco_warp','cv2'):
    sys.modules[name] = None
from strategy_v2.portable_runtime import PhaseLivePolicy, PortableLivePolicy
packet = json.loads(Path('vision_net/sample_plan_input.json').read_text('utf8'))
assert len(packet['pieces']) == 32
for model in ['v2_hysteresis', 'bpr_bundle.json', *Path('models').glob('*.onnx')]:
    bot = PortableLivePolicy('red', model=model)
    result = bot.command(packet, own_xy=(200., 1800.), elapsed_s=0.)
    assert result['action'] != 'stop'
    assert math.hypot(result['vx_m_s'], result['vy_m_s']) <= .65001
    assert bot.command({}, own_xy=None, elapsed_s=120.)['action'] == 'stop'
phased = PhaseLivePolicy('white')
inputs = dict(own_xy=(2800., 200.), elapsed_s=0., tracker_opponent_xy=(300., 800.),
              tracker_opponent_vxy=(80., 10.), camera_opponent_xy=(2200., 500.))
assert phased.command(packet, **inputs)['opponent_source'] == 'tracker'
assert phased.regular._last_opp_xy == (300., 800.) and phased.sprint.tick_count == 0
assert phased.command({}, own_xy=None, elapsed_s=120.)['action'] == 'stop'
phased.reset(golden=True)
assert phased.command(packet, **inputs)['opponent_source'] == 'camera'
assert phased.sprint._last_opp_xy == (2200., 500.) and phased.regular.tick_count == 0
assert phased.command({}, own_xy=None, elapsed_s=60.)['action'] == 'stop'
"""
    subprocess.run([sys.executable, "-I", "-c", script], cwd=dest, check=True)
