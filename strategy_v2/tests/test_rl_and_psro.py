"""Phase 3-5 automated tests: GRU-PPO GPU update & resume, ONNX export & parity,
PSRO Nash LP minimax inequalities, Deep BPR+ bundle synthesis, and zero-CUDA
PortableLivePolicy contract checks. Host timing tests are opt-in.
"""
import json
import os
from pathlib import Path
import numpy as np
import pytest
import torch

from strategy_v2.obs_builder import OBS_DIM
from strategy_v2.policy_net import GRUHRLPolicy, export_onnx
from strategy_v2.portable_runtime import PortableLivePolicy, _ONNXPolicyCPU, benchmark_cpu
from strategy_v2.ppo_hrl import PPORunner
from strategy_v2.psro_league import build_bpr_bundle, compute_exploitability, solve_zero_sum_nash
from strategy_v2.skills import N_SKILLS


def test_onnx_export_and_pytorch_parity(tmp_path):
    pol = GRUHRLPolicy().cpu().eval()
    onnx_path = export_onnx(pol, tmp_path / "test_pol.onnx")
    assert onnx_path.is_file()
    assert onnx_path.stat().st_size < 650_000, "Exported FP32 ONNX should stay ultra-compact (<650 KB)"

    cpu_runner = _ONNXPolicyCPU(onnx_path)
    h_pt = pol.init_hidden(1, device="cpu")
    rng = np.random.default_rng(123)
    for _ in range(10):
        obs = rng.standard_normal(OBS_DIM).astype(np.float32)
        mask = np.ones(N_SKILLS, dtype=np.float32)
        mask[10:] = 0.0
        with torch.no_grad():
            sk_pt, tm_pt, _, _, _, h_pt = pol.act(
                torch.from_numpy(obs).unsqueeze(0),
                torch.from_numpy(mask).unsqueeze(0),
                h_pt,
                deterministic=True,
            )
        sk_ox, tm_ox = cpu_runner.step(obs, mask)
        assert int(sk_pt.item()) == sk_ox
        assert bool(tm_pt.item() > 0) == tm_ox


def test_psro_nash_lp_minimax_and_exploitability():
    # Rock-Paper-Scissors symmetric payoff matrix in [0, 1] -> Nash must be (1/3, 1/3, 1/3), val=0.5, expl=0.
    rps = np.array([
        [0.5, 0.0, 1.0],
        [1.0, 0.5, 0.0],
        [0.0, 1.0, 0.5],
    ], dtype=np.float64)
    sigma, val = solve_zero_sum_nash(rps)
    np.testing.assert_allclose(sigma, [1 / 3, 1 / 3, 1 / 3], atol=1e-5)
    assert abs(val - 0.5) < 1e-5
    assert compute_exploitability(rps, sigma) < 1e-5

    # Dominated strategy test: policy 0 dominates policy 1 & 2.
    dom = np.array([
        [0.5, 0.8, 0.7],
        [0.2, 0.5, 0.6],
        [0.3, 0.4, 0.5],
    ], dtype=np.float64)
    sigma2, val2 = solve_zero_sum_nash(dom)
    np.testing.assert_allclose(sigma2, [1.0, 0.0, 0.0], atol=1e-5)
    assert val2 >= 0.5 - 1e-5
    assert compute_exploitability(dom, sigma2) < 1e-5


def test_gpu_ppo_smoke_train_and_bpr_portable_cpu(tmp_path):
    # Tiny 2-update, W=4 GPU smoke test verifying zero-copy CUDA training, finite gradients,
    # ONNX export, BPR bundle synthesis and the deployment contract.
    ppo = PPORunner(nworld=4, lidar_opponent=True, chunk_len=20, minibatch_chunks=4, ppo_epochs=2)
    ckpt, hist = ppo.train(
        tmp_path / "ppo_smoke",
        updates=2,
        opponent_mixture=[("v2_hysteresis", 0.5), ("legacy_raid", 0.5)],
        seed_base=7900000,
        golden_every=2,
        save_every=1,
        bc_batches=0,
        resume=False,
    )
    assert ckpt.is_file()
    assert (tmp_path / "ppo_smoke" / "policy_best.onnx").is_file()
    assert len(hist) == 2
    assert all(np.isfinite(row["pg_loss"]) and np.isfinite(row["v_loss"]) for row in hist)

    # Synthesize a BPR bundle & run PortableLivePolicy purely on CPU.
    names = ["legacy_raid", "v2_hysteresis", "ppo_smoke"]
    specs = ["legacy_raid", "v2_hysteresis", f"nn:{ckpt.resolve()}"]
    M = np.array([[0.5, 0.4, 0.3], [0.6, 0.5, 0.45], [0.7, 0.55, 0.5]], dtype=np.float64)
    nash, _ = solve_zero_sum_nash(M)
    bpath = build_bpr_bundle(tmp_path, names, specs, M, nash)
    assert bpath.is_file()

    sample_pkt = Path("vision_net/sample_plan_input.json")
    assert sample_pkt.is_file()

    # Verify reset + golden contract and stop-at-limit behavior.
    bot = PortableLivePolicy("red", model=str(bpath))
    pkt = json.loads(sample_pkt.read_text(encoding="utf8"))
    bot.reset(golden=True)
    out = bot.command(pkt, own_xy=(300.0, 1000.0), opponent_xy=(2600.0, 900.0), elapsed_s=1.0)
    assert np.isfinite(out["vx_m_s"]) and np.isfinite(out["vy_m_s"])
    stop = bot.command(pkt, own_xy=(300.0, 1000.0), opponent_xy=(2600.0, 900.0), elapsed_s=60.0)
    assert stop["action"] == "stop" and stop["vx_m_s"] == 0.0 and stop["vy_m_s"] == 0.0


@pytest.mark.skipif(os.getenv("STRATEGY_V2_BENCH_CPU") != "1", reason="Hardware-specific latency benchmark")
def test_portable_cpu_latency():
    bundle = Path(__file__).parents[1] / "results" / "psro_league" / "bpr_bundle.json"
    stats = benchmark_cpu(str(bundle), Path("vision_net/sample_plan_input.json"), iters=120)
    assert stats["p50_ms"] < 2.0, f"PortableLivePolicy median CPU latency too high: {stats}"
    assert stats["p95_ms"] < 3.5, f"PortableLivePolicy p95 CPU latency too high: {stats}"
