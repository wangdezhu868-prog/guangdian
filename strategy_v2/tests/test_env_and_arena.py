"""Phase 0 tests: Unified CUDA zero-copy Warp<->PyTorch, ArenaV2 determinism,
LiDAR/ablation modes, Domain Randomization, compliance fouls, and legacy adapter.
"""
import numpy as np
import pytest
import torch
import warp as wp

from strategy_v2.arena_v2 import ArenaV2, DomainRandomizationConfig
from strategy_v2.legacy_adapter import LegacyAgentPool


def test_cuda_warp_torch_zero_copy():
    assert torch.cuda.is_available(), "PyTorch CUDA must be available"
    assert wp.is_cuda_available(), "Warp CUDA must be available"
    dev = wp.get_device("cuda:0")
    w_arr = wp.array(np.arange(16, dtype=np.float32), dtype=float, device=dev)
    t_arr = wp.to_torch(w_arr)
    assert t_arr.is_cuda
    assert t_arr.data_ptr() == w_arr.ptr
    t_arr.mul_(2.0)
    wp.synchronize_device(dev)
    np.testing.assert_allclose(w_arr.numpy(), np.arange(16, dtype=np.float32) * 2.0)


def test_arena_v2_inplace_reset_determinism_and_lidar_modes():
    arena = ArenaV2(2, lidar_opponent=True)
    seeds = [7000100, 7000101]
    arena.reset(seeds, golden=False, lidar_opponent=True)
    cars_lidar, _, leg_cars, _ = arena.observe()
    c1 = cars_lidar.numpy().copy()
    # In LiDAR mode at t=0, cars start at opposite corners (200,1800) & (2800,200):
    # legacy camera cannot see opponent, whereas LiDAR sees opponent (with 98% prob).
    leg1 = leg_cars.numpy().copy()
    assert leg1[0, 0, 2] < 0.0, "Legacy camera must not see opposite corner at t=0"

    # Second reset with same seeds must produce bit-identical initial qpos & observations.
    arena.reset(seeds, golden=False, lidar_opponent=True)
    cars_lidar2, _, _, _ = arena.observe()
    np.testing.assert_array_equal(c1, cars_lidar2.numpy())

    # Ablation mode: lidar_opponent=False must hide opposite corner at t=0.
    arena.reset(seeds, golden=False, lidar_opponent=False)
    cars_nol, _, _, _ = arena.observe()
    assert cars_nol.numpy()[0, 0, 6] == 0.0
    assert cars_nol.numpy()[0, 0, 2] < 0.0


def test_arena_v2_domain_randomization_and_compliance_monitor():
    dr = DomainRandomizationConfig()
    arena = ArenaV2(4, lidar_opponent=True, dr_config=dr)
    arena.reset([7000200, 7000201, 7000202, 7000203], dr_seed=42)
    params = arena.dr_params.numpy()
    assert np.all((params[:, 0] >= dr.floor_mu_min - 1e-6) & (params[:, 0] <= dr.floor_mu_max + 1e-6))
    assert np.all((params[:, 2] >= dr.lateral_scale_min - 1e-6) & (params[:, 2] <= dr.lateral_scale_max + 1e-6))
    assert not np.allclose(params[0], params[1]), "DR worlds should sample distinct parameters"

    # Deliberately drive both cars head-on into each other (in open south lane) to verify ram/pin foul detection.
    arena.reset([7000210, 7000211, 7000212, 7000213], dr_config=None, use_default_dr=False)
    q = arena.data.qpos.numpy()
    q[:, 0], q[:, 1] = 1.30, 0.35
    q[:, 2], q[:, 3] = 1.65, 0.35
    arena.data.qpos.assign(q)
    cmd = np.zeros((4, 4), dtype=np.float32)
    cmd[:, 0] = 0.60   # red charges right
    cmd[:, 2] = -0.60  # white charges left
    total_pen = np.zeros((4, 2), dtype=np.float32)
    for _ in range(12):
        arena.observe()
        arena.cmd.assign(cmd)
        arena.step()
        total_pen += arena.step_foul_penalty.numpy()
    fouls = arena.foul_counts.numpy()
    assert fouls[:, :, :2].sum() > 0, "Head-on sustained ram/pin must trigger compliance monitor"
    assert total_pen.sum() > 0.0


def test_legacy_adapter_runs_frozen_champions():
    arena = ArenaV2(2, lidar_opponent=False)
    arena.reset([7000300, 7000301], golden=True)
    pool = LegacyAgentPool(2)
    pool.configure([
        ("legacy_switch_gate_race", "legacy_raid"),
        ("legacy_poach", "legacy_learned_gate"),
    ])
    for _ in range(40):
        arena.observe()
        arena.cmd.zero_()
        pool.step(arena, golden=True)
        arena.step()
    assert int(arena.health.numpy().sum()) == 0
    # Ensure cars actually moved under frozen controllers.
    q0 = arena.q0.numpy()
    q1 = arena.data.qpos.numpy()
    disp = np.linalg.norm(q1[:, :2] - q0[:, :2], axis=-1)
    assert np.all(disp > 0.15)
