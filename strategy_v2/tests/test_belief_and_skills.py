"""Phase 1-2 tests: Persistent belief + LiDAR invalidation, privacy isolation,
online opponent modeling + change-point flip, MuJoCo physics verification of new
skills (wall_slide_return, l_combo_score, exile_clear, gold_blitz), and exact
GPU Warp vs CPU NumPy parity.
"""
import numpy as np
import pytest
import warp as wp

from strategy_v2.arena_v2 import ArenaV2
from strategy_v2.belief import BeliefStateCPU, BeliefStateGPU
from strategy_v2.hysteresis_switcher import HysteresisSwitcherCPU, HysteresisSwitcherGPU
from strategy_v2.opponent_model import OpponentModelCPU, OpponentModelGPU
from strategy_v2.skills import SKILL_ID, SkillLibraryCPU, SkillLibraryGPU


def test_lidar_swept_corridor_invalidation_and_voi():
    b_cpu = BeliefStateCPU(team=0)
    # Step 1: Red at (400, 1000) sees a White King at (1100, 1000) inside FOV.
    car = np.array([400.0, 1000.0, 2600.0, 1000.0, 0.0, 0.0, 1.0], dtype=np.float32)
    dets = np.full((32, 4), -1.0, dtype=np.float32)
    dets[0] = [1100.0, 1000.0, 1.0, 10.0]
    tracks, summary = b_cpu.update(car, dets, new_cam=True)
    assert summary[4] == 1.0
    slot = int(np.where(tracks[:, 4] >= 0.0)[0][0])
    assert tracks[slot, 6] == 0.0
    conf_before = float(tracks[slot, 5])

    # Step 2: Red retreats to (200, 1800) so (1100, 1000) is out of FOV (> 1.35 m) & ages > 0.25s.
    car_far = np.array([200.0, 1800.0, 1300.0, 1000.0, -500.0, 0.0, 1.0], dtype=np.float32)
    for _ in range(3):
        b_cpu.update(car_far, np.full((32, 4), -1.0, dtype=np.float32), new_cam=False)

    # Step 3: Opponent LiDAR sweeps straight across (1100, 1000) -> (950, 1000).
    car_sweep = np.array([200.0, 1800.0, 950.0, 1000.0, -500.0, 0.0, 1.0], dtype=np.float32)
    tracks, summary = b_cpu.update(car_sweep, np.full((32, 4), -1.0, dtype=np.float32), new_cam=False)
    assert tracks[slot, 6] == 1.0, "LiDAR swept piece must be flagged disturbed"
    assert float(tracks[slot, 5]) < conf_before * 0.5
    assert float(summary[15]) > 0.0, "Disturbed VOI hotspot must rise"


def test_opponent_model_identifies_and_flips_on_midgame_switch():
    om = OpponentModelCPU(team=0)
    summary = np.zeros(16, dtype=np.float32)
    # Phase A (15s = 100 ticks): opponent repeatedly invades Red's goal (raider_poacher = 1).
    for _ in range(100):
        car = np.array([1500.0, 1000.0, 520.0, 980.0, -400.0, 20.0, 1.0], dtype=np.float32)
        post, _ = om.update(car, summary)
    assert int(np.argmax(post)) == 1, f"Expected raider_poacher(1), got {post}"
    assert float(post[1]) > 0.55

    # Phase B (10s = 67 ticks): opponent switches mid-game to sweeping North long wall (exile_sweeper = 2).
    for _ in range(67):
        car = np.array([1500.0, 1000.0, 1500.0, 210.0, 30.0, -350.0, 1.0], dtype=np.float32)
        post, _ = om.update(car, summary)
    assert float(post[2]) > float(post[1]), f"Expected exile_sweeper(2) to overtake raider(1), got {post}"


def test_privacy_isolation_gpu():
    dev = wp.get_device("cuda:0")
    b = BeliefStateGPU(2)
    om = OpponentModelGPU(2)
    sk = SkillLibraryGPU(2)
    sw = HysteresisSwitcherGPU(2)
    sw.configure([("v2_hysteresis", "v2_hysteresis"), ("v2_hysteresis", "v2_hysteresis")])

    cars = np.zeros((2, 2, 7), dtype=np.float32)
    cars[:, 0] = [1400.0, 1000.0, 2500.0, 1000.0, -200.0, 0.0, 1.0]
    cars[:, 1] = [2500.0, 1000.0, 1400.0, 1000.0, 0.0, 0.0, 1.0]
    dets = np.full((2, 2, 32, 4), -1.0, dtype=np.float32)
    # Identical Red detections in both worlds.
    dets[:, 0, 0] = [1100.0, 1000.0, 0.0, 10.0]
    dets[:, 0, 1] = [1200.0, 950.0, 0.0, 5.0]
    # Deliberately different White private detections in world 0 vs world 1.
    dets[0, 1, 0] = [2750.0, 1000.0, 1.0, 10.0]
    dets[1, 1, 0] = [2200.0, 400.0, 0.0, 5.0]

    cars_g = wp.array(cars, dtype=float, device=dev)
    dets_g = wp.array(dets, dtype=float, device=dev)
    ticks_g = wp.array([0, 0], dtype=int, device=dev)
    active_g = wp.array([1, 1], dtype=int, device=dev)
    cmd_g = wp.zeros((2, 4), dtype=float, device=dev)

    tracks, summary = b.update(cars_g, dets_g, ticks_g, active_g)
    post, kin = om.update(cars_g, summary, active_g)
    sk.evaluate(cars_g, tracks, summary, kin, ticks_g, active_g, golden=False)
    chosen, do_sw = sw.select(active_g, ticks_g, False, summary, post, sk)
    sk.execute(cars_g, kin, ticks_g, active_g, sw.side_mask, chosen, do_sw, cmd_g)

    np.testing.assert_array_equal(summary.numpy()[0, 0], summary.numpy()[1, 0])
    np.testing.assert_array_equal(sk.best_score.numpy()[0, 0], sk.best_score.numpy()[1, 0])
    np.testing.assert_array_equal(cmd_g.numpy()[0, :2], cmd_g.numpy()[1, :2])


def _run_single_skill_physics_fixture(skill_name: str, setup_fn, steps: int = 80, golden: bool = False):
    arena = ArenaV2(1, lidar_opponent=True)
    arena.reset([7000500], golden=golden)
    q = arena.data.qpos.numpy()
    colors = arena._colors.numpy()
    values = arena._values.numpy()
    # Move all 32 disks to far parked slots along south-east before placing test pieces.
    for i in range(32):
        q[0, 4 + 3 * i] = 2.85 - (i % 8) * 0.075
        q[0, 5 + 3 * i] = 1.92 - (i // 8) * 0.075
    setup_fn(q, colors, values)
    arena.data.qpos.assign(q)
    arena._colors.assign(colors)
    arena._values.assign(values)

    b = BeliefStateGPU(1)
    om = OpponentModelGPU(1)
    sk = SkillLibraryGPU(1)
    s_id = SKILL_ID[skill_name]
    chosen = wp.array([[s_id, -1]], dtype=int, device=arena.dev)
    do_sw = wp.array([[0, 0]], dtype=int, device=arena.dev)
    mask = wp.array([[1, 0]], dtype=int, device=arena.dev)

    for _ in range(steps):
        cars_v2, dets, _, _ = arena.observe()
        tracks, summary = b.update(cars_v2, dets, arena.ticks, arena.active)
        _, kin = om.update(cars_v2, summary, arena.active)
        sk.evaluate(cars_v2, tracks, summary, kin, arena.ticks, arena.active, golden=golden)
        arena.cmd.zero_()
        sk.execute(cars_v2, kin, arena.ticks, arena.active, mask, chosen, do_sw, arena.cmd)
        arena.step()
        if int(arena.active.numpy()[0]) == 0:
            break
    return arena.data.qpos.numpy()[0], arena.live_score.numpy()[0], int(arena.flags.numpy()[0])


def test_new_skills_physics_wall_slide_lcombo_exile_and_gold():
    # 1. wall_slide_return: Red piece near Red short wall (185, 420) slides vertically into Red goal!
    def setup_wall(q, colors, values):
        q[0, 0], q[0, 1] = 0.22, 0.18
        q[0, 2], q[0, 3] = 2.80, 0.20
        q[0, 4], q[0, 5] = 0.185, 0.45
        colors[0, 0], values[0, 0] = 1, 5

    _, sc, _ = _run_single_skill_physics_fixture("wall_slide_return", setup_wall, steps=55)
    assert sc[0] >= 5, f"wall_slide_return should score 5 pts along short wall, got {sc}"

    # 2. l_combo_score: Red King at (1100, 500) outside goal Y-band -> zero-turn L-combo into Red goal!
    def setup_lcombo(q, colors, values):
        q[0, 0], q[0, 1] = 1.10, 0.20
        q[0, 2], q[0, 3] = 2.80, 1.80
        q[0, 4], q[0, 5] = 1.10, 0.50
        colors[0, 0], values[0, 0] = 1, 10

    _, sc, _ = _run_single_skill_physics_fixture("l_combo_score", setup_lcombo, steps=90)
    assert sc[0] >= 10, f"l_combo_score should score 10-pt King in one L-combo, got {sc}"

    # 3. exile_clear: White King inside White goal (2800, 1060) -> exiled out AND near long wall!
    def setup_exile(q, colors, values):
        q[0, 0], q[0, 1] = 2.55, 0.65
        q[0, 2], q[0, 3] = 0.25, 0.25
        q[0, 4], q[0, 5] = 2.80, 1.06
        colors[0, 0], values[0, 0] = 2, 10

    q_end, sc, _ = _run_single_skill_physics_fixture("exile_clear", setup_exile, steps=70)
    assert sc[1] == 0, f"exile_clear must clear White King out of White goal, got {sc}"
    king_y = q_end[5] * 1000.0
    assert min(king_y, 2000.0 - king_y) < 350.0 or q_end[4] * 1000.0 < 2300.0, (
        f"exile_clear should push King deep toward long wall or midfield, got ({q_end[4]*1000:.1f}, {king_y:.1f})"
    )

    # 4. gold_blitz: Fast single-pawn Golden Goal win!
    def setup_gold(q, colors, values):
        q[0, 0], q[0, 1] = 1.35, 1.00
        q[0, 2], q[0, 3] = 2.80, 0.20
        q[0, 4], q[0, 5] = 0.95, 1.00
        colors[0, 0], values[0, 0] = 1, 1

    _, _, flag = _run_single_skill_physics_fixture("gold_blitz", setup_gold, steps=50, golden=True)
    assert (flag & 1) != 0, f"gold_blitz must score fast legal Golden Goal, got flag={flag}"


def test_gpu_vs_cpu_exact_parity():
    arena = ArenaV2(1, lidar_opponent=True)
    arena.reset([7000600], golden=False)
    b_gpu = BeliefStateGPU(1)
    om_gpu = OpponentModelGPU(1)
    sk_gpu = SkillLibraryGPU(1)
    sw_gpu = HysteresisSwitcherGPU(1)
    sw_gpu.configure([("v2_hysteresis", "v2_hysteresis")])

    b_cpu = BeliefStateCPU(team=0)
    om_cpu = OpponentModelCPU(team=0)
    sk_cpu = SkillLibraryCPU(team=0)
    sw_cpu = HysteresisSwitcherCPU("v2_hysteresis")

    max_cmd_err = 0.0
    max_post_err = 0.0
    for step in range(35):
        cars_v2, dets, _, _ = arena.observe()
        t_tick = int(arena.ticks.numpy()[0])
        new_cam = (t_tick == 0) or (t_tick // 40 != max(0, t_tick - 30) // 40)
        now = t_tick * 0.005

        tracks_g, sum_g = b_gpu.update(cars_v2, dets, arena.ticks, arena.active)
        post_g, kin_g = om_gpu.update(cars_v2, sum_g, arena.active)
        sk_gpu.evaluate(cars_v2, tracks_g, sum_g, kin_g, arena.ticks, arena.active, golden=False)
        chosen_g, do_sw_g = sw_gpu.select(arena.active, arena.ticks, False, sum_g, post_g, sk_gpu)
        arena.cmd.zero_()
        sk_gpu.execute(cars_v2, kin_g, arena.ticks, arena.active, sw_gpu.side_mask, chosen_g, do_sw_g, arena.cmd)

        # Mirror exact same inputs on zero-CUDA CPU stack for Red (side 0).
        car_np = cars_v2.numpy()[0, 0]
        det_np = dets.numpy()[0, 0]
        tracks_c, sum_c = b_cpu.update(car_np, det_np, new_cam=new_cam)
        post_c, kin_c = om_cpu.update(car_np, sum_c)
        sk_cpu.evaluate(car_np, tracks_c, sum_c, kin_c, now, golden=False)
        ch_c, sw_c = sw_cpu.select(now, False, sum_c, post_c, sk_cpu)
        vx_c, vy_c = sk_cpu.execute(car_np, kin_c, now, ch_c, sw_c)

        max_post_err = max(max_post_err, float(np.abs(post_g.numpy()[0, 0] - post_c).max()))
        gpu_cmd = arena.cmd.numpy()[0, :2]
        max_cmd_err = max(max_cmd_err, float(np.abs(gpu_cmd - np.array([vx_c, vy_c], dtype=np.float32)).max()))
        arena.step()

    assert max_post_err < 1e-4, f"Opponent posterior GPU vs CPU drift: {max_post_err}"
    assert max_cmd_err < 2e-3, f"Velocity command GPU vs CPU drift: {max_cmd_err} m/s"
