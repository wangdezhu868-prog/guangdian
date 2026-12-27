"""CUDA regressions for camera-only inputs, paired domains and period boundaries."""
import numpy as np
import pytest

from strategy_v2.arena_v2 import ArenaV2, DomainRandomizationConfig
from strategy_v2.legacy_adapter import LegacyAgentPool


@pytest.fixture(scope="module")
def arena():
    return ArenaV2(2, shared_localization=True)


def test_without_lidar_uses_only_measured_frame_positions(arena):
    seeds = [8431001, 8431001]
    arena.reset(seeds, lidar_opponent=False)
    q = arena.data.qpos.numpy()
    q[:, :4] = (0.5, 0.45, 1.2, 0.45)
    arena.data.qpos.assign(q)
    velocity = arena.data.qvel.numpy()
    velocity[:, 2] = (0.6, -0.6)
    arena.data.qvel.assign(velocity)
    current, _, legacy, _ = arena.observe()
    first = current.numpy().copy()
    # Same poses and measurement noise, deliberately opposite hidden velocities.
    np.testing.assert_array_equal(first[0], first[1])
    np.testing.assert_array_equal(first[:, :, :4], legacy.numpy())
    assert (first[:, :, 6] == 1.0).all()
    assert (first[:, :, 4:6] == 0.0).all()
    arena.step()
    # The 150 ms control tick precedes the next camera exposure.
    np.testing.assert_array_equal(arena.observe()[0].numpy(), first)
    arena.step()
    current, _, legacy, _ = arena.observe()
    second = current.numpy()
    np.testing.assert_array_equal(second[:, :, :4], legacy.numpy())
    expected = 0.55 * (second[:, :, 2:4] - first[:, :, 2:4]) / 0.30
    np.testing.assert_allclose(second[:, :, 4:6], expected, atol=1e-3)


def test_swap_keeps_domain_and_reset_keeps_sensor_default(arena):
    cfg = DomainRandomizationConfig()
    arena.reset([8431002, 8431003], lidar_opponent=False, dr_config=cfg, dr_seed=99)
    domain = arena.dr_params.numpy().copy()
    delay = arena.dr_delay.numpy().copy()
    arena.step()
    assert (arena.data.time.numpy() > 0.0).all()
    arena.reset([8431003, 8431002], dr_config=cfg, dr_seed=99)
    np.testing.assert_array_equal(arena.dr_params.numpy(), domain[::-1])
    np.testing.assert_array_equal(arena.dr_delay.numpy(), delay[::-1])
    assert arena.lidar_opponent and arena.shared_localization
    assert (arena.data.time.numpy() == 0).all()
    assert (arena._camera_ticks.numpy() == -1).all()
    cars, det, legacy, _ = arena.observe()
    np.testing.assert_array_equal(cars.numpy()[:, :, :2], legacy.numpy()[:, :, :2])
    radar_detections = det.numpy().copy()
    arena.reset([8431003, 8431002], lidar_opponent=False, dr_config=cfg, dr_seed=99)
    np.testing.assert_array_equal(arena.observe()[1].numpy(), radar_detections)


def test_asymmetric_sensor_follows_each_side_and_resets(arena):
    seeds = [8652000, 8652000]
    arena.reset(seeds, lidar_opponent=False)
    camera = arena.observe()[0].numpy().copy()
    arena.reset(seeds, lidar_opponent=True)
    radar = arena.observe()[0].numpy().copy()
    assert not np.array_equal(camera, radar)
    arena.reset(seeds, lidar_opponent=[(True, False), (False, True)])
    mixed = arena.observe()[0].numpy()
    for i in range(2):
        np.testing.assert_array_equal(mixed[i, i], radar[i, i])
        np.testing.assert_array_equal(mixed[i, 1-i], camera[i, 1-i])
    arena.reset(seeds)
    np.testing.assert_array_equal(arena.observe()[0].numpy(), radar)


def test_first_gold_event_and_restart(arena):
    arena.reset([8431004, 8431005], golden=True)
    assert arena.max_control_steps == 400
    q = arena.data.qpos.numpy()
    teams = arena._colors.numpy()
    for world in range(2):
        red = 4 + 3 * np.flatnonzero(teams[world] == 1)[0]
        q[world, red:red+2] = (0.2, 1.0)
    white = 4 + 3 * np.flatnonzero(teams[1] == 2)[0]
    q[1, white:white+2] = (2.8, 1.0)
    arena.data.qpos.assign(q)
    # Both fixtures end on the first physics tick.
    arena.max_control_steps = 1
    arena.step()
    result = arena.finish()
    np.testing.assert_array_equal(result["gold_mask"].numpy(), [1, 3])
    np.testing.assert_array_equal(result["winner"].numpy(), [0, -1])
    np.testing.assert_array_equal(result["valid"].numpy(), [1, 1])
    np.testing.assert_allclose(result["gold_time"].numpy(), [0.005, 0.005])
    np.testing.assert_array_equal(arena.live_score.numpy(), result["score"].numpy())
    arena.reset([8431004, 8431005])
    assert arena.max_control_steps == 800
    assert (arena.flags.numpy() == 0).all()
    assert (arena.live_score.numpy() == 0).all()
    assert (arena.active.numpy() == 1).all()


def test_partial_legacy_schedule_is_rejected():
    pool = LegacyAgentPool(2)
    with pytest.raises(ValueError, match="pairs of legacy assignments"):
        pool.configure([("legacy_intercept", None)])
