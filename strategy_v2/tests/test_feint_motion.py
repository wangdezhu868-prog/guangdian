"""V2 feint motion tests without physics or CUDA training."""
import numpy as np
import pytest

from strategy_v2.feint_motion_cpu import _flank_path, steer
from strategy_v2.portable.skills import SkillLibraryCPU, _seg_blocked_cpu


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("sign", [1, -1])
def test_flank_reversal_and_triggered_clear(side, sign):
    lib = SkillLibraryCPU(side)
    kin = np.array([-1., -1., 0., 0., 20., 0., 0., 0.], np.float32)
    car = np.array([2400. if side else 600., 1000., -1., -1., 0., 0., 0.], np.float32)
    assert steer(lib, car, kin, 29., -1, 7, sign, 11, True) == (11, True)
    assert not lib.best_aff.any()
    lib.best_aff[3, :2] = 1., 3.
    for mode, depth in zip((6, 7, 8, 9), (2200., 1400., 2800., 530.)):
        slot = 7 if mode == 9 else 8
        for f in (sign, -sign):
            proposal = steer(lib, car, kin, 30., mode, mode, f, 4, False)
            assert proposal == (slot, True)
            expected = [3000. - depth if side else depth, 1000. + f * (370 if mode == 9 else 460)]
            np.testing.assert_array_equal(lib.best_route[slot, -1], expected)
            vx, vy = lib.execute(car, kin, 30., *proposal)
            assert f * vy > 0. and np.hypot(vx, vy) <= .65001
    car[:2] = 1000. if side else 2000., 1000. + sign * 420.
    assert steer(lib, car, kin, 31., 8, 7, -sign, 2, False) == (8, True)
    assert steer(lib, car, kin, 31., 8, 7, sign, 2, False) == (3, True)
    lib.exec_skill, lib.exec_phase, lib.exec_meta[1] = 3, 2, 36.
    lib.exec_stall[0] = 31.
    car[1] = 1000. - sign * 100.
    lib.best_aff[3] = 0.
    assert steer(lib, car, kin, 31.15, 8, 8, sign, 2, False) == (3, False)


def test_blocked_lane_routes_around_obstacle_or_stops():
    me = 400., 540.
    for rival, endpoint in [((1400., 540.), (2200., 540.)),
                            ((2200., 540.), (2200., 190.)),
                            ((2200., 390.), me)]:
        path = _flank_path(me, rival, 0, 6, -1)
        assert path[-1] == endpoint
        for start, stop in zip((me,) + path, path):
            assert 150 <= stop[0] <= 2850 and 150 <= stop[1] <= 1850
            assert not _seg_blocked_cpu(*start, *stop, *rival, 328.)


def test_motion_cuda_parity_without_physics():
    wp = pytest.importorskip("warp")
    if not wp.is_cuda_available():
        pytest.skip("CUDA needed for kernel parity")
    from strategy_v2.feint_motion import _steer
    n = 1024
    rng = np.random.default_rng(17912)
    mode, old = (rng.integers(-1, 10, (n, 2), dtype=np.int32) for _ in range(2))
    flank = rng.choice(np.array([-1, 1], np.int32), (n, 2))
    arrays = [np.zeros((n, 2, k), np.float32) for k in (7, 8)]
    for a in arrays:
        a[:, :, :2] = rng.uniform([150, 150], [2850, 1850], (n, 2, 2))
    arrays[1][:, :, 4] = rng.uniform(0, 2, (n, 2))
    cur = rng.integers(-1, 10, (n, 2), dtype=np.int32)
    phase = rng.integers(0, 7, (n, 2), dtype=np.int32)
    meta = np.zeros((n, 2, 6), np.float32)
    meta[:, :, 1] = rng.uniform(109, 113, (n, 2))
    meta[:, :, 5] = rng.integers(0, 2, (n, 2))
    stall = np.zeros((n, 2, 3), np.float32)
    aff = rng.uniform(-1, 2, (n, 2, 12, 6)).astype(np.float32)
    route = np.zeros((n, 2, 12, 12), np.float32)
    push = np.zeros((n, 2, 12), np.int32)
    chosen = np.full_like(cur, 9)
    switch = np.zeros_like(cur)
    out = [cur, phase, meta, stall, aff, route, push, chosen, switch]
    with wp.ScopedDevice("cuda:0"):
        def dev(a):
            return wp.array(a, dtype=float if a.dtype == np.float32 else int)
        gpu = list(map(dev, out))
        wp.launch(_steer, (n, 2), [*map(dev, arrays), 110., dev(mode), dev(old), dev(flank), *gpu])
        for i, s in np.ndindex((n, 2)):
            lib = SkillLibraryCPU(s)
            lib.exec_skill, lib.exec_phase = int(cur[i, s]), int(phase[i, s])
            lib.exec_meta, lib.exec_stall = meta[i, s], stall[i, s]
            lib.best_aff, lib.best_route = aff[i, s], route[i, s].reshape(12, 6, 2)
            lib.best_pphase = push[i, s]
            chosen[i, s], switch[i, s] = steer(lib, arrays[0][i,s], arrays[1][i,s],
                                               110., mode[i, s], old[i, s], flank[i, s], 9, False)
            cur[i, s], phase[i, s] = lib.exec_skill, lib.exec_phase
        for g, a in zip(gpu, out):
            np.testing.assert_allclose(g.numpy(), a, atol=2e-6, rtol=1e-6)
