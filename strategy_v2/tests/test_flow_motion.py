"""No arena. Check the actual motion proposals, committed routes and GPU mirror."""
import numpy as np
import pytest

from strategy_v2.flow_motion_cpu import steer
from strategy_v2.portable.skills import SkillLibraryCPU


def propose(lib, mode, old, xy=(400., 1000.), enemy=(-1., -1.), now=40.):
    car = np.asarray([*xy, -1., -1., 0., 0., 0.], dtype=np.float32)
    kin = np.asarray([*enemy, 0., 0., 0., 0., 0., 0.], dtype=np.float32)
    return steer(lib, car, kin, now, mode, old, 9, False)


@pytest.mark.parametrize("side", [0, 1])
def test_direct_goals_and_change_while_in_motion(side):
    lib = SkillLibraryCPU(side)
    xy = (2600. if side else 400., 1000.)
    car = np.array([*xy, -1., -1., 0., 0., 0.], np.float32)
    kin = np.array([-1., -1., 0., 0., 20., 0., 0., 0.], np.float32)
    first = propose(lib, 3, 1, xy)
    assert first == (8, True)
    np.testing.assert_array_equal(lib.best_route[8, -1], [2160. if side else 840., 1000.])
    vx, vy = lib.execute(car, kin, 40., *first)
    assert vx * (1-2*side) > 0. and vy == 0.
    assert propose(lib, 3, 3, xy, now=40.15) == (8, False)
    assert propose(lib, 4, 3, xy, now=40.3) == (8, True)
    assert lib.best_route[8, -1, 0] == (200. if side else 2800.)
    assert propose(lib, 2, 4, xy, now=40.45) == (7, True)
    np.testing.assert_array_equal(lib.best_route[7, -1], [2635. if side else 365., 1000.])
    assert propose(lib, 1, 2, xy, now=40.6) == (-1, False)
    assert (lib.exec_skill, lib.exec_phase) == (-1, 6)
    assert not lib.exec_meta.any()
    assert propose(lib, 0, 1, xy, now=40.75) == (9, False)


def test_flank_choice_blocked_path_stall_and_clear():
    lib = SkillLibraryCPU(0)
    assert propose(lib, 4, 1, enemy=(1600., 540.)) == (8, True)
    np.testing.assert_array_equal(lib.best_route[8, -1], [2800., 1460.])
    assert propose(lib, 2, 4, xy=(1200., 1100.), enemy=(365., 1000.)) == (7, True)
    assert np.all(lib.best_route[7] == (1200., 1100.))
    lib.exec_skill, lib.exec_phase, lib.exec_meta[1] = 8, 1, 55.
    lib.exec_stall[:] = 37., 400., 1000.
    assert propose(lib, 4, 4) == (8, True)  # stall must replan
    lib.exec_stall[0] = 39.9
    lib.best_aff[3, :2] = 1., -2.
    assert propose(lib, 4, 4) == (8, False)
    lib.best_aff[3, 1] = 2.
    assert propose(lib, 4, 4) == (3, True)
    lib.exec_skill = 3
    assert propose(lib, 4, 4) == (3, False)
    lib.exec_meta[1] = 39.
    assert propose(lib, 4, 4) == (3, True)
    assert propose(lib, 0, 4) == (9, False)
    assert lib.exec_skill == -1


def test_strip_choice_freshness_and_occluded_face():
    lib = SkillLibraryCPU(0)
    lib.best_aff[:3, 0] = 1.
    lib.best_aff[:3, 1] = 4., 3., 50.
    lib.best_aff[:3, 4] = 6., 2., 11.
    assert propose(lib, 5, 3, now=110.) == (1, True)
    lib.exec_skill, lib.exec_phase, lib.exec_meta[1] = 1, 2, 115.
    lib.exec_stall[0] = 110.
    assert propose(lib, 5, 5, now=110.) == (1, False)
    lib.best_aff.fill(0.)
    lib.exec_meta[5] = 1.
    assert propose(lib, 5, 5, now=110.) == (1, False)
    lib.exec_meta[5] = 0.
    assert propose(lib, 5, 5, now=110.) == (9, False)


def test_motion_cuda_parity_without_physics():
    wp = pytest.importorskip("warp")
    if not wp.is_cuda_available():
        pytest.skip("CUDA needed for kernel parity")
    from strategy_v2.flow_motion import _steer
    n = 360
    rng = np.random.default_rng(17912)
    mode, old = (rng.integers(0, 6, n, dtype=np.int32) for _ in range(2))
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
        wp.launch(_steer, n, [*map(dev, arrays), 110., dev(mode), dev(old), *gpu])
        for i in range(n):
            s = i % 2
            lib = SkillLibraryCPU(s)
            lib.exec_skill, lib.exec_phase = int(cur[i, s]), int(phase[i, s])
            lib.exec_meta, lib.exec_stall = meta[i, s], stall[i, s]
            lib.best_aff, lib.best_route = aff[i, s], route[i, s].reshape(12, 6, 2)
            lib.best_pphase = push[i, s]
            chosen[i, s], switch[i, s] = steer(lib, arrays[0][i,s], arrays[1][i,s],
                                               110., mode[i], old[i], 9, False)
            cur[i, s], phase[i, s] = lib.exec_skill, lib.exec_phase
        for g, a in zip(gpu, out):
            np.testing.assert_allclose(g.numpy(), a, atol=2e-6, rtol=1e-6)
