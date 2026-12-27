"""Opt-in bounded force assembly for a NEW Mini study. Does not patch files.

Use in a fresh, single-threaded worker before creating the first arena.
    from strategy_v2.stable294_guarded import install
    engine_record = install()
CPU regression (the child process hides all GPUs)
    python -B -m unittest strategy_v2.tests.test_stable294_guarded
Optional standalone GPU smoke test, only when explicitly invoked
    python -B -m strategy_v2.stable294_guarded --probe

沿用 stable294_engine 的 Newton、4 行接触、单线道接触雅可比和原有容量。
首次安装拒绝已有的接触核缓存，不删除或重编旧进程的缓存。force 仅读取实际分配行，
保留原始 nefc、overflow 和峰值供 _finish 排除异常批。截断只保护这一处越界，
不会使过载结果有效，也不能修复错误的稀疏列索引、数据损坏或任意模型。请勿与旧入口
混在一个进程。旧设计锁、旧引擎和已完成的实验不使用此模块。

Based on stable294_sparse and google-deepmind/mujoco_warp 4.0.1 _src/solver.py
(Apache-2.0). The only arithmetic change in the force kernel is the row bound.
"""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import warp as wp

from strategy_v2.stable294 import ROOT, sha
from strategy_v2.stable294_capacity import (NCON, NJ, WIDTH, XML, IGNORED, guard_model,
                                           local_guard, require)

_INSTALLED = None
_UTIL_SHA = "ad5c10d7bfac46b930faff03a860adeef86a5b588ac0733db09d8d1e9931d142"
_BASE = {
    "versions": {"warp-lang": "1.17.0", "mujoco-warp": "4.0.1", "mujoco": "4.0.1"},
    "solver": "5e03972d7934d1077f75ac36df6f2528f0b3927e8984beae0d50a9576b2db922",
    "constraint": "5157e4f58c072f81db3a6c96e70c589fbb3a303922f5fc1db84451e43c45538c",
    "modules": {
        "stable294_engine": "e64679be465f44e8db53458c7119fe31e64b5ec587497a8cb02edcc8d539a136",
        "stable294_sparse": "7e7a1eda54bd78f8df3f2cc384cffc93575646ac009cdfacb0a89dd90d5238ed",
        "stable294_rows": "59080493607503a5cfb31b3b0ef1170aa4a637bc01b25c287fb407e81202acab",
        "stable294": "1673e66f20c0813963f61f2d22672b706707213c6abfaad11ee03a42fdb142d7",
        "arena_v2": "b40491d7ea094814366bf57d5fba54f0844a20e7b98f266f659b2ab40664dbae",
    },
}


@lru_cache(None)
def force_kernel(compact, nv, deterministic=False):
    """Factory signature must match MJWarp's sparse solver callback."""
    @wp.kernel(module="unique", enable_backward=False)
    def force(nefc: wp.array[int], cnt: wp.array2d[int], off: wp.array2d[int],
              col: wp.array3d[int], jac: wp.array3d[float], f: wp.array2d[float],
              mapping: wp.array2d[int], changed: wp.array[int], done: wp.array[bool],
              out: wp.array2d[float]):
        w, i = wp.tid()
        if done[w] or changed[w] == 0 or i >= 32:
            return
        # nefc can exceed njmax before the vendor records its overflow flag.
        # Preserve the counter for health reporting; restrict this read only.
        for row in range(wp.min(nefc[w], cnt.shape[1])):
            u = f[w, row]
            if u == 0.0:
                continue
            for j in range(i, cnt[w, row], 32):
                ix = off[w, row]+j
                c = col[w, 0, ix]
                if wp.static(compact):
                    c = mapping[w, c]
                    if c < 0:
                        continue
                wp.atomic_add(out[w], c, jac[w, 0, ix]*u)
    return force


def guard_layout(arena):
    """Host metadata only. No device synchronization inside CUDA capture."""
    guard_model(arena.model)
    s, d, n = arena.sim, arena.data, int(arena.n)
    require(s.is_sparse and (s.nv, s.ngeom, s.nmaxcondim) == (100, 38, 3)
            and int(s.opt.solver) == 2 and int(s.opt.cone) == 0 and not int(s.opt.enableflags),
            "unexpected device model")
    require(n > 0 and (d.nworld, d.naconmax, d.njmax, d.njmax_nnz) ==
            (n, n*NCON, NJ, NJ*WIDTH), "unexpected contact/constraint capacity")
    e = d.efc
    for name in ("J_rownnz", "J_rowadr", "force", "id", "jtdaj_adr", "jtdaj_nrow"):
        require(getattr(e, name).shape == (n, NJ), "unexpected row layout "+name)
    require(e.J_colind.shape == e.J.shape == (n, 1, NJ*WIDTH), "unexpected sparse storage")
    require(d.contact.efc_address.shape == (n*NCON, 4), "unexpected contact slots")


def _fresh(arena, constraint, solver, util):
    """Cache key omits _CONTACT_JAC_LANES on this release. Never reuse an old kernel."""
    if hasattr(arena._physics, "_stable_mask") or constraint._CONTACT_JAC_LANES != 8:
        raise RuntimeError("A solver patch is already active. Use a fresh worker.")
    if sha(Path(util.__file__)) != _UTIL_SHA:
        raise RuntimeError("Unverified Warp cache implementation")
    suffix = (constraint.__name__, "_efc_contact_jac_sparse")
    if any(key[-2:] == suffix for key in util._KERNEL_CACHE):
        raise RuntimeError("Sparse contact kernel already cached. Use a fresh worker.")
    for obj, name in ((arena, "_physics"), (constraint, "_sort_constraints"),
                      (constraint, "_efc_contact_jac_sparse"), (solver, "_use_incremental"),
                      (solver, "_jtdaj_groups_per_world"), (solver, "_update_gradient_grad"),
                      (solver, "_update_constraint_init_qfrc_constraint_sparse")):
        fn = getattr(obj, name)
        if fn.__module__ != (arena.__module__ if obj is arena else obj.__name__) or fn.__name__ != name:
            raise RuntimeError("Modified "+name+". Use a fresh worker.")


def install():
    """Opt in once per worker. Return serializable provenance for a new lock."""
    global _INSTALLED
    from mujoco_warp._src import constraint, solver, warp_util
    from strategy_v2 import arena_v2, mini_geometry, stable294_engine
    from strategy_v2.stable294_rows import reorder
    cls = arena_v2.ArenaV2
    if _INSTALLED is not None:
        status, check = _INSTALLED
        check()
        return deepcopy(status)
    _fresh(cls, constraint, solver, warp_util)
    geometry = mini_geometry.record()
    require(geometry["xml"] == XML, "different Mini XML")
    layout = local_guard(geometry, _BASE)
    mini_geometry.install()
    status = stable294_engine.install()
    solver._update_constraint_init_qfrc_constraint_sparse = force_kernel
    physics = cls._physics
    hooks = [(obj, name, getattr(obj, name)) for obj, name in (
        (solver, "_use_incremental"), (solver, "_jtdaj_groups_per_world"),
        (constraint, "_efc_contact_jac_sparse"), (solver, "_update_gradient_grad"))]

    def check():
        if (cls._physics is not guarded or arena_v2.field_mjcf is not mini_geometry.xml
                or solver._update_constraint_init_qfrc_constraint_sparse is not force_kernel
                or constraint._sort_constraints is not reorder or constraint._CONTACT_JAC_LANES != 1
                or any(getattr(obj, name) is not saved for obj, name, saved in hooks)):
            raise RuntimeError("Guarded engine was replaced. Use a fresh worker.")

    def guarded(self):
        check()
        guard_layout(self)
        physics(self)

    guarded._stable_mask = 2
    cls._physics = guarded
    check()
    status["modules"].update({name:sha(ROOT/(name+".py"))
                              for name in ("stable294_capacity", "stable294_guarded")})
    status.update(guarded_version=1, guarded_layout=layout, warp_util_sha256=_UTIL_SHA,
                  geometry=geometry, method=status["method"]+
                  " Bounded force loop min(nefc, allocated rows). Reject capacity flags.")
    _INSTALLED = deepcopy(status), check
    return status


def _probe_check(d, peaks):
    """Read one completed smoke-test substep. No mutation or archive writes."""
    import numpy as np
    n = int(d.nacon.numpy()[0])
    ne = d.nefc.numpy().astype(np.int64)
    nc, nr, bits = (int(x) for x in peaks.numpy())
    require(0 <= n <= nc < d.naconmax and 0 <= ne.min() <= ne.max() <= nr < NJ
            and not bits & ~IGNORED, "capacity or overflow alert")
    e = d.efc
    require(np.all(ne % 4 == 0) and np.array_equal(e.jtdaj_nblock.numpy()*4, ne),
            "invalid four-row grouping")
    w, r = np.nonzero(np.arange(NJ)[None, :] < ne[:, None])
    require(len(w) > 0, "probe did not encounter a contact")
    b, h = w[::4], r[::4]//4
    require(np.all(e.jtdaj_nrow.numpy()[b, h] == 4)
            and np.array_equal(e.jtdaj_adr.numpy()[b, h], 4*h), "bad group addresses")
    ids = e.id.numpy()[w, r]
    require(np.all((ids >= 0) & (ids < n)), "invalid contact ID")
    addr = d.contact.efc_address.numpy()[:n]
    world = d.contact.worldid.numpy()[:n]
    require(np.array_equal(world[ids], w)
            and np.array_equal(addr[ids[::4]], r.reshape(-1, 4))
            and np.array_equal(ids, np.repeat(ids[::4], 4))
            and np.count_nonzero(addr[:, 0] >= 0) == len(h), "contact address mismatch")
    # Independently assemble J^T f in float64, using a conservative fp32
    # multiply/add error bound per DOF. This checks reduction, not contact physics.
    c = e.J_rownnz.numpy()[w, r]
    off = e.J_rowadr.numpy()[w, r]
    require(np.all((c > 0) & (c <= WIDTH) & (off >= 0) &
                   (off.astype(np.int64)+c <= d.njmax_nnz)), "invalid sparse range")
    i, j = np.nonzero(np.arange(WIDTH)[None, :] < c[:, None])
    index = off[i]+j
    wi = w[i]
    require(np.unique(wi*d.njmax_nnz+index).size == len(i), "overlapping sparse storage")
    col = e.J_colind.numpy()[wi, 0, index]
    got = d.qfrc_constraint.numpy()
    require(np.all((col >= 0) & (col < got.shape[1])), "invalid sparse column")
    products = e.J.numpy()[wi, 0, index].astype(np.float64)*e.force.numpy()[w, r][i]
    total = np.zeros_like(got, dtype=np.float64)
    scale = np.zeros_like(total)
    count = np.zeros_like(total)
    np.add.at(total, (wi, col), products)
    np.add.at(scale, (wi, col), abs(products))
    np.add.at(count, (wi, col), 1.)
    error = abs(total-got)
    u = 2*count*2.**-24
    require(np.all(np.isfinite(got)) and np.all(np.isfinite(total)) and
            np.all(error <= 1.e-7+scale*u/(1.-u)), "J transpose force mismatch")
    return dict(active_contacts=len(h), nacon=n, nefc_max=int(ne.max()),
                nacon_peak=nc, nefc_peak=nr, overflow_or=bits, max_abs_jtf_error=float(error.max()))


def probe():
    """Opt-in GPU check only. Same t=24 command/substep protocol as stable294_micro."""
    import torch
    import numpy as np
    if not torch.cuda.is_available():
        raise RuntimeError("The optional probe needs CUDA. CPU tests use unittest.")
    record = install()
    from strategy_v2.g12_gpu import G12
    from strategy_v2.arena_v2 import _limit_and_delay_cmd
    from strategy_v2.g12_plan import DR
    import strategy_v2.g9_gpu as backend
    backend.DR = DR
    seed = 30710000
    with torch.no_grad():
        g = G12(480, shared_localization=True)
        a = g.arena
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(g.dev))):
            require(install() == record and int(a.sim.opt.deterministic) == 2, "patch missing")
            g.prepare(seed, True)
            g.start_tick, g.states, g.extra = -1, {}, {}
            for t in range(24):
                g.tick(t)
            g.start_tick, g.prior, g.fork_x = 24, g.truth(), None

            def limit():
                wp.launch(_limit_and_delay_cmd, (a.n, 2), [a.cmd, a._cmd_prev, a._cmd_exec, a.active,
                          a.dr_params, a.dr_delay, a.health], device=a.dev)

            original = a.step
            try:
                a.step = limit
                g.tick(24)
            finally:
                a.step = original
            snap = g.checkpoint()
            states, metrics = [], []
            for _ in range(2):
                g.restore(24, snap)
                wp.capture_launch(a._graph)
                metrics.append(_probe_check(a.data, a.peaks))
                require(not np.any(a.health.numpy()), "arena health failure")
                states.append({k: getattr(a.data, k).numpy().copy()
                               for k in ("qpos", "qvel", "qacc", "qfrc_constraint")})
            for k, x in states[0].items():
                require(np.isfinite(x).all() and np.array_equal(x, states[1][k]), "replay drift "+k)
            require(metrics[0] == metrics[1], "probe metadata drift")
    return dict(device=torch.cuda.get_device_name(), worlds=480, seed=seed, tick=24,
                duration_s=.005, repeats=2, replay_equal=True, engine=record, measured=metrics[0])


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", required=True, help="Explicit GPU smoke test")
    parser.parse_args()
    print(json.dumps(probe(), allow_nan=False))
