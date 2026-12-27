"""Regression on Warp's CPU target, isolated from the test runner and all CUDA arenas."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def _cpu_child():
    # Set CUDA_VISIBLE_DEVICES in the parent before importing Warp or any project module.
    import numpy as np
    from types import SimpleNamespace
    from unittest.mock import patch
    import warp as wp
    wp.config.log_level = wp.LOG_WARNING
    wp.config.kernel_cache_dir = os.environ["MINI_TEST_CACHE"]
    wp.init()
    if wp.get_cuda_device_count() != 0:
        raise RuntimeError("This test must have no visible CUDA devices")
    from mujoco_warp._src import solver, constraint, warp_util
    import mujoco_warp as mw
    from strategy_v2 import stable294_guarded as guard
    from strategy_v2 import stable294_sparse as old
    from strategy_v2.stable294_capacity import native_model

    # A stock kernel was requested before the opt-in. A changed lane variable
    # cannot alter its cache key. Fail explicitly without emptying anyone's cache.
    with patch.dict(warp_util._KERNEL_CACHE):
        constraint._efc_contact_jac_sparse(0, 3, 0, False)
        cached = dict(warp_util._KERNEL_CACHE)
        with np.testing.assert_raises_regex(RuntimeError, "already cached"):
            guard.install()
        np.testing.assert_equal(warp_util._KERNEL_CACHE == cached, True)
        np.testing.assert_equal(constraint._CONTACT_JAC_LANES, 8)
    with patch.object(constraint, "_CONTACT_JAC_LANES", 1):
        with np.testing.assert_raises_regex(RuntimeError, "already active"):
            guard.install()
    record = guard.install()
    np.testing.assert_equal(guard.install(), record)
    record["modules"].clear()
    np.testing.assert_equal("stable294_guarded" in guard.install()["modules"], True)
    np.testing.assert_equal(solver._update_constraint_init_qfrc_constraint_sparse is guard.force_kernel, True)
    with patch.object(solver, "_update_constraint_init_qfrc_constraint_sparse", old.force_kernel):
        with np.testing.assert_raises_regex(RuntimeError, "replaced"):
            guard.install()
    with wp.ScopedDevice("cpu"):
        m = native_model()
        d = mw.make_data(m, nworld=2, nconmax=192, njmax=768)
        a = SimpleNamespace(model=m, sim=mw.put_model(m), data=d, n=2)
        guard.guard_layout(a)
        with patch.object(d, "njmax", 772):
            with np.testing.assert_raises_regex(ValueError, "capacity"):
                guard.guard_layout(a)
        m.geom_condim[6] = 1
        with np.testing.assert_raises_regex(ValueError, "contact dimension"):
            guard.guard_layout(a)
        m.geom_condim[6] = 3
        guard.guard_layout(a)
        _probe_fixture(wp, np, d, guard)
        cases = [_kernel_cases(wp, np, old.force_kernel, guard.force_kernel, cap, compact)
                 for cap in (12, 768) for compact in (False, True)]
    print("CHECKED", json.dumps(dict(cuda_visible=wp.get_cuda_device_count(), cases=cases)))


def _probe_fixture(wp, np, d, guard):
    """Only the CPU storage is real. Populate two synthetic contacts for the diagnostics."""
    d.nacon.numpy()[0] = 2
    d.nefc.numpy()[:] = 4
    e = d.efc
    e.jtdaj_nblock.numpy()[:] = 1
    e.jtdaj_adr.numpy()[:, 0] = 0
    e.jtdaj_nrow.numpy()[:, 0] = 4
    e.id.numpy()[:, :4] = np.array([[1], [0]])
    d.contact.efc_address.numpy()[:2] = np.arange(4)
    d.contact.worldid.numpy()[:2] = [1, 0]
    e.J_rowadr.numpy()[:, :4] = [6, 2, 0, 4]
    e.J_rownnz.numpy()[:, :4] = 2
    e.J_colind.numpy()[:, 0, :8] = [1, 0]*4
    e.J.numpy()[:, 0, :8] = [1, 2]*4
    e.force.numpy()[:, :4] = [1, 2, 3, 4]
    d.qfrc_constraint.zero_()
    d.qfrc_constraint.numpy()[:, :2] = [20, 10]
    peaks = wp.array(np.array([2, 4, 0], dtype=np.int32), device="cpu")
    np.testing.assert_equal(guard._probe_check(d, peaks)["max_abs_jtf_error"], 0.)
    for arr, index, value, msg in (
            (peaks, 1, 768, "capacity"),
            (e.id, (1, 0), 1, "contact address"),
            (e.J_rowadr, (0, 0), 0, "overlapping"),
            (e.J_colind, (0, 0, 1), -1, "column"),
            (e.force, (1, 1), 7, "force mismatch")):
        view = arr.numpy()
        old = view[index]
        view[index] = value
        with np.testing.assert_raises_regex(ValueError, msg):
            guard._probe_check(d, peaks)
        view[index] = old


def _kernel_cases(wp, np, original, bounded, cap, compact):
    # Use exact binary fractions, so a missed row or repeated lane cannot hide
    # in tolerance. Distinct supports have 2..6 columns as in the physical model.
    n, nv = 9, 100
    rng = np.random.default_rng(940+cap)
    w, r, j = np.indices((n, cap, 6))
    cnt = (2+(w[:, :, 0]+r[:, :, 0]) % 5).astype(np.int32)
    off = (6*r[:, :, 0]).astype(np.int32)
    col = ((w*3+r*7+j*11) % nv).astype(np.int32)
    jac = rng.integers(-12, 13, size=col.shape).astype(np.float32)/16
    f = rng.integers(1, 8, size=(n, cap)).astype(np.float32)/8
    f[:, ::9] = 0
    mapping = np.broadcast_to(np.arange(nv, dtype=np.int32)[::-1], (n, nv)).copy()
    mapping[:, ::5] = -1
    changed = np.ones(n, dtype=np.int32)
    done = np.zeros(n, dtype=bool)
    done[-1], changed[-2] = True, 0
    initial = np.ones((n, nv), dtype=np.float32)/4
    # Exactly full, one extra block, and an extreme untrusted counter.
    over = np.array([0, 4, cap-4, cap, cap+4, 2**31-1, cap+20, cap+4, cap+4], dtype=np.int32)
    clipped = np.minimum(over, cap)
    mask = ((r < clipped[:, None, None]) & (j < cnt[:, :, None])
            & (changed[w] != 0) & ~done[w])
    target = mapping[w, col] if compact else col
    mask &= target >= 0
    reference = initial.copy()
    np.add.at(reference, (w[mask], target[mask]), (jac*f[:, :, None])[mask])
    if np.all(reference[4:7] == initial[4:7]):
        raise AssertionError("inactive over-capacity worlds")

    def upload(arr):
        return wp.array(arr, device="cpu")

    args = [upload(arr) for arr in (cnt, off, col.reshape(n, 1, -1),
            jac.reshape(n, 1, -1), f, mapping, changed, done)]

    def launch(factory, counts):
        inp, out = upload(counts), upload(initial.copy())
        wp.launch(factory(compact, 0, False), dim=(n, cap), inputs=[inp]+args,
                  outputs=[out], device="cpu")
        wp.synchronize_device("cpu")
        np.testing.assert_array_equal(inp.numpy(), counts)
        return out.numpy().copy()

    # Never feed invalid sizes into the archived implementation.
    baseline = launch(original, clipped)
    regular = launch(bounded, clipped)
    hostile = launch(bounded, over)
    for result in (baseline, regular, hostile):
        np.testing.assert_array_equal(result, reference)
    np.testing.assert_array_equal(regular, baseline)
    np.testing.assert_array_equal(hostile, baseline)
    return dict(capacity=cap, compact=compact, max_count=int(over.max()),
                dofs_checked=reference.size, max_error=float(abs(hostile-reference).max()))


class GuardedTest(unittest.TestCase):
    def test_isolated_cpu(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(prefix="mini_guarded_cpu_") as folder:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", MINI_TEST_CACHE=folder,
                       PYTHONUTF8="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            result = subprocess.run(
                [sys.executable, "-B", "-m", "strategy_v2.tests.test_stable294_guarded", "--cpu-child"],
                cwd=root, env=env, capture_output=True, text=True, encoding="utf8", errors="replace",
                timeout=150)
        output = result.stdout+result.stderr
        self.assertEqual(result.returncode, 0, output)
        reports = [json.loads(line[8:]) for line in result.stdout.splitlines() if line.startswith("CHECKED ")]
        self.assertEqual(len(reports), 1, output)
        record = reports[0]
        self.assertEqual(record["cuda_visible"], 0)
        self.assertEqual(len(record["cases"]), 4)
        self.assertTrue(all(case["max_error"] == 0 for case in record["cases"]))


if __name__ == "__main__":
    if sys.argv[1:] == ["--cpu-child"]:
        _cpu_child()
    else:
        unittest.main()
