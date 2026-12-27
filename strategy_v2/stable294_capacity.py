"""Read-only capacity audit for the frozen Mini 294 solver and its paired trials.

Run from the project root with the pinned environment, on CPU only.
    python -B -m strategy_v2.stable294_capacity --self-test
    python -B -m strategy_v2.stable294_capacity --scope all --json
    python -B -m strategy_v2.stable294_capacity --scope g16 --records-only
    python -B -m strategy_v2.stable294_capacity --scope complete --pack capacity.npz --json
    python -B strategy_v2/stable294_capacity.py --recount capacity.npz --json

本工具不导入 Warp、Torch 或仿真入口。默认核对本地源码和 CPU 模型，再按物理批次检查
正式归档。--records-only 仅需 NumPy，省去本机源码和模型检查，仍需所选批次原始结果和
锁文件。--self-test 独立运行反例和 CPU 边界测试。缺失、未写完或哈希不符均不视为通过。
all 为 G16 加常规赛两域及配套金棋，共 8 个归档；complete 另含独立 G17 和换车
正式赛，共 13 个归档。两项研究的结果不可合并推断胜率。--pack 仅在全部输入可核验
时写入指定新文件，保留原始健康位、有效性、局号、恢复物理分组所需的列、静止时刻和
常规赛未静止叶子的末次最大棋速。bit 16 对应额外 3 s 内未记录到全部棋速低于
0.5 mm/s 的采样点，和 bit 8 分开统计。换车原始记录无末速。接收方用
--recount 和 NumPy 即可从小包重算，可加 --sha256 及随包独立登记的摘要。小包保留原
归档摘要供追查，无法单独证明摘录过程或重建整份大归档。复算不需要本地工程。

证据链仅适用于这里锁定的引擎与数据格式。ArenaV2._physics 在每个 5 ms 子步调用
win_lab.warp_match._peak_all_steps，累计全批 nacon 峰、全批各世界 nefc 最大峰和
overflow 按位或。exit_rollout.Branches.checkpoint / restore 包含 peaks 和 d.overflow。
win_lab.device_arena._finish 将两个峰之一达到容量的整批，或最终非迭代 overflow 非零
的单世界，在 health 置 8。故有一条缺少该位就能排除该批峰值达到上限，整批置位时
无法区分是哪类原因。该标志不会证明求解收敛、浮点数一致、J 行映射正确或没有一切
越界。正式归档没保留精确峰和 peaks[2]，无法恢复原始余量及迭代告警。用独立复跑
获取这些值时，应在每次 finish 后、下次 rewind/reset 前保存整个 peaks、overflow 和
health，然后用 check_peaks 对每次快照复核。该函数只接收已复制的 CPU 整数数组。

事后验收不能代替内核限界。锁定的 stable294_sparse.force 直接迭代 nefc，超量时
可能先于 _finish 越界。今后更换模型或重编引擎时应将行数限制为 min(nefc, njmax)
并拒收溢出批次。这里不更改归档或运行中的图。压力反例仅用 CPU 原生碰撞检测，不是
对 GPU 或实车的复现。脚本不会把人为深穿透的试验局面用作训练或比赛证据。
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parent
STABLE = ROOT / "results" / "stable294"
G16 = ROOT / "results" / "g16"
G17 = ROOT / "results" / "g17"
NJ, NCON, WIDTH, ROWS = 768, 192, 6, 4
IGNORED = (1 << 9) | (1 << 10)  # ITERATIONS, LS_ITERATIONS only
TRIAL = "2c4ab154a12aeedc47aea53366447bace5f44b8251686540021b806eac75b7f5"
G_PLAN = "8fabca33bd35c28db842e1e846b869f4be044e2de25a6e9dd69d41d1efe35274"
G_ENGINE = "91b88238d6617e3b0fc0069ff8ecd17f27ae509e4279428ab24ead3d6fb965c7"
G_GEOMETRY = "a998e7004bfb58e446ada2b4aa2ba5c4c0cb351bf9bf6c1ba2e48cfb84469450"
G17_PLAN = "e6aa3e4feac641caca58b6480735aba0f0382f553b72ebab1f6b2bc3b7f3540e"
SWAP_PLAN = "849ad141b4f5bd2178b9380e5b9f88d0b03b4470fbb24c177178fcf05c568e5b"
XML = "4de4cfe95a9eb4f129e563bff8eaa3cc52c5a0c1c7722cbfb69533ea211ba2bd"
SCOPES = ("all", "complete", "g16", "g17", "swap", "stable", "fixed", "noise",
          "gold", "fixed-gold", "noise-gold")
LOCKS = dict(g16=G_PLAN, g17=G17_PLAN, gold=TRIAL, play=TRIAL, swap=SWAP_PLAN)
TAGS = ("main_A", "main_B", "random_A", "random_B")
STUDY = dict(g16=(31710000, ("ppo", "repeat", "race", "late")),
             g17=(32710000, ("ppo", "ppo_repeat", "vision", "vision_repeat")))
G_KEYS = ("health", "valid", "sizes", "board", "side", "domain", "orientation", "opponent")
FIELDS = dict(g16=G_KEYS, g17=G_KEYS+("order",), gold=("health", "valid"),
              play=("health", "points", "board", "role", "side", "index", "allocation", "sub",
                    "settled", "unsettled_speed"),
              swap=("health", "points", "board", "side", "scenario", "allocation", "settled"))


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        require(sha256(raw).hexdigest() == expected, f"changed file {path}")
    return json.loads(raw)


def integers(x, shape, name):
    a = np.asarray(x)
    require(a.shape == shape and a.dtype.kind in "biu", f"{name} shape/dtype")
    require(np.all(a >= 0) and np.all(a <= 2**31-1), f"{name} out of range")
    return a.astype(np.int64)


def check_peaks(peaks, overflow, health):
    """Check one optional, terminal, synchronized CPU snapshot before rewind."""
    n = len(health)
    require(n > 0, "empty batch")
    nc, nr, bits = map(int, integers(peaks, (3,), "peaks"))
    overflow = integers(overflow, (n,), "overflow")
    health = integers(health, (n,), "health")
    full = nc >= n*NCON or nr >= NJ
    require(((health & 8 != 0) == (full | ((overflow & ~IGNORED) != 0))).all(),
            "health does not match _finish")
    require(nr % ROWS == 0, "expected four-row blocks")
    require((int(np.bitwise_or.reduce(overflow)) & ~bits) == 0, "peak mask misses flags")
    return dict(nacon_peak=nc, nefc_peak=nr, nacon_headroom=n*NCON-nc,
                nefc_headroom=NJ-nr, overflow_or=bits, iteration_or=bits & IGNORED,
                capacity_clear=not full and not (bits & ~IGNORED))


def guard_model(m):
    """Validate the assumptions needed for four-row sorting and six-column support."""
    import mujoco as mj
    require((m.nq, m.nv, m.ngeom, m.nbody, m.njnt) == (100, 100, 38, 35, 100),
            "unexpected dimensions")
    require(mj.mj_isSparse(m) and m.opt.solver == mj.mjtSolver.mjSOL_NEWTON
            and m.opt.cone == mj.mjtCone.mjCONE_PYRAMIDAL, "expected sparse pyramidal Newton")
    require(int(m.opt.enableflags) == 0 and
            int(m.opt.disableflags) == int(mj.mjtDisableBit.mjDSBL_WARMSTART),
            "unexpected flags, sleep or warm start")
    require(not any((m.nflex, m.npair, m.neq, m.ntendon, m.nexclude))
            and not np.any(m.dof_frictionloss) and not np.any(m.jnt_limited),
            "non-contact or special constraints")
    require(np.all(m.geom_condim == 3) and np.all(m.geom_contype == 1)
            and np.all(m.geom_conaffinity == 1), "unexpected contact dimension or filters")
    require(np.array_equal(m.geom_bodyid, [0]*4+list(range(1, 35)))
            and np.all(m.body_parentid == 0)
            and np.array_equal(m.body_dofnum, [0, 2, 2]+[3]*32), "unexpected chains")
    require(np.all(m.geom_type[:6] == mj.mjtGeom.mjGEOM_BOX)
            and np.all(m.geom_type[6:] == mj.mjtGeom.mjGEOM_SPHERE)
            and np.all(m.geom_size[4:6, :2] == .147) and np.all(m.geom_size[6:, 0] == .0335),
            "Mini geometry differs")
    slide, hinge = int(mj.mjtJoint.mjJNT_SLIDE), int(mj.mjtJoint.mjJNT_HINGE)
    require(np.array_equal(m.jnt_type, [slide]*4+[slide, slide, hinge]*32)
            and np.array_equal(m.jnt_axis, np.eye(3)[[0, 1]*2+[0, 1, 2]*32]),
            "expected fixed-heading cars and planar discs")
    # io.py:1815-1829,1844-1875,2078-2082. Independent root bodies have
    # disjoint chains. Every enabled pair contributes the sum of its DOFs.
    dofs = m.body_dofnum[m.geom_bodyid]
    k = max(int(dofs[i]+dofs[j]) for i in range(m.ngeom) for j in range(i)
            if m.geom_bodyid[i] != m.geom_bodyid[j])
    require(k == WIDTH and NJ == ROWS*NCON, "sparse support/capacity changed")
    return dict(nv=m.nv, geom=m.ngeom, condim=3, rows_per_contact=ROWS,
                njmax_per_world=NJ, naconmax_per_batch="192*nworld",
                max_columns=k, njmax_nnz_per_world=NJ*k)


def native_model():
    # Reconstruct the same XML without importing any Warp-decorated module.
    from hardware_v3.contact_fit.width import width_mjcf
    import mujoco as mj
    xml = width_mjcf("box294", {"full_width": 294})
    require(sha256(xml.encode()).hexdigest() == XML, "unexpected MJCF")
    return mj.MjModel.from_xml_string(xml)


def local_guard(geometry, engine):
    from importlib.metadata import distribution
    for k, v in engine["versions"].items():
        require(distribution(k).version == v, f"version {k}")
    for name, val in geometry["sources"].items():
        require(digest(ROOT.parent/name) == val, name)
    for name, val in engine["modules"].items():
        require(digest(ROOT/(name+".py")) == val, name)
    mjw = distribution("mujoco-warp").locate_file("mujoco_warp/_src")
    for name, val in {
        "io": "6389903896daad733ab97825e82b723263b9f41e4734328161a2ce07eaa11111",
        "forward": "7a3a345f5ee23143bbf31d734ddf0fb7a9db4b20fd4693c7665ece1f101150c6",
        "types": "db7a84772640b3215da4767323cb556d3cafd76e735dfbd9868a9c466419b068",
        "solver": engine["solver"], "constraint": engine["constraint"],
    }.items():
        require(digest(mjw/(name+".py")) == val, "vendor "+name)
    require(digest(ROOT/"exit_rollout.py") ==
            "f0fad556225919f2100cd2505142da27530be49add61aba805cc929248de73a2",
            "checkpoint code changed")
    return dict(xml_sha256=XML, **guard_model(native_model()))


def batches(names, health, valid, n):
    shape = (len(names), n)
    h = integers(health, shape, "health")
    v = integers(valid, shape, "valid")
    require(np.array_equal(v, h == 0) and not np.any(h & ~31), "health/valid mismatch")
    result = []
    for name, row in zip(names, h):
        hits = int(np.count_nonzero(row & 8))
        result.append(dict(batch=name, n=n, health8=hits, other_health=int(np.count_nonzero(row & ~8)),
                           valid=int((row == 0).sum()), health_or=int(np.bitwise_or.reduce(row)),
                           health_bits={str(k):int(np.count_nonzero(row & k)) for k in (1, 2, 4, 8, 16)},
                           # Strict inequalities. These are derived ceilings, NOT measured peaks.
                           nacon_ceiling=n*NCON-1 if hits < n else None,
                           nefc_ceiling=NJ-ROWS if hits < n else None))
    return result


def run_order(allocation, sub, n):
    """Invert reserve_arena.run's per-world storage sort, retaining actual launch groups."""
    a = integers(allocation, (3, n), "allocation")
    b = integers(sub, (10, n), "sub")
    require(np.all(a[0] == 0) and np.all(np.sort(a, 0) == np.arange(3)[:, None]),
            "bad root allocation")
    for part in (b[:4], b[4:7], b[7:]):
        require(np.all(np.sort(part, 0) == np.arange(len(part))[:, None]), "bad child allocation")
    idx = np.where(b == 3, 9, np.repeat(a, [4, 3, 3], axis=0)*3+b)
    require(np.all(np.sort(idx, 0) == np.arange(10)[:, None]), "bad leaf IDs")
    return idx


def jobs(scope):
    require(scope in SCOPES, "unknown audit scope")
    keys = []
    for kind in STUDY:
        if scope in (kind, "complete") or (scope == "all" and kind == "g16"):
            keys.extend(kind+"/"+tag for tag in TAGS)
    for tag in ("fixed", "noise"):
        if scope in ("all", "complete", "stable", tag, "gold", tag+"-gold"):
            keys.append("gold/"+tag)
        if scope in ("all", "complete", "stable", tag):
            keys.append("play/"+tag)
    if scope in ("complete", "swap"):
        keys.append("swap/match")
    return keys


def read_settings(keys, records_only):
    """Only pinned lock/engine records determine the shapes used by the recount."""
    engine, geometry = None, None
    plans = {}
    for kind in dict.fromkeys(k.split("/")[0] for k in keys):
        if kind in STUDY:
            folder = G16 if kind == "g16" else G17
            p = read(folder/"plan.json", LOCKS[kind])
            e = read(folder/"engine.json", G_ENGINE if kind == "g16" else None)
            require(e["protocol"] == LOCKS[kind] and
                    e["patch"]["entry"] == "strategy_v2.stable294_engine:install", "engine binding")
            current = e["settings"]
            if kind == "g17":
                require(current == p["engine"], "G17 engine mismatch")
            geom = read(folder/"geometry.json", G_GEOMETRY)
            require((p["seed"], tuple(p["arms"])) == STUDY[kind] and p["batch"] == 480,
                    "gold study dimensions")
            if not records_only:
                sources = p["sources" if kind == "g16" else "source"]
                name = "g12_gpu.py" if kind == "g16" else "g17_gpu.py"
                require(digest(ROOT/name) == sources[name], name)
        elif kind == "swap":
            p = read(STABLE/"swap"/"plan.json", SWAP_PLAN)
            current, geom = p["engine"], p["setup"]["geometry"]
            require((p["base"], p["n"], len(p["pairs"])) == (37100000, 480, 10), "swap dimensions")
            if not records_only:
                require(digest(ROOT/"stable294_swap.py") == p["source"], "swap")
                for name in ("reply294_duel.py", "feint_arena.py"):
                    require(digest(ROOT/name) == p["code"][name], name)
        else:
            p = read(STABLE/"design.json", TRIAL)
            current, geom = p["engine"], p["geometry"]["geometry"]
            if not records_only:
                for name in ("stable294_trial.py", "reserve_arena.py", "pulse_arena.py"):
                    require(digest(ROOT/name) == p["files"][name], name)
                require(digest(ROOT/"feint_arena.py") ==
                        "f7764651c6c1fedff4c752dee40806142072be0d9096829ca52a9e2d9314581d",
                        "result processing code changed")
        if engine is not None:
            require((current, geom) == (engine, geometry), "study engines differ")
        engine, geometry = current, geom
        require(geometry["xml"] == XML and (engine["mask"], engine["flags"]) == (2, 11),
                "unexpected engine")
        plans[kind] = p
    return plans, None if records_only else local_guard(geometry, engine)


def extract(key, plan):
    """Read only the needed columns from the large ZIPs after checking their manifests."""
    kind, tag = key.split("/")
    if kind in STUDY:
        folder = G16 if kind == "g16" else G17
        path = folder/(tag+".npz")
        meta = read(path.with_suffix(".json"))
        require((meta["tag"], meta["engine"], meta["protocol"], meta["seed"]) ==
                (tag, digest(folder/"engine.json"), LOCKS[kind], plan["seed"]), "study identity "+tag)
        sha = meta["digest"]
    elif kind == "swap":
        path = STABLE/"swap"/"match.npz"
        meta = read(path.with_suffix(".json"))
        require((meta["plan"], meta["seed"], meta["n"]) ==
                (SWAP_PLAN, plan["base"], plan["n"]), "swap metadata")
        sha = meta["sha"]
    else:
        seed, dr, n = plan["sets"][tag]
        if kind == "gold":
            path = STABLE/(tag+"_gold.json")
            raw = path.read_bytes()
            meta = json.loads(raw)
            require((meta["info"], meta["plan"], meta["seed"], meta["n"], meta["dr"], meta["rivals"])
                    == (plan["geometry"], TRIAL, seed+800000, n, dr, plan["roles"][:8]), "gold metadata")
            # The JSON does not sign itself. Compare its hash when a later proof exists.
            sha = sha256(raw).hexdigest()
            proof = STABLE/tag/"results.json"
            if proof.is_file():
                require(read(proof)["proof"]["gold"] == sha, "gold proof mismatch")
            return {k: np.asarray(meta["result"][k]) for k in FIELDS[kind]}, sha
        meta = read(STABLE/tag/"manifest.json")
        require(meta["plan"] == TRIAL and meta["roles"] == plan["roles"]
                and (meta["seed"], meta["dr"], meta["layouts"]) == (seed, dr, n), "play metadata")
        path, sha = STABLE/tag/"data.npz", meta["sha"]
        proof = STABLE/tag/"results.json"
        if proof.is_file():
            require(read(proof)["proof"]["sample"] == sha, "play proof mismatch")
    require(digest(path) == sha, "archive digest "+str(path))
    with np.load(path, allow_pickle=False) as z:
        parts = {k: z[k] for k in FIELDS[kind] if k != "unsettled_speed"}
        if kind == "play":
            parts["unsettled_speed"] = z["speed"][parts["settled"] == 0]
        return parts, sha


def count(key, z):
    """Shared by archive audit and standalone recount, with fixed study dimensions."""
    kind, tag = key.split("/")
    if kind == "gold":
        return batches([key], [z["health"]], [z["valid"]], 1536)
    if kind in STUDY:
        seed, arms = STUDY[kind]
        n = 480
        r = np.arange(n)
        require(z["sizes"].shape == (2, 2) and np.allclose(z["sizes"], 294., rtol=0, atol=1e-4),
                "294 mm plate dimensions")
        require(np.array_equal(z["board"], seed+r//2 % 48)
                and np.array_equal(z["side"], r % 2) and np.array_equal(z["opponent"], r//96)
                and np.array_equal(z["domain"], np.full(n, int(tag.startswith("random"))))
                and np.array_equal(z["orientation"], np.full(n, int(tag.endswith("_B")))),
                "study world order")
        if kind == "g17":
            order = [0, 2, 3, 1] if tag.startswith("main") else [2, 0, 1, 3]
            require(np.array_equal(z["order"], order), "G17 execution order")
        return batches([key+"/"+arm for arm in arms], z["health"], z["valid"], n)
    if kind == "play":
        n = 2304
        r = np.arange(n)
        seed = 35100000 if tag == "fixed" else 35110000
        require(np.array_equal(z["board"], seed+r//2 % 96)
                and np.array_equal(z["role"], r//192), "play world order")
        idx = run_order(z["allocation"], z["sub"], n)
        stored = z["index"]
        labels = [f"{key}/root{i}/child{j}" for i, size in enumerate((4, 3, 3)) for j in range(size)]
    else:
        n = 960
        r = np.arange(n)
        require(np.array_equal(z["board"], 37100000+r//2), "swap board order")
        idx = integers(z["allocation"], (10, n), "swap allocation")
        require(np.all(np.sort(idx, 0) == np.arange(10)[:, None]), "swap allocation")
        stored = z["scenario"]
        labels = [f"{key}/pass{i}" for i in range(10)]
    require(np.array_equal(z["side"], r % 2) and
            np.array_equal(stored, np.broadcast_to(np.arange(10), (n, 10))), "stored leaf order")
    h, p = z["health"], z["points"]
    require(h.shape == p.shape == (n, 10) and np.isin(p, [-1., 0., .5, 1.]).all(),
            "leaf shape/points")
    return batches(labels, h[r, idx], p[r, idx] >= 0, n)


def settling(key, z):
    """Separate failure to stop from the solver capacity signal."""
    kind = key.split("/")[0]
    if kind not in ("play", "swap"):
        return None
    h = z["health"]
    unsettled = integers(z["settled"], h.shape, "settlement ticks") == 0
    require(np.array_equal(unsettled, (h & 16) != 0), "settlement flag mismatch")
    starts = unsettled.any(1)
    result = dict(leaves=int(unsettled.sum()), starts=int(starts.sum()),
                  layouts=int(np.unique(z["board"][starts]).size))
    if kind == "play":
        speed = z["unsettled_speed"]
        require(speed.shape == (result["leaves"],), "unsettled speed count")
        finite = np.isfinite(speed)
        require(np.all(finite | ((h[unsettled] & 4) != 0)), "nonfinite unchecked speed")
        require(np.all(speed[finite] >= .5-1.e-6), "settlement speed below limit")
        if finite.any():
            result["max_disc_speed_mm_s_min_median_max"] = [
                float(f(speed[finite])) for f in (np.min, np.median, np.max)]
    return result


def summary(scope, rows, hashes, errors, model, stops):
    bad = sum(row["health8"] for row in rows)
    return dict(scope=scope, local_model=model, completed=len(hashes), expected=len(jobs(scope)),
                missing_or_invalid=errors, branch_batches=len(rows),
                terminal_worlds=sum(row["n"] for row in rows), health8=bad,
                health_bits={str(k):sum(row["health_bits"][str(k)] for row in rows)
                             for k in (1, 2, 4, 8, 16)},
                other_health=sum(row["other_health"] for row in rows),
                capacity_clear=not errors and bad == 0, unsettled=stops,
                interpretation="Counts are terminal worlds including repeated branches. Ceilings "
                               "follow from health bit 8 and are not measured peaks. No proof of "
                               "iteration convergence or of safe behavior for arbitrary models.",
                sha256=hashes, batches=rows)


def compact(scope, fields, hashes, model_checked):
    """Produce the minimal input ZIP in memory. It contains no computed verdicts."""
    keys = jobs(scope)
    header = dict(schema=1, scope=scope, archive_sha256=hashes, source_model_checked=model_checked,
                  plans={k: LOCKS[k.split("/")[0]] for k in keys})
    arrays = {str(i)+"_"+name: fields[k][name] for i, k in enumerate(keys)
              for name in FIELDS[k.split("/")[0]]}
    data = io.BytesIO()
    meta = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    np.savez_compressed(data, header=np.frombuffer(meta, dtype=np.uint8), **arrays)
    return data.getvalue()


def recount(data, expected=None):
    """Standalone recount from exact compressed bytes, without importing the project."""
    actual = sha256(data).hexdigest()
    require(expected is None or actual == expected.lower(), "compact digest mismatch")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        header = json.loads(z["header"].tobytes())
        require(header["schema"] == 1, "wrong format")
        scope, hashes = header["scope"], header["archive_sha256"]
        keys = jobs(scope)
        require(header["plans"] == {k: LOCKS[k.split("/")[0]] for k in keys}, "wrong plan set")
        require(set(hashes) == set(keys) and
                all(len(h) == 64 and len(bytes.fromhex(h)) == 32 for h in hashes.values()),
                "source digest list")
        rows, stops = [], {}
        for i, key in enumerate(keys):
            part = {name: z[str(i)+"_"+name] for name in FIELDS[key.split("/")[0]]}
            rows.extend(count(key, part))
            status = settling(key, part)
            if status is not None:
                stops[key] = status
    result = summary(scope, rows, hashes, {}, None, stops)
    result.update(pack_sha256=actual, original_model_check_recorded=header["source_model_checked"])
    return result


def audit(scope="all", records_only=False, pack=None):
    keys = jobs(scope)
    plans, model = read_settings(keys, records_only)
    errors, rows, hashes, fields, stops = {}, [], {}, {}, {}
    for key in keys:
        try:
            arrays, source = extract(key, plans[key.split("/")[0]])
            records = count(key, arrays)
            status = settling(key, arrays)
        except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile) as exc:
            errors[key] = str(exc)
        else:
            hashes[key], fields[key] = source, arrays
            rows.extend(records)
            if status is not None:
                stops[key] = status
    result = summary(scope, rows, hashes, errors, model, stops)
    if pack is not None and not errors:
        data = compact(scope, fields, hashes, model is not None)
        check = recount(data)
        require(check["batches"] == rows and check["sha256"] == hashes and
                check["unsettled"] == stops, "compact audit mismatch")
        with pack.open("xb") as f:
            f.write(data)
        result.update(pack_sha256=check["pack_sha256"], pack_bytes=len(data))
    return result


def mixed_contact_reference(m):
    """CPU analytic planar Jacobian and independent virtual-work check.

    The native sparse columns are ascending. Match by DOF, not storage order,
    when reviewing Warp (descending chains). No claim about executed CUDA code.
    """
    import mujoco as mj
    d = mj.MjData(m)
    d.qpos[:4] = [.1465, .5, .440, .5]
    q = d.qpos[4:].reshape(32, 3)
    q[:, 0] = 1.+np.arange(32) % 8*.1
    q[:, 1] = 1.2+np.arange(32)//8*.1
    q[:3, :2] = [[.620, .5], [.686, .5], [2.967, .95]]
    mj.mj_fwdPosition(m, d)
    require((d.ncon, d.nefc, d.nJ) == (11, 44, 152) and
            set(d.efc_J_rownnz) == set(range(2, 7)), "mixed-contact fixture")
    rows = np.empty((d.nefc, m.nv))
    rows.fill(0.)
    for i, c in enumerate(d.contact):
        frame = c.frame.reshape(3, 3)
        require(c.efc_address == 4*i, "native contact slots")
        support = {}
        for g, sign in zip(c.geom, (-1., 1.)):
            body = m.geom_bodyid[g]
            if not body:
                continue
            j = m.body_dofadr[body]
            support[j] = np.array([sign, 0., 0.])
            support[j+1] = np.array([0., sign, 0.])
            if m.body_dofnum[body] == 3:
                support[j+2] = sign*np.cross([0., 0., 1.], c.pos-d.xpos[body])
        for slot in range(4):
            r = 4*i+slot
            u = frame[0]+(-1)**slot*c.friction[slot//2]*frame[slot//2+1]
            start = d.efc_J_rowadr[r]
            s = slice(start, start+d.efc_J_rownnz[r])
            require(d.efc_id[r] == i and np.array_equal(d.efc_J_colind[s], sorted(support)), "DOF support")
            for k, velocity in support.items():
                rows[r, k] = u @ velocity
            np.testing.assert_allclose(d.efc_J[s], rows[r, d.efc_J_colind[s]], rtol=0, atol=1.e-12)
    # Row-distinct synthetic loads reveal mispaired contacts without a solver call.
    f = np.arange(1, d.nefc+1, dtype=float)
    ref = np.zeros(m.nv)
    mj.mj_mulJacTVec(m, d, ref, f)
    p = d.contact.pos
    g = d.contact.geom
    order = np.lexsort((d.contact.dist, p[:, 2], p[:, 1], p[:, 0], g[:, 1], g[:, 0]))
    idx = (order[:, None]*4+np.arange(4)).ravel()
    error = float(np.max(np.abs(rows[idx].T @ f[idx]-ref)))
    require(error < 1.e-10 and not np.allclose(rows[idx].T @ f, ref), "J transpose test")
    return dict(contacts=d.ncon, rows=d.nefc, nnz=d.nJ, max_abs_jtf_error=error)


def self_test():
    """Exercise the CPU geometry, rejection checks and randomized leaf storage order."""
    import mujoco as mj
    m = native_model()
    model = guard_model(m)
    for arr, idx, bad in ((m.geom_condim, 6, 1), (m.jnt_limited, 0, 1),
                          (m.dof_frictionloss, 0, .1), (m.geom_size, (4, 0), .15)):
        previous = arr[idx].copy()
        arr[idx] = bad
        with np.testing.assert_raises(ValueError):
            guard_model(m)
        arr[idx] = previous
    # Twenty mutually intersecting spheres produce C(20, 2) = 190 pairs.
    # Add three isolated contacts, one at a time. Avoid exactly coincident centers.
    d = mj.MjData(m)
    d.qpos[:4] = [.5, 1., 2.5, 1.]
    q = d.qpos[4:].reshape(32, 3)
    q[:20, 0] = 1.+np.arange(20)*.00005
    q[:20, 1] = .9
    q[20:, 0] = .75+np.arange(12)*.12
    q[20:, 1] = 1.6
    boundaries = []
    for i in range(4):
        if i:
            q[19+2*i, 0] = q[18+2*i, 0]+.066
        mj.mj_fwdPosition(m, d)
        require((d.ncon, d.nefc, d.nJ) == (190+i, (190+i)*4, (190+i)*24)
                and not np.any(d.warning.number), "unexpected CPU stress fixture")
        require(np.array_equal(d.contact.efc_address, np.arange(0, d.nefc, 4))
                and np.array_equal(d.efc_id, np.repeat(np.arange(d.ncon), 4))
                and np.all(d.efc_J_rownnz == 6), "CPU contact blocks")
        # Two worlds isolate the per-world row limit from the global contact limit.
        flags = int(d.nefc > NJ)
        snap = check_peaks([d.ncon, d.nefc, flags], [flags, 0], [8 if i >= 2 else 0]*2)
        require(snap["capacity_clear"] == (i < 2), "row capacity boundary")
        boundaries.append(dict(cpu_contacts=d.ncon, cpu_nefc=d.nefc, cpu_nJ=d.nJ,
                               would_pass_peak_gate=snap["capacity_clear"]))
    require(not check_peaks([384, 300, 0], [0, 0], [8, 8])["capacity_clear"], "batch full")
    require(check_peaks([150, 400, IGNORED], [IGNORED, 0], [0, 0])["capacity_clear"],
            "iteration bits are not capacity errors")
    require(not check_peaks([100, 4, 2], [2, 0], [8, 0])["capacity_clear"], "per-world flag")
    require(not check_peaks([100, 4, 2], [0, 0], [0, 0])["capacity_clear"], "peak-only flag")
    with np.testing.assert_raises(ValueError):
        check_peaks([50, 768, 0], [0, 0], [0, 0])
    with np.testing.assert_raises(ValueError):
        batches(["bad"], [[8]], [[1]], 1)
    a = np.array([[0, 0], [1, 2], [2, 1]])
    b = np.array([[0, 3], [1, 2], [2, 1], [3, 0], [2, 1], [1, 0], [0, 2], [0, 0], [1, 1], [2, 2]])
    idx = run_order(a, b, 2)
    h = np.zeros((2, 10), int)
    h[0, 5] = h[1, 7] = 8
    v = h[np.arange(2), idx]
    require(np.flatnonzero(v.any(axis=1)).tolist() == [4] and v[4].sum() == 16,
            "same GPU batch reconstructed from different logical leaves")
    b[1, 0] = b[0, 0]
    with np.testing.assert_raises(ValueError):
        run_order(a, b, 2)
    # Check the compact format, a single world carrying bit 8, separate non-settling
    # worlds (bit 16), and digest mismatch. All operations stay in memory.
    h = np.zeros(1536, dtype=np.int32)
    h[11:13] = [8, 4]
    mock = {"gold/fixed": dict(health=h, valid=h == 0)}
    data = compact("fixed-gold", mock, {"gold/fixed":"0"*64}, False)
    decoded = recount(data)
    require(not decoded["capacity_clear"] and decoded["health8"] == 1 and
            decoded["other_health"] == 1, "compact negative control")
    with np.testing.assert_raises(ValueError):
        recount(data, "0"*64)
    for key, n in (("play/fixed", 2304), ("swap/match", 960)):
        r = np.arange(n)
        h = np.zeros((n, 10), dtype=np.int32)
        h[13, 9] = 16
        p = np.where(h == 0, .5, -1.)
        logical = np.broadcast_to(np.arange(10), (n, 10))
        common = dict(health=h, points=p, side=r % 2, settled=np.where(h == 16, 0, 24005))
        if n == 2304:
            z = dict(common, board=35100000+r//2 % 96, role=r//192, index=logical,
                     allocation=np.tile(a, (1, n//2)), unsettled_speed=np.array([.5]),
                     sub=np.tile(np.arange(10).reshape(10, 1) % 3, (1, n)))
            z["sub"][:4] = np.arange(4)[:, None]
        else:
            z = dict(common, board=37100000+r//2, scenario=logical, allocation=logical.T[::-1])
        rows = count(key, z)
        require(len(rows) == 10 and sum(u["other_health"] for u in rows) == 1
                and not any(u["health8"] for u in rows), "noncapacity invalid")
        require(settling(key, z)["leaves"] == 1, "settlement evidence")
        z["settled"][13, 9] = 24005
        with np.testing.assert_raises(ValueError):
            settling(key, z)
    return dict(self_test="passed", source="CPU only, synthetic contacts and deep overlaps",
                local_model=model, boundaries=boundaries, mixed=mixed_contact_reference(m))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scope", choices=SCOPES)
    parser.add_argument("--records-only", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--self-test", action="store_true", help="CPU negative controls only, no archive audit")
    group.add_argument("--pack", type=Path, help="Write a new compact .npz after checking all requested files")
    group.add_argument("--recount", type=Path, help="Recompute from a compact .npz with only NumPy")
    parser.add_argument("--sha256", help="Expected compact file digest for --recount")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if (args.recount or args.self_test) and (args.scope or args.records_only):
        parser.error("--scope and --records-only apply only to source archives")
    if args.sha256 and not args.recount:
        parser.error("--sha256 requires --recount")
    try:
        if args.self_test:
            result = self_test()
        elif args.recount:
            result = recount(args.recount.read_bytes(), args.sha256)
        else:
            result = audit(args.scope or "all", args.records_only, args.pack)
    except (OSError, ValueError, KeyError, ImportError, TypeError, EOFError, zipfile.BadZipFile) as exc:
        print(json.dumps(dict(error=str(exc), capacity_clear=False)), file=sys.stderr)
        return 2
    if args.json or args.self_test:
        print(json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False))
    else:
        print("Local source and CPU model", "checked" if result["local_model"] else "not checked")
        print("Batch                       worlds   health&8   other   nacon<=   nefc<=")
        for row in result["batches"]:
            print("{batch:27} {n:6} {health8:10} {other_health:7} {nacon_ceiling!s:9} {nefc_ceiling!s}"
                  .format(**row))
        print(result["interpretation"])
        print("Files", result["completed"], "/", result["expected"], "terminal worlds",
              result["terminal_worlds"], "capacity_clear", result["capacity_clear"])
        print("Health bits", result["health_bits"])
        if result["unsettled"]:
            print("Unsettled", result["unsettled"])
        if "pack_sha256" in result:
            print("Compact SHA256", result["pack_sha256"])
        for name, error in result["missing_or_invalid"].items():
            print(name, error, file=sys.stderr)
    if args.self_test:
        return 0
    if result["missing_or_invalid"]:
        return 2
    return 0 if result["capacity_clear"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
