"""Replay archived requests and probe the existing M294 model. No motor I/O or training.

From the project root: python -B -m hardware_v3.upgrade_review
Requires the project MuJoCo environment, G19 PPO holdout and whole294 archives.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from hardware_v3.contact_fit.width import MU, drive, width_mjcf
from hardware_v3.electronics.chassis_link import body_velocity

ROOT = Path(__file__).resolve().parents[1]
G = 9.81


def count_whole():
    """The saved selectors index different action columns on different starts."""
    counts = {}
    for domain in ("standard", "random"):
        root = ROOT / "strategy_v2/results/whole294" / domain
        with np.load(root / "outcomes.npz") as a, np.load(root / "policies.npz") as p:
            i = np.arange(len(a["role"]))
            valid = (a["role"] < 8) & a["valid"][i, p["read"]] & a["valid"][i, p["whole"]]
            for name in ("read", "whole"):
                key = i[valid], p[name][valid]
                record = counts.setdefault(name, {})
                for metric in ("win", "draw", "alert", "match_alert"):
                    record[metric] = record.get(metric, 0) + int(a[metric][key].sum())
                record["pairs"] = record.get("pairs", 0) + int(valid.sum())
                zero = (a["score"][key] == 0).all(axis=1)
                record["zero_zero"] = record.get("zero_zero", 0) + int(zero.sum())
    return counts


def command_audit(domain):
    path = ROOT / "strategy_v2/results/g19/test" / domain / "ppo.npz"
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != meta["raw"] or meta["train"] or meta["key"] != "ppo" or meta["tag"] != domain:
        raise ValueError("Wrong archive or input hash")
    with np.load(path, allow_pickle=False) as z:
        # stable294_gold_gpu.Trace.after writes own side first for either colour.
        valid = z["valid"].astype(bool)
        active = z["active"] & valid[:, None]
        raw = z["cmd"][:, :, 0, :].astype(float)
        params = z["params"].astype(float)
        layouts = np.unique(z["board"][valid]).size
    if valid.sum() != meta["valid"] or not np.isfinite(raw[active]).all():
        raise ValueError("Invalid holdout")
    game, tick = np.nonzero(active & (np.linalg.norm(raw, axis=2) > 1e-6))
    req = raw[game, tick]
    # ArenaV2's instantaneous limit, before any one-tick delay or plant response.
    sim = req.copy()
    limit = params[game, 1]
    lateral = limit * params[game, 2]
    sim[:, 1] = np.clip(req[:, 1], -lateral, lateral)
    sim_speed = np.minimum(limit, np.linalg.norm(sim, axis=1))
    stats = {}
    for budget in (.30, .65):
        # Aligned chassis, zero yaw correction, before UART rounding. Preserve interlocks.
        speeds = np.array([math.hypot(*body_velocity(x, y, 0., 0., budget)[:2]) for x, y in req])
        ratio = speeds / sim_speed
        slower = ratio < .90
        opening = tick < 20
        stats[str(budget)] = {
            "ratio_median": round(float(np.median(ratio)), 5),
            "slower_by_over_10pct": int(slower.sum()),
            "slower_share": round(float(slower.mean()), 5),
            "starts_with_slow_tick": int(np.unique(game[slower]).size),
            "opening_3s_moving_ticks": int(opening.sum()),
            "opening_3s_slower": int(slower[opening].sum()),
            "opening_3s_median_ratio": round(float(np.median(ratio[opening])), 5),
        }
    return dict(sha256=digest, starts=int(valid.sum()), layouts=int(layouts),
                active_ticks=int(active.sum()), moving_ticks=len(game), limits_m_s=stats)


def push(model, count, offset_mm, speed, perturb=None):
    """Push on a straight line, then command zero with normal braking, not referee freeze."""
    d = mj.MjData(model)
    d.qpos[:4] = [.40, 1., 2.8, .2]
    q = d.qpos[4:].reshape(32, 3)
    for i in range(32):
        q[i, :2] = (2.1 + .09*(i % 8), .50 + .30*(i // 8))
    for i in range(count):
        col = (i % 5 - 2) if count > 1 else 0
        q[i, :2] = (.581 + .069*(i // 5), 1. + .071*col + .001*offset_mm)
    if perturb is not None:
        q[:count, :2] += perturb
    start = q.copy()
    mj.mj_forward(model, d)
    assert d.ncon == 0 and model.opt.timestep == .005 and MU == .32
    for _ in range(300):
        drive(model, d, speed)
        mj.mj_step(model, d)
    x0, v0 = d.qpos[0], d.qvel[0]
    at_brake = q[:count, 0].copy()
    gap = []
    for _ in range(200):
        drive(model, d, 0.)
        mj.mj_step(model, d)
        gap.append(q[0, 0] - d.qpos[0] - .147 - .0335)
    assert np.max(np.abs(q[count:] - start[count:])) < 1e-8
    assert np.isfinite(q).all() and np.max(np.abs(d.qvel[:4])) < 1e-3
    assert np.abs(d.qvel[4:].reshape(32, 3)[:, :2]).max() < 1e-3
    summary = dict(pieces=count, offset_mm=offset_mm, request_m_s=speed,
                   car_at_brake_mm_s=round(float(v0)*1000, 2),
                   car_post_brake_mm=round(float(d.qpos[0]-x0)*1000, 2),
                   advanced_200mm=int(np.sum(q[:count, 0]-start[:count, 0] >= .2)))
    if count == 1:
        summary.update(piece_post_brake_mm=round(float(q[0, 0]-at_brake[0])*1000, 2),
                       largest_positive_gap_mm=round(1000*max(0., max(gap)), 3))
    return summary


def paired_pushes(model):
    # Move the *same* cluster laterally. Only a sensitivity check, not a random match.
    seed = 294
    rng = np.random.default_rng(seed)
    offsets = [0, -15, 15, -30, 30]
    rows = []
    for _ in range(16):
        perturb = rng.uniform(-1., 1., (20, 2)) * [.0004, .002]
        rows.append([push(model, 20, off, .648, perturb)["advanced_200mm"] for off in offsets])
    return dict(seed=seed, jitter_mm=[.4, 2.], offsets_mm=offsets,
                advanced_200mm=rows, mean_per_offset=np.mean(rows, axis=0).tolist())


def slide(mu_low, mu_high):
    # Distance measured from disk centre at separation to the entry line, in metres.
    # No line thickness, no collision, straight axial path. Endpoints excluded.
    r, far = .0335, .400 - .0335
    def bounds(d):
        low = math.sqrt(2*G*mu_high*(d+r))
        high = math.sqrt(2*G*mu_low*(d+far))
        return dict(d_mm=round(d*1000), lower_m_s=round(low, 5),
                    upper_m_s=round(high, 5), overlap=low < high)
    return dict(mu=[mu_low, mu_high],
                strict_d_max_mm=round(1000*(mu_low*far-mu_high*r)/(mu_high-mu_low), 3),
                windows=[bounds(d) for d in (.20, .30, .40, .50, 1.10)])


def review():
    m = mj.MjModel.from_xml_string(width_mjcf("box294"))
    assert np.isclose(m.geom("red_plate").size[0], .147) and m.body_mass[1] == 1.8
    probes = [push(m, 1, 0, v) for v in (.298, .648)]
    probes += [push(m, n, offset, .648) for n in (5, 15, 20) for offset in (0, 15, 30)]
    return dict(scope="offline only, no hardware, no new match outcomes predicted",
                archived_whole294=count_whole(),
                commands={k: command_audit(k) for k in ("fixed", "noise")},
                normal_braking=dict(mujoco=mj.__version__, mu=MU, disk_g=30, chassis_kg=1.8,
                                    drive_s=1.5, brake_s=1., probes=probes,
                                    paired_20_piece=paired_pushes(m)),
                free_slide=[slide(.23, .38), slide(.24, .40)])


if __name__ == "__main__":
    payload = json.dumps(review(), ensure_ascii=False, indent=2, allow_nan=False)
    if len(sys.argv) == 2:
        with Path(sys.argv[1]).open("x", encoding="utf8") as f:
            f.write(payload + "\n")
    else:
        print(payload)
