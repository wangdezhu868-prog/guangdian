"""Paired unilateral tracker ablation on new layouts, with independent gold probes."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from strategy_v2.paired_review import (
    MODELS, RESULTS, ROOT, FIELDS, MatchRunner, aggregate, layout_bootstrap_diff, protocol, save,
)

LAYOUTS, SEED = 24, 8673000
OPPONENTS = ("v2_stage_buzzer", "v2_shadow_defender")
ARMS = ("ppo_camera", "ppo_lidar", "br2_camera", "br2_lidar")
KEYS = (*FIELDS, "peak", "peak_final_15s", "at_horn",
        "gold_probe_winner", "gold_probe_valid", "gold_probe_time")


def play(runner, arm, opponent):
    model, sensor = arm.split("_")
    spec = "nn:" + str(MODELS[model])
    seeds = [s for s in range(SEED, SEED + LAYOUTS) for _ in range(2)]
    pairs = [(spec, opponent), (opponent, spec)] * LAYOUTS
    lidar = sensor == "lidar"
    sensors = [(lidar, True), (True, lidar)] * LAYOUTS
    result = runner.play_matches(seeds, pairs, lidar_opponent=sensors, diagnostics=True)
    return {key: result[key].tolist() for key in KEYS}


def summarize(out):
    stats, grids = {}, {}
    for arm in ARMS:
        files = [json.loads((out / f"{arm}_{opp}.json").read_text("utf8")) for opp in OPPONENTS]
        r = {k: torch.tensor([f[k] for f in files], device="cuda") for k in KEYS}
        side = torch.arange(2 * LAYOUTS, device="cuda") % 2
        valid = r["final_valid"].bool()
        zero = valid & (r["score"] == 0).all(-1)
        d = stats[arm] = aggregate(r, side)
        d["vs"] = {opp: aggregate({k: v[i] for k, v in r.items()}, side) for i, opp in enumerate(OPPONENTS)}
        d["zero_zero"] = int(zero.sum())
        for k in ("peak", "peak_final_15s", "at_horn"):
            d["zero_with_" + k] = int((zero & (r[k] > 0).any(-1)).sum())
        d["own_contact_flags"] = r["foul_counts"][:, torch.arange(len(side), device="cuda"), side][valid].sum(0).tolist()
        for tag, winner, good in (("match", r["final_winner"], valid),
                                  ("gold_probe", r["gold_probe_winner"], r["gold_probe_valid"].bool())):
            pts = (1. + (winner == side).float() - (winner == 1-side).float()) / 2
            pts = pts.masked_fill(~good, torch.nan)
            grids[arm, tag] = pts.view(len(OPPONENTS), LAYOUTS, 2).transpose(0, 1).flatten(1)
            d[tag] = dict(valid=int(good.sum()), wins=int((pts == 1.).sum()),
                          pending=int((pts == .5).sum()), points_pct=round(float(pts.nanmean())*100, 2))
    stats["differences_pp"] = {
        a + "_minus_" + b: {
            tag: layout_bootstrap_diff(grids[a, tag], grids[b, tag]) for tag in ("match", "gold_probe")
        } for a, b in [("ppo_lidar", "ppo_camera"), ("br2_lidar", "br2_camera"),
                       ("br2_camera", "ppo_camera"), ("br2_lidar", "ppo_lidar"),
                       ("br2_lidar", "ppo_camera")]
    }
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "controlled_review")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    setup = protocol()
    setup.update(first_seed=SEED, layouts=LAYOUTS, opponents=OPPONENTS, models=list(ARMS),
                 sensors="Only the candidate changes. Both rule opponents use lidar in every game.",
                 order="One arm per file. Each layout has candidate as red then white.",
                 primary="Within-model paired final point delta. All-layout gold probes are secondary.")
    setup["sha256"][Path(__file__).relative_to(ROOT.parent).as_posix()] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if manifest.exists() and json.loads(manifest.read_text("utf8")) != json.loads(json.dumps(setup)):
        raise RuntimeError("Source or model changed. Use a fresh --out directory.")
    save(manifest, setup)
    runner = None
    for opponent in OPPONENTS:
        for arm in ARMS:
            path = out / f"{arm}_{opponent}.json"
            if path.exists():
                continue
            if runner is None:
                runner = MatchRunner(2 * LAYOUTS, shared_localization=True)
            save(path, play(runner, arm, opponent))
            print(path.name, flush=True)
    save(out / "summary.json", summarize(out))


if __name__ == "__main__":
    main()
