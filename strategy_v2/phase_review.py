"""Holdout for a preselected phase-specific policy, sharing identical period results."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from strategy_v2.paired_review import (
    MODELS, RESULTS, ROOT, FIELDS, MatchRunner, aggregate, layout_bootstrap_diff, protocol, save,
)

SEED, LAYOUTS = 8716000, 24
ARMS = ("ppo_camera", "br2_lidar")
PLANS = {"ppo": (0, 0), "br2": (1, 1), "split": (1, 0)}
OPPONENTS = {"buzzer": "v2_stage_buzzer", "br3": "nn:" + str(MODELS["br3"])}


def play(runner, arm, opponent):
    model, sensor = arm.split("_")
    spec = "nn:" + str(MODELS[model])
    seeds = [s for s in range(SEED, SEED + LAYOUTS) for _ in range(2)]
    pairs = [(spec, opponent), (opponent, spec)] * LAYOUTS
    lidar = sensor == "lidar"
    sensors = [(lidar, True), (True, lidar)] * LAYOUTS
    reg = runner.play_matches(seeds, pairs, lidar_opponent=sensors, diagnostics=True)
    raw = {k: reg[k].tolist() for k in (*FIELDS, "gold_probe_winner", "gold_probe_valid", "gold_probe_time")}
    # The runner leaves the arena at the end of the independent gold probe.
    assert runner.arena.golden
    raw["probe_contacts"] = runner.arena.foul_counts.numpy().tolist()
    return raw


def join_periods(reg, gold):
    """Only invoke the reset gold policy on a valid regulation tie."""
    tie = reg["valid"].bool() & (reg["winner"] < 0)
    valid = reg["valid"].bool() & (~tie | gold["gold_probe_valid"].bool())
    final = torch.where(tie, gold["gold_probe_winner"], reg["winner"])
    return dict(winner=reg["winner"], final_valid=valid,
                final_winner=final.masked_fill(~valid, -1), did_gold=tie)


def summarize(out):
    data = []
    side = torch.arange(LAYOUTS * 2, device="cuda") % 2
    for arm in ARMS:
        rows = [json.loads((out / f"{arm}_{opp}.json").read_text("utf8")) for opp in OPPONENTS]
        batch = {k: torch.tensor([row[k] for row in rows], device="cuda") for k in rows[0]}
        check = join_periods(batch, batch)
        for k in ("final_valid", "final_winner", "did_gold"):
            if not torch.equal(check[k], batch[k]):
                raise ValueError(f"Stored {k} differs from phase reconstruction")
        data.append(batch)
    stats, grids = {}, {}
    for name, (r, g) in PLANS.items():
        raw = join_periods(data[r], data[g])
        valid = raw["final_valid"]
        winner = raw["final_winner"]
        pts = (1. + (winner == side).float() - (winner == 1-side).float()) / 2
        pts = pts.masked_fill(~valid, torch.nan)
        grids[name] = pts.view(len(OPPONENTS), LAYOUTS, 2).transpose(0, 1).flatten(1)
        d = stats[name] = aggregate(raw, side)
        d["points_pct"] = round(100 * float(pts.nanmean()), 2)
        d["vs"] = {opp: aggregate({k: v[i] for k, v in raw.items()}, side) for i, opp in enumerate(OPPONENTS)}
        index = torch.arange(len(side), device="cuda")
        for tag, flags, mask in (
            ("reg", data[r]["foul_counts"], valid),
            ("gold", data[g]["probe_contacts"], valid & raw["did_gold"]),
        ):
            total = flags[:, index, side][mask]
            d[tag + "_contact_flags"] = total.sum(0).tolist()
            d[tag + "_games_with_contact_flags"] = int((total.sum(-1) > 0).sum())
    stats["split_minus"] = {a: layout_bootstrap_diff(grids["split"], grids[a]) for a in ("ppo", "br2")}
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "phase_review")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    setup = protocol()
    setup.update(first_seed=SEED, layouts=LAYOUTS, opponents=list(OPPONENTS), models=ARMS, plans=PLANS,
                 sensors="Opponent always has lidar. Candidate sensor follows the policy in each period.",
                 order="One arm per file. Red then white. Each phase resets both controllers.",
                 primary="BR2 lidar then PPO camera versus each fixed strategy. Share exact component games.")
    setup["sha256"][Path(__file__).relative_to(ROOT.parent).as_posix()] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if manifest.exists() and json.loads(manifest.read_text("utf8")) != json.loads(json.dumps(setup)):
        raise RuntimeError("Sources or models differ. Use a fresh --out directory.")
    save(manifest, setup)
    runner = None
    for opp, spec in OPPONENTS.items():
        for arm in ARMS:
            path = out / f"{arm}_{opp}.json"
            if not path.exists():
                if runner is None:
                    runner = MatchRunner(2 * LAYOUTS, shared_localization=True)
                save(path, play(runner, arm, spec))
                print(path.name, flush=True)
    save(out / "summary.json", summarize(out))


if __name__ == "__main__":
    main()
