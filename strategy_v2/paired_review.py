"""Fixed-checkpoint, shared-localization sensor comparison on previously unused layouts."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import torch

from strategy_v2.benchmark_v2 import layout_bootstrap_diff
from strategy_v2.match_runner import MatchRunner
from strategy_v2.opponent_model import ARCHETYPES


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BUNDLE = RESULTS / "psro_league" / "bpr_bundle.json"
MODELS = {
    "ppo": RESULTS / "ppo_generalist" / "policy_best.pt",
    "br2": BUNDLE.parent / "br_round_2" / "policy_best.pt",
    "br3": BUNDLE.parent / "br_round_3" / "policy_best.pt",
    "bpr": BUNDLE,
}
OPPONENTS = ("legacy_switch_gate_race", "v2_stage_buzzer", "v2_shadow_defender")
SEED = 8642000
LAYOUTS = 12
SENSORS = ("camera", "lidar")
FIELDS = ("score", "winner", "valid", "health", "final_winner", "final_valid",
          "did_gold", "gold_winner", "gold_time_tiebreak", "gold_health", "foul_counts")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def protocol():
    files = [ROOT / name for name in (
        "arena_v2.py", "match_runner.py", "opponent_model.py", "belief.py", "skills.py",
        "obs_builder.py", "legacy_adapter.py", "policy_net.py", "hysteresis_switcher.py",
        "paired_review.py", "benchmark_v2.py",
    )]
    files.extend(sorted((ROOT / "portable").glob("*.py")))
    files.extend([*MODELS.values(), BUNDLE.parent / "br_round_1" / "policy_best.pt"])
    files.extend(ROOT.parent / "win_lab" / name for name in (
        "device_arena.py", "warp_match.py", "device_policy.py", "device_mixtures.py",
        "results/device_campaign/best_adaptive.json",
    ))
    return dict(
        first_seed=SEED, layouts=LAYOUTS, gold_offset=800000, opponents=OPPONENTS,
        models=list(MODELS), sensors=SENSORS, shared_localization=True, device=torch.cuda.get_device_name(),
        order="Each file holds two models, each in layout order with red then white.",
        primary="lidar minus camera paired final points, first averaging equally over valid game pairs",
        sha256={p.relative_to(ROOT.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    )


def play(runner, names, opponent, lidar):
    seeds, pairs = [], []
    for name in names:
        spec = ("bpr:" if name == "bpr" else "nn:") + str(MODELS[name])
        for seed in range(SEED, SEED + LAYOUTS):
            pairs.extend([(spec, opponent), (opponent, spec)])
            seeds.extend([seed, seed])
    result = runner.play_matches(seeds, pairs, lidar_opponent=lidar)
    batch = {key: result[key].tolist() for key in FIELDS}
    if "portfolio" in result:
        batch["portfolio"] = result["portfolio"][str(BUNDLE)]
    return batch


def aggregate(raw, side):
    valid = raw["final_valid"].bool()
    winner = raw["final_winner"]
    reg = raw["winner"]
    gold = raw["did_gold"].bool()
    wins, losses = winner == side, winner == (1 - side)
    stats = {
        "scheduled": valid.numel(), "valid": valid.sum(), "wins": (valid & wins).sum(),
        "losses": (valid & losses).sum(), "pending": (valid & (winner < 0)).sum(),
        "reg_wins": (valid & (reg == side)).sum(), "reg_losses": (valid & (reg == 1 - side)).sum(),
        "gold_games": (valid & gold).sum(), "gold_wins": (valid & gold & wins).sum(),
    }
    return {k: int(v) for k, v in stats.items()}


def summarize(out):
    results = {}
    grids = {}
    for sensor in SENSORS:
        arm = {}
        for index, name in enumerate(MODELS):
            part = slice((index % 2) * 2 * LAYOUTS, (index % 2 + 1) * 2 * LAYOUTS)
            files = [json.loads((out / f"{sensor}_{opp}_{index // 2}.json").read_text("utf8"))
                     for opp in OPPONENTS]
            raw = {k: torch.tensor([f[k][part] for f in files], device="cuda")
                   for k in ("winner", "final_winner", "final_valid", "did_gold")}
            side = torch.arange(2 * LAYOUTS, device="cuda") % 2
            pts = (1.0 + (raw["final_winner"] == side).float()
                   - (raw["final_winner"] == 1 - side).float()) / 2
            pts = pts.masked_fill(~raw["final_valid"].bool(), torch.nan)
            grids[sensor, name] = pts.reshape(len(OPPONENTS), LAYOUTS, 2).transpose(0, 1).flatten(1)
            arm[name] = {"all": aggregate(raw, side)}
            for i, opponent in enumerate(OPPONENTS):
                detail = aggregate({k: v[i] for k, v in raw.items()}, side)
                if name == "bpr":
                    portfolio = files[i]["portfolio"]
                    valid = raw["final_valid"][i].bool()
                    for key in ("member_ticks", "exploit_ticks", "member_changes"):
                        detail[key] = torch.tensor(portfolio[key], device="cuda")[valid].sum(0).tolist()
                arm[name][opponent] = detail
        results[sensor] = arm
    results["lidar_minus_camera"] = {
        name: layout_bootstrap_diff(grids["lidar", name], grids["camera", name]) for name in MODELS
    }
    for sensor in SENSORS:
        results[sensor + "_minus_ppo"] = {}
        for name in ("br2", "br3", "bpr"):
            results[sensor + "_minus_ppo"][name] = {
                key: layout_bootstrap_diff(grids[sensor, name][:, cols], grids[sensor, "ppo"][:, cols])
                for key, cols in [("all", slice(None)), *[(o, slice(2*i, 2*i+2)) for i, o in enumerate(OPPONENTS)]]
            }
    results["archetypes"] = ARCHETYPES
    results["members"] = json.loads(BUNDLE.read_text("utf8"))["portfolio_names"]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "paired_review")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    setup = protocol()
    if manifest.exists() and json.loads(manifest.read_text("utf8")) != json.loads(json.dumps(setup)):
        raise RuntimeError("Different sources or model checkpoint. Use a new output directory.")
    save(manifest, setup)
    runner = None
    for opponent in OPPONENTS:
        for pair in range(2):
            names = list(MODELS)[2*pair:2*pair+2]
            for sensor in SENSORS:
                path = out / f"{sensor}_{opponent}_{pair}.json"
                if path.exists():
                    continue
                if runner is None:
                    runner = MatchRunner(4 * LAYOUTS, shared_localization=True)
                t0 = monotonic()
                save(path, play(runner, names, opponent, sensor == "lidar"))
                print(path.name, round(monotonic() - t0, 1), "s", flush=True)
    save(out / "summary.json", summarize(out))


if __name__ == "__main__":
    main()
