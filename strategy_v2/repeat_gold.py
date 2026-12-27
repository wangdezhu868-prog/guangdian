"""Repeat the same 48 gold trials twice to estimate simulation repeatability."""
import argparse
import hashlib
from pathlib import Path

import torch

from strategy_v2.controlled_review import LAYOUTS, SEED, MODELS, OPPONENTS, RESULTS, MatchRunner, save
from strategy_v2.paired_review import protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "gold_repeat.json")
    out = parser.parse_args().out
    if out.exists():
        parser.error("Choose a fresh path for --out")
    out.parent.mkdir(parents=True, exist_ok=True)
    runner = MatchRunner(2 * LAYOUTS, shared_localization=True)
    model, opponent = "nn:" + str(MODELS["ppo"]), OPPONENTS[0]
    seeds = [s + 800000 for s in range(SEED, SEED + LAYOUTS) for _ in range(2)]
    pairs = [(model, opponent), (opponent, model)] * LAYOUTS
    flags = [(False, True), (True, False)] * LAYOUTS
    data = []
    for _ in range(2):
        r = runner._run_period(seeds, pairs, golden=True, lidar_opponent=flags, dr_seed=10007)
        data.append({k: r[k].tolist() for k in ("winner", "valid", "gold_time", "health")})
    def stack(key):
        return torch.tensor([d[key] for d in data], device="cuda")
    ok = stack("valid").bool().all(0)
    winner, time = stack("winner"), stack("gold_time")
    info = protocol()
    digests = info["sha256"]
    for name in ("controlled_review.py", "repeat_gold.py"):
        digests["strategy_v2/" + name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    result = dict(device=info["device"], sha256=digests, seeds=seeds, candidate="ppo_camera",
                  opponent=opponent, opponent_lidar=True, shared_localization=True,
                  candidate_color="red then white", trials=data, common=int(ok.sum()),
                  winner_changes=int(((winner[0] != winner[1]) & ok).sum()),
                  time_changes=int(((time[0] != time[1]) & ok).sum()))
    save(out, result)
    print(result["common"], result["winner_changes"], result["time_changes"])


if __name__ == "__main__":
    main()
