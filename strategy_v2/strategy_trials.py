"""Paired CUDA trial data, each period starts with empty memory and a fresh board."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import torch
import warp as wp

from strategy_v2.closing import ClosingSkills, PROFILES
from strategy_v2.arena_v2 import DomainRandomizationConfig
from strategy_v2.paired_review import RESULTS, MODELS, ROOT, MatchRunner, protocol, save

NEXT = RESULTS / "strategy_next"
TRAINED = NEXT / "gold_train" / "policy_final.pt"
RIVALS = {"buzzer": "v2_stage_buzzer", "br3": "nn:" + str(MODELS["br3"]),
          "shadow": "v2_shadow_defender", "raid": "v2_exile_raider",
          "ppo": "nn:" + str(MODELS["ppo"]), "legacy": "legacy_switch_gate_race",
          "br2": "nn:" + str(MODELS["br2"]),
          "mirror": "nn:" + str(MODELS["br2"]), "defender": "nn:" + str(MODELS["br2"])}
GOLD = {"ppo": "nn:" + str(MODELS["ppo"]), "fine": "nn:" + str(TRAINED),
        "rule": "v2_hysteresis", "br2": "nn:" + str(MODELS["br2"])}


def margins(arena):
    """Sensitivity only, never sent to the controller or used for official winners."""
    q = wp.to_torch(arena.settled_q)[:, 4:].reshape(arena.n, 32, 3)
    x, y = q[:, :, 0], q[:, :, 1]
    team = wp.to_torch(arena._colors)
    values = wp.to_torch(arena._values)
    output = {}
    for mm in (0, 5, 10):
        d = mm / 1000
        band = (y > .7335 + d) & (y < 1.2665 - d)
        red = (team == 1) & (x > .0335 + d) & (x < .3665 - d)
        white = (team == 2) & (x > 2.6335 + d) & (x < 2.9665 - d)
        output[f"margin{mm}"] = torch.stack([(values * band * g).sum(-1) for g in (red, white)], 1)
    return output


def trial(runner, arms, opponents, start, count, golden, dr):
    pairs, seeds, sensors, modes = [], [], [], []
    for arm in arms:
        candidate = GOLD[arm] if golden else "nn:" + str(MODELS["br2"])
        profile = "base" if golden else arm
        for opp in opponents:
            rival = RIVALS[opp]
            opponent_profile = {"mirror": "guard", "defender": "bank8"}.get(opp, "base")
            for seed in range(start, start + count):
                pairs.extend([(candidate, rival), (rival, candidate)])
                seeds.extend([seed + 800000 * int(golden)] * 2)
                sensors.extend([(not golden, True), (True, not golden)])
                modes.extend([(profile, opponent_profile), (opponent_profile, profile)])
    runner.skills.configure(modes)
    raw = runner._run_period(seeds, pairs, golden=golden, lidar_opponent=sensors,
                             dr_config=DomainRandomizationConfig() if dr else None,
                             dr_seed=3843 + 10007 * int(golden), diagnostics=True)
    keys = ["score", "winner", "valid", "health", "foul_counts", "gold_time", "skill_usage"]
    if not golden:
        keys.extend(["peak", "peak_final_15s", "at_horn"])
    data = {k: raw[k].tolist() for k in keys}
    if not golden:
        data["state"] = runner.skills.state.numpy().tolist()
        with torch.cuda.stream(wp.stream_to_torch(wp.get_stream(runner.dev))):
            scores = margins(runner.arena)
            valid = torch.as_tensor(raw["valid"], device=runner.device).bool()
            if not torch.equal(scores.pop("margin0")[valid], torch.as_tensor(raw["score"], device=runner.device)[valid]):
                raise ValueError("Board does not reproduce referee score")
            for key, values in scores.items():
                data[key] = values.tolist()
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--opponents", nargs="+", choices=tuple(RIVALS), default=["buzzer", "br3"])
    p.add_argument("--layouts", type=int, default=8)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--batch", type=int, default=0, help="number of arms in each CUDA batch")
    p.add_argument("--gold", action="store_true")
    p.add_argument("--dr", action="store_true")
    a = p.parse_args()
    options = GOLD if a.gold else PROFILES
    if (set(a.arms) - options.keys() or len(a.arms) != len(set(a.arms))
            or len(a.opponents) != len(set(a.opponents)) or a.layouts <= 0):
        p.error("Invalid or duplicate arms, opponents or layout count")
    batch = a.batch or len(a.arms)
    if batch < 1 or len(a.arms) % batch:
        p.error("Batch must divide number of arms")
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = a.out / "manifest.json"
    setup = protocol()
    setup.update(first_seed=a.seed, layouts=a.layouts, models=a.arms, opponents=a.opponents,
                 batch=batch, golden=a.gold, dr=a.dr, sensors="Candidate camera in gold, lidar otherwise. Opponent lidar.",
                 primary="Matched red/white games per layout, phases evaluated separately",
                 order="File per arm, opponent then layout then candidate red, white. Gold seed +800000.")
    sources = [Path(__file__), ROOT / "closing.py"]
    if a.gold and "fine" in a.arms:
        sources.append(TRAINED)
    for path in sources:
        setup["sha256"][path.relative_to(ROOT.parent).as_posix()] = sha256(path.read_bytes()).hexdigest()
    if manifest.exists() and json.loads(manifest.read_text("utf8")) != json.loads(json.dumps(setup)):
        raise RuntimeError("Experiment or code has changed. Use a new directory.")
    save(manifest, setup)
    n = a.layouts * len(a.opponents) * 2
    runner = None
    for pos in range(0, len(a.arms), batch):
        group = a.arms[pos:pos+batch]
        paths = [a.out / (arm + ".json") for arm in group]
        if all(path.exists() for path in paths):
            continue
        if runner is None:
            runner = MatchRunner(n * batch, shared_localization=True)
            runner.skills = ClosingSkills(n * batch)
        t0 = monotonic()
        raw = trial(runner, group, a.opponents, a.seed, a.layouts, a.gold, a.dr)
        for i, path in enumerate(paths):
            d = {k: x[i*n:(i+1)*n] for k, x in raw.items()}
            if not path.exists():
                save(path, d)
            wins = sum(w == j % 2 for j, w in enumerate(d["winner"]))
            losses = sum(w == 1 - j % 2 for j, w in enumerate(d["winner"]))
            print(path.stem, "W/L/valid", wins, losses, sum(d["valid"]), round(monotonic()-t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
