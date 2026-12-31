"""Evaluate one strategy against a fixed opponent pool using real, side-swapped GPU matches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from arena import TEAMS, VALUES, in_goal
from win_lab.tactics import BASELINES, TACTICS
from win_lab.warp_match import run


def describe(records, candidate):
    wins = losses = pending = gold = 0
    near_line = decision_sensitive = 0
    by_seed = {}
    for match in records:
        reg = match["regulation"]
        side = "red" if reg["red"] == candidate else "white"
        outcome = match["winner"]
        wins += outcome == side
        losses += outcome is not None and outcome != side
        pending += outcome is None
        gold += match["overtime"] is not None
        audit = reg["boundary_audit"]
        low,high = audit["red_minus_white_interval"]
        sign = int(np.sign(reg["score"][0]-reg["score"][1]))
        near_line += bool(audit["nearby"])
        decision_sensitive += int(np.sign(low)) != sign or int(np.sign(high)) != sign
        by_seed.setdefault(reg["seed"], []).append(.5 if outcome is None else float(outcome == side))
    per_layout = [np.mean(scores) for scores in by_seed.values()]
    resamples = np.random.default_rng(93).choice(per_layout, (4096, len(per_layout)))
    return dict(matches=len(records), wins=wins, losses=losses, pending_mass=pending, golden_games=gold,
                regulation_with_near_line_disks=near_line, regulation_outcome_sensitive=decision_sensitive,
                points_rate=float(np.mean(per_layout)),
                layout_bootstrap_95=np.quantile(resamples.mean(axis=1), [.025,.975]).round(4).tolist())


def check_pairings(records, candidate, opponent, seeds):
    expected = {(s,r,w) for s in seeds for r,w in ((candidate,opponent),(opponent,candidate))}
    seen = set()
    for match in records:
        r = match["regulation"]
        seen.add((r["seed"],r["red"],r["white"]))
        disks = r["terminal_disks"]
        if r["time_s"] != 120 or len({p["id"] for p in disks}) != 32:
            raise RuntimeError("Regulation did not finish with 32 distinct disks")
        score = [sum(VALUES[p["kind"]] for p in disks
                     if p["team"] == t and in_goal(p["x_mm"], p["y_mm"], t)) for t in TEAMS]
        if score != r["score"] or (score[0] == score[1]) != (match["overtime"] is not None):
            raise RuntimeError("Independent end-position score or overtime condition failed")
    if seen != expected or len(records) != len(expected):
        raise RuntimeError("Incomplete color-swapped matches")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=BASELINES+TACTICS, default="poach")
    parser.add_argument("--opponents", nargs="+", choices=BASELINES+TACTICS, default=["direct","intercept","sweep"])
    parser.add_argument("--seed", type=int, default=9320)
    parser.add_argument("--layouts", type=int, default=8)
    parser.add_argument("--batch-layouts", type=int, default=8)
    parser.add_argument("--summarize", action="store_true", help="Summarize saved matches without running GPU physics")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results")/"gpu_league")
    args = parser.parse_args()
    if args.candidate in args.opponents or len(set(args.opponents)) != len(args.opponents):
        parser.error("Choose distinct opponents and a different candidate")
    if args.layouts < 1 or args.batch_layouts < 1:
        parser.error("Use positive layout and batch counts")
    args.out.mkdir(exist_ok=True, parents=True)
    combined = []
    per_opponent = {}
    digest = hashlib.sha256(Path(__file__).with_name("warp_match.py").read_bytes()).hexdigest()
    for opponent in args.opponents:
        path = args.out/f"{args.candidate}_vs_{opponent}.json"
        if args.summarize:
            outcome = json.loads(path.read_text(encoding="utf8"))
            if outcome["backend_script_sha256"] != digest:
                raise RuntimeError("Saved results use a different GPU physics implementation")
        else:
            outcome = run(args.seed, args.layouts, args.batch_layouts, args.candidate, opponent)
            outcome["backend_script_sha256"] = digest
        check_pairings(outcome["matches"], args.candidate, opponent, range(args.seed,args.seed+args.layouts))
        if not args.summarize:
            path.write_text(json.dumps(outcome, indent=2), encoding="utf8")
        per_opponent[opponent] = describe(outcome["matches"], args.candidate)
        combined.extend(outcome["matches"])
        print(opponent, per_opponent[opponent], flush=True)
    report = dict(candidate=args.candidate, opponents=args.opponents, first_seed=args.seed,
                  unique_layouts=args.layouts, backend_script_sha256=digest,
                  by_opponent=per_opponent, combined=describe(combined,args.candidate))
    (args.out/"summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report["combined"], flush=True)


if __name__ == "__main__":
    main()
