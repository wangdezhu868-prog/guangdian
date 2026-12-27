"""Compare paired opening results with an ideal map and a synthetic local camera rig."""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from perception import CameraModel
from replay import POLICIES, run_round


def one(job):
    seed, policy, team, view = job
    red, white = (policy, "rush") if team == "red" else ("rush", policy)
    rec = run_round(seed, red, white, view=view, capture=False, engine="legacy")
    r, w = rec["score"]
    return {"seed": seed, "tested": policy, "team": team, "opponent": "rush", "view": view,
            "red_score": r, "white_score": w, "margin": (r-w) * (1 if team == "red" else -1)}


def main():
    ap = argparse.ArgumentParser(description="同一棋阵、同一对手换边，检验车载局部观测的影响")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--first-seed", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    ap.add_argument("--output", type=Path, default=Path("results"))
    args = ap.parse_args()
    if min(args.seeds, args.workers) < 1:
        ap.error("seeds and workers must be positive")
    # rush against itself would duplicate the same side-paired bout; the other
    # four policies directly test the alternatives against a common opponent.
    policies = [p for p in POLICIES if p != "rush"]
    jobs = [(s,p,t,v) for s in range(args.first_seed, args.first_seed+args.seeds)
            for p in policies for t in ("red","white") for v in ("ideal","local")]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, jobs, chunksize=2))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/"camera_matches.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = {"seeds": args.seeds, "first_seed": args.first_seed, "matches": len(rows),
              "camera": asdict(CameraModel()), "opponent": "rush", "by_policy": {}}
    for p in policies:
        report["by_policy"][p] = {}
        for v in ("ideal", "local"):
            margins = [r["margin"] for r in rows if r["tested"] == p and r["view"] == v]
            report["by_policy"][p][v] = {"mean_margin": round(mean(margins), 3),
                                          "wins": sum(x > 0 for x in margins),
                                          "draws": margins.count(0), "games": len(margins)}
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    (args.output/"camera_summary.json").write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
