"""Evaluate the frozen training mixture on a third, disjoint set of layouts."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from policy_lab.controller import OPENINGS
from policy_lab.league import RESULTS, matrix, play


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--first-seed",type=int,default=4600)
    ap.add_argument("--seeds",type=int,default=32)
    ap.add_argument("--workers",type=int,default=12)
    ap.add_argument("--directory",type=Path,default=RESULTS)
    args=ap.parse_args()
    fit=json.loads((args.directory/"summary.json").read_text(encoding="utf8"))
    if min(args.workers,args.seeds)<1:
        ap.error("seeds and workers must be positive")
    seeds=range(args.first_seed,args.first_seed+args.seeds)
    if set(seeds)&set(fit["train_seeds"]+fit["test_seeds"]):
        ap.error("Confirmation layouts must be disjoint")
    probs=np.array(fit["train_mixture"])
    jobs=[("confirmation",s,"local",r,w) for s in seeds for r,w in product(OPENINGS,repeat=2)]
    rows=[]
    with ProcessPoolExecutor(args.workers) as pool,(args.directory/"confirmation.csv").open(
            "w",newline="",encoding="utf8") as f:
        for row in pool.map(play,jobs):
            if not rows:
                writer=csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            if len(rows)%64==0:
                f.flush()
                print(f"{len(rows)}/{len(jobs)}",flush=True)
    board_matrices=np.stack([matrix([r for r in rows if r["seed"]==s]) for s in seeds])
    m=board_matrices.mean(axis=0)
    rng=np.random.default_rng(7309)
    indices=rng.integers(args.seeds,size=(4000,args.seeds))
    rep=board_matrices[indices].mean(axis=1)
    strat={name:np.eye(len(OPENINGS))[i] for i,name in enumerate(OPENINGS)}
    strat["frozen_train_mix"]=probs
    scores={}
    for name,p in strat.items():
        out=p@m
        scores[name]=dict(by_opponent=out.tolist(),average=float(out.mean()),worst=float(out.min()),
                          seed_interval=np.quantile((p@rep).mean(axis=-1),[.025,.975]).tolist())
    report=dict(games=len(rows),first_seed=args.first_seed,seeds=args.seeds,order=OPENINGS,
                train_mixture=probs.tolist(),matrix=m.tolist(),performance=scores)
    (args.directory/"confirmation.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps({k:v["average"] for k,v in scores.items()}))


if __name__=="__main__":
    main()
