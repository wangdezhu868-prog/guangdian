"""Paired regulation games and independent evaluation of a Nashpy opening mixture."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from contact_model import Arena, Config
from perception import LocalObserver
from policy_lab.controller import Controller,OPENINGS

RESULTS = Path(__file__).with_name("results")


def make_world(seed):
    return Arena(seed=seed, mirror=bool(seed % 2), config=Config())


def make_observers(seed):
    return [LocalObserver(team, (seed+1)*137+i) for i,team in enumerate(("red","white"))]


def play(job):
    split,seed,view,red,white=job
    w=make_world(seed)
    obs=make_observers(seed)
    cs=[Controller("red",red),Controller("white",white)]
    early=None
    while not w.finished:
        states=[w,w] if view=="ideal" else [o.observe(w) for o in obs]
        w.step(*(c.control(s) for c,s in zip(cs,states)))
        if early is None and w.time>=10-1e-8:
            early=w.score()
    rs,ws=w.score()
    return dict(split=split,seed=seed,view=view,red_opening=red,white_opening=white,
                red_score=rs,white_score=ws,time=round(w.time,3),
                red_10s=early[0],white_10s=early[1],red_action=cs[0].first_action,
                white_action=cs[1].first_action,resets=w.resets)


def solve(payoffs):
    try:
        import nashpy
    except ModuleNotFoundError:
        sys.path.insert(0,str(Path(__file__).parent/".deps"))
        import nashpy
    row,col=nashpy.Game(np.asarray(payoffs,dtype=float)).linear_program()
    return np.asarray(row),np.asarray(col)


def matrix(rows):
    # Both colors are given identical weight against each opponent.
    n=len(OPENINGS)
    counts=np.zeros((n,n),int)
    totals=np.zeros((n,n))
    for r in rows:
        i,j=OPENINGS.index(r["red_opening"]),OPENINGS.index(r["white_opening"])
        margin=float(r["red_score"])-float(r["white_score"])
        totals[i,j]+=margin
        counts[i,j]+=1
        totals[j,i]-=margin
        counts[j,i]+=1
    if not counts.all():
        raise ValueError("Incomplete grid of matchups")
    return totals/counts


def summarize(rows):
    train=[r for r in rows if r["split"]=="train"]
    test=[r for r in rows if r["split"]=="test"]
    m_train,m_test=matrix(train),matrix(test)
    row,_=solve(m_train)
    seeds=sorted({r["seed"] for r in test})
    seed_matrices=np.stack([matrix([r for r in test if r["seed"]==s]) for s in seeds])
    rng=np.random.default_rng(7202)
    selections=rng.integers(len(seeds),size=(2000,len(seeds)))
    sample=seed_matrices[selections].mean(axis=1)
    def profile(p):
        by_opp=p@m_test
        sampled=p@sample
        return dict(by_opponent=by_opp.tolist(),average=float(by_opp.mean()),worst=float(min(by_opp)),
                    seed_interval=np.quantile(sampled.mean(axis=-1),[.025,.975]).tolist())
    return dict(order=OPENINGS,train_seeds=sorted({r["seed"] for r in train}),test_seeds=seeds,
                train_games=len(train),test_games=len(test),train_matrix=m_train.tolist(),
                test_matrix=m_test.tolist(),train_mixture=row.tolist(),
                train_game_value=float(min(row@m_train)),test_mix=profile(row),
                pure={o:profile(np.eye(len(OPENINGS))[i]) for i,o in enumerate(OPENINGS)},
                scoreless_test=sum(int(r["red_score"])==int(r["white_score"])==0 for r in test))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--train-seeds",type=int,default=12)
    ap.add_argument("--test-seeds",type=int,default=8)
    ap.add_argument("--view",choices=["local","ideal"],default="local")
    ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--output",type=Path,default=RESULTS)
    args=ap.parse_args()
    if not (0<args.train_seeds<=100 and args.test_seeds>0 and args.workers>0):
        ap.error("Use disjoint nonempty seed ranges and positive workers")
    jobs=[(split,seed,args.view,r,w) for split,start,n in (("train",4400,args.train_seeds),
           ("test",4500,args.test_seeds)) for seed in range(start,start+n) for r,w in product(OPENINGS,repeat=2)]
    args.output.mkdir(exist_ok=True,parents=True)
    rows=[]
    with ProcessPoolExecutor(args.workers) as pool, (args.output/"games.csv").open(
            "w",newline="",encoding="utf-8") as out:
        for r in pool.map(play,jobs,chunksize=1):
            if not rows:
                writer=csv.DictWriter(out,fieldnames=r)
                writer.writeheader()
            writer.writerow(r)
            rows.append(r)
            if len(rows)%16==0:
                out.flush()
                print(f"{len(rows)}/{len(jobs)}",flush=True)
    result=summarize(rows)
    (args.output/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result["test_mix"]))


if __name__=="__main__":
    main()
