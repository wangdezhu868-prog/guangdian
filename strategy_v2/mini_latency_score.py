"""CPU-only recount. Positive lift means more outright golden goals on matched boards."""
import argparse
import json
from pathlib import Path

import numpy as np

from strategy_v2.mini_latency import TIMING,SEEDS,N,BLOCKS,CUT,batches,read,digest
from strategy_v2.mini_race_fit import load_batch
from strategy_v2.mini_race_score import compare

PAIRS=(("pair","original"),("lag","pair"),("boot","pair"),("follow","pair"),
       ("late","lag"),("late","pair"),("alternate","lag"),("follow","lag"))


def summary(rows,arms=TIMING):
    z={"n":len(rows)}
    for arm in arms:
        if arm=="repeat":
            continue
        group=[g[arm] for g in rows]
        fixes=[v["first_fix"] for v in group if v["first_fix"]>=0]
        before=sum(v["first_fix"]>=0 and (v["push"]<0 or v["first_fix"]<v["push"])
                   and (v["opponent"]<0 or v["first_fix"]<v["opponent"]) for v in group)
        z[arm]=dict(wins=sum(v["won"] for v in group),draws=sum(v["winner"]<0 for v in group),
                    alerts=sum(v["alerts"]>0 for v in group),ever=len(fixes),
                    by_cut=sum(t<=CUT for t in fixes),by_2400=sum(t<=16 for t in fixes),
                    before_either_plan=before,
                    first_fix_ms=float(np.median(fixes)*150) if fixes else None)
    return z


def check_fix_times(g):
    for z in g.values():
        t=z["first_fix"]
        if not -1<=t<400 or int(0<=t<=CUT)!=z["confirmed"]:
            raise ValueError("invalid confirmation time")
    if any(0<=g[a]["first_fix"]<=CUT for a in ("lag","late")):
        if g["lag"]["first_fix"]!=g["late"]["first_fix"]:
            raise ValueError("prefix mismatch")


def score(root):
    p=read(root/"protocol.json")
    done=read(root/"finished.json")
    if (done["protocol"]!=p or done["reproduced"]!=192 or p["seeds"]!=SEEDS
        or p["timing"]!=json.loads(json.dumps(TIMING)) or (p["batches"],p["n"],p["cut"])!=(BLOCKS,N,CUT)):
        raise ValueError("protocol changed")
    keys,rows,raw=[],[],0
    for domain,seed,layout in batches():
        file=root/f"{domain}_{seed}.csv"
        if done["files"][file.name]!=digest(file):
            raise ValueError("file changed")
        groups=load_batch(file,domain,layout,tuple(TIMING))
        for k,g in zip(layout,groups,strict=True):
            raw+=1
            if not all(z["valid"] for z in g.values()):
                continue
            check_fix_times(g)
            keys.append((domain,*k))
            rows.append(g)
    if not rows:
        raise ValueError("no jointly valid trials")
    return dict(starts=raw,invalid=raw-len(rows),boards=len({k[1] for k in keys}),
                joint=summary(rows),by_domain={d:summary([g for k,g in zip(keys,rows) if k[0]==d])
                for d in SEEDS},paired={a+"_vs_"+b:compare(keys,rows,a,b) for a,b in PAIRS})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    result=score(args.root)
    file=args.root/"score.json"
    if args.save:
        with file.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    elif file.exists() and read(file)!=result:
        raise ValueError("stored score changed")
    print(json.dumps(dict(result,by_domain=None),indent=2))
