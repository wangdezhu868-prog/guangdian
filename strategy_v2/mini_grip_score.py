"""Recount force-limited worlds, excluding duplicated controls. Resample whole boards."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np

from strategy_v2 import mini_grip as g
from strategy_v2.mini_gmr_score import check_counters,check_fix_times,load_batch,verify_file
from strategy_v2.mini_pulse_score import estimate,METRICS

METRICS=dict(METRICS,clipped=lambda r:r["first_clip"]>=0)
LOC=g.p.ROOT/"results/mini_grip/matches"


def validate(arms):
    check_fix_times(arms)
    for i,arm in enumerate(g.ARMS):
        r=arms[arm]
        check_counters(dict(r,changes=r["delivered"],reversals=r["turns"]))
        # A vector inside the radial force cap cannot exceed 80% on two
        # normalized axes at once. Count from first clip through scoring step.
        if sum(r[k] for k in g.DIRECTIONS)>r["steps"]-max(0,r["first_clip"]):
            raise ValueError("excess force clips")
        mode,z=g.DESIGN[i]
        ref=arms[g.ARMS[i-z] if mode else "lag"]
        first=r["drive_diff"]
        if (r["raw_diff"]!=-1 or
                not all(-1<=r[k]<min(r["steps"],ref["steps"]) for k in ("target_diff","drive_diff"))
                or first!=-1 and not 0<=r["target_diff"]<=first):
            raise ValueError("invalid actuator timing")
        if first<0 and any(r[k]!=ref[k] for k in ("winner","steps","alerts","health",
                "first_fix","risk_ticks","touch_ticks","press_peak","push","opponent","better",
                "first_clip",*g.DIRECTIONS)):
            raise ValueError("result changed without actuator divergence")


def load(folder):
    meta=g.p.read(folder/"finished.json")
    old=g.p.read(g.ORIGIN/"finished.json")
    if (dict(meta,files={})!=g.p.read(folder/"protocol.json")
        or any(meta[k]!=old[k] for k in ("engine","planes","dr_seed","device"))
        or meta["baseline"]!=g.p.digest(g.ORIGIN/"finished.json")
        or meta["primary"]!=g.PRIMARY or tuple(meta["arms"])!=g.ARMS
        or tuple(meta["modes"])!=g.MODES or tuple(map(tuple,meta["design"]))!=g.DESIGN
        or meta["ratio"]!=.8 or set(meta["schedule"])!=set(meta["files"])
        or set(meta["schedule"])!={g.name(d,b,i) for d,b,i,_ in g.batches()}):
        raise ValueError("changed grip protocol")
    extra={"strategy_v2/"+k:g.p.digest(g.p.ROOT/k)
           for k in ("mini_grip.py","mini_grip_kernel.py","mini_grip_gpu.py")}
    if meta["sha256"]!={**old["sha256"],**extra}:
        raise ValueError("changed code")
    keys,rows=[],[]
    for d,b,i,group in g.batches():
        file=g.name(d,b,i)
        path=verify_file(folder,meta,file)
        if meta["schedule"][file]!=g.p.stamp(g.schedule(d,b,group)):
            raise ValueError("different clock or force assignment")
        with path.open(encoding="utf8",newline="") as f:
            g.verify(list(csv.DictReader(f)),d,b,group)
        for key,arms in zip(group,load_batch(path,d,group,g.ARMS),strict=True):
            if arms["lag"]!=arms["late"] or arms["zero"]!=arms["zero_copy"]:
                raise ValueError("changed replica")
            validate(arms)
            keys.append((d,*key))
            rows.append(arms)
    if len(rows)!=len(set(keys)) or len(rows)!=960:
        raise ValueError("incomplete grip set")
    return keys,rows


def summarize(keys,rows):
    ans={}
    for i,name in enumerate(g.MODES):
        stock,zero=("lag","zero") if i==0 else (name,name+"_zero")
        def delta(a,b):
            return np.array([r[a]["won"]-r[b]["won"] for r in rows])
        effect=delta(zero,stock)
        nominal=delta("zero","lag")
        counts={}
        for arm in (stock,zero):
            z=[r[arm] for r in rows]
            counts[arm]={k:sum(int(fn(t)) for t in z) for k,fn in METRICS.items()}
            counts[arm]["axis_samples"]=[sum(t[k] for t in z) for k in g.DIRECTIONS]
        def split(idx):
            return {str(k):int(effect[[key[idx]==k for key in keys]].sum())
                    for k in sorted({key[idx] for key in keys})}
        stats=dict(counts=counts,added=int(np.sum(effect>0)),lost=int(np.sum(effect<0)),
                   fixed_noise=split(0),by_opponent=split(2),by_seat=split(3),
                   paired=estimate(keys,effect),interaction=estimate(keys,effect-nominal),
                   changes_on_same_side=int(np.count_nonzero(effect*nominal>0)),
                   opposite=int(np.count_nonzero(effect*nominal<0)))
        for arm,base in ((stock,"lag"),(zero,"zero")):
            d=delta(arm,base)
            counts[arm]["vs_nominal"]=dict(added=int(np.sum(d>0)),lost=int(np.sum(d<0)),
                                           **estimate(keys,d))
        ans[name]=stats
    return dict(boards=len({(d,s) for d,s,_,_ in keys}),starts=len(keys),worlds=len(keys)*len(g.ARMS),
                comparisons_per_arm=len(rows),unique_arms=len(g.MODES)*2,primary=g.PRIMARY,arms=ans)


def report(folder=LOC):
    return summarize(*load(folder))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("folder",nargs="?",type=Path,default=LOC)
    cli.add_argument("--save",action="store_true")
    args=cli.parse_args()
    result=report(args.folder)
    dest=args.folder/"score.json"
    if args.save:
        with dest.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,allow_nan=False,indent=2)
            f.write("\n")
    if result!=g.p.read(dest):
        raise ValueError("recount changed")
    for name,s in result["arms"].items():
        print(name,[(q["wins"],q["clipped"]) for q in s["counts"].values()],
              s["added"]-s["lost"],s["paired"],s["interaction"])
