"""Group a game's outcome by the first newly accepted skill-10 strip, before divergence."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from strategy_v2 import mini_plan as c,mini_plan_score as audit,mini_plan_verify as verify


def stats(rows):
    def changes(fn):
        diff=[int(fn(g["push"]))-int(fn(g["lag"])) for g in rows]
        return [sum(diff),diff.count(1),diff.count(-1)]
    return dict(n=len(rows),changed=sum(g["push"]["wire"]>=0 for g in rows),
                early=sum(g["push"]["wire"]==g["push"]["inserted"]>=0 for g in rows),
                wins=changes(lambda z:z["won"]),clean=changes(lambda z:z["won"] and z["alerts"]==0),
                risk=changes(lambda z:z["risk_ticks"]>0),press=changes(lambda z:z["press_peak"]>=120))


def split(root):
    meta=audit.protocol(root)
    groups=defaultdict(list)
    for d,b,layout in c.batches():
        games=audit.load_batch(audit.verify_file(root,meta,f"{d}_{b}.csv"),d,layout,c.ARMS)
        stream={}
        with audit.verify_file(root,meta,f"{d}_{b}_events.csv").open(encoding="utf8",newline="") as f:
            for row in csv.DictReader(f):
                k=int(row["seed"]),row["role"],int(row["side"]),int(row["tick"])
                if k in stream:
                    raise ValueError("duplicate baseline tick")
                stream[k]=row
        for k,g in zip(layout,games,strict=True):
            if not all(v["valid"] for v in g.values()):
                continue
            tick=g["push"]["inserted"]
            groups["all"].append(g)
            if tick<0:
                if g["push"]["wire"]>=0 or g["push"]["winner"]!=g["lag"]["winner"]:
                    raise ValueError("unexpected divergence")
                continue
            if 0<=g["push"]["wire"]<tick:
                raise ValueError("diverged before new plan")
            row=stream.get((*k,tick))
            event=audit.classify(row,g["lag"]) if row else None
            # Shadow best can be a different slot. Only infer the common car
            # clock, original feasibility and pre-call phase, never slot identity.
            clock=event["clock"] if event and event["lost"] else "unrecorded"
            stage=event["stage"] if event else "unknown_phase"
            status=("fallback" if float(row["slot"])<0 else "competing") if row else "unknown_status"
            for group in ("accepted",clock,stage,status):
                groups[group].append(g)
    z={k:stats(v) for k,v in sorted(groups.items())}
    ref=c.read(root/"score.json")["totals"]
    if (z["all"]["n"]!=ref["n"] or z["accepted"]["n"]!=ref["push"]["inserted"] or
            z["accepted"]["changed"]!=ref["push"]["wire"] or
            z["accepted"]["wins"][0]!=ref["push"]["wins"]-ref["lag"]["wins"]):
        raise ValueError("split and archive disagree")
    return z


def report(root):
    with verify.new_boards():
        second=split(root/"matches")
    return dict(discovery=split(verify.DISCOVERY),replication=second)


def reaction_ms(root):
    """Time until any command divergence, including indirect changes."""
    meta=audit.protocol(root)
    gaps=[]
    for d,b,layout in c.batches():
        path=audit.verify_file(root,meta,f"{d}_{b}.csv")
        for g in audit.load_batch(path,d,layout,c.ARMS):
            if all(v["valid"] for v in g.values()) and g["push"]["wire"]>=0:
                gaps.append(g["push"]["wire"]-g["push"]["inserted"])
    if not gaps or min(gaps)<0 or len(gaps)!=c.read(root/"score.json")["totals"]["push"]["wire"]:
        raise ValueError("invalid request timing")
    return np.percentile(np.array(gaps)*150,[0,25,50,75,100]).tolist()


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    result=report(args.root)
    out=args.root/"timing.json"
    if args.save:
        with out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
    elif c.read(out)!=result:
        raise ValueError("unexpected timing split")
    for k,v in result.items():
        print(k)
        for name,g in v.items():
            print(name,*g.values())
    print("First command difference in ms (min, Q1, median, Q3, max)")
    print("discovery",reaction_ms(verify.DISCOVERY))
    with verify.new_boards():
        print("replication",reaction_ms(args.root/"matches"))
