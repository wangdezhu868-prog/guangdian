"""Paired safety and outright outcomes with fixed, shared obstacle triggers."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import numpy as np

from strategy_v2 import mini_yield as y
from strategy_v2.mini_gmr_score import verify_file,check_counters,load_batch,summary,check_fix_times,compare


def protocol(root):
    info=y.read(root/"finished.json")
    if dict(info,files={})!=y.read(root/"protocol.json"):
        raise ValueError("incomplete archive")
    if (info["reference"]!=y.digest(y.REFERENCE/"protocol.json") or info["verified"]!=240
            or info["arms"]!=list(y.ARMS) or info["seeds"]!=y.SEEDS
            or info["comparisons"]!=list(map(list,y.PAIRS))
            or set(info["files"])!={f"{d}_{b}.csv" for d,b,_ in y.batches()}
            or info["schedule"]!={str(b):y.g.stamp(y.schedule(group)) for _,b,group in y.batches()}):
        raise ValueError("unexpected controller protocol")
    return info


def validate(r):
    check_fix_times(r)
    for i,k in enumerate(y.ARMS):
        z=r[k]
        ref=r[y.ARMS[4*(i//4)]]
        check_counters(z)
        if any(z[name]!=ref[name] for name in ("trigger","skill_trigger","visible_trigger","first_fix")):
            raise ValueError("changed pre-intervention input")
        if z["events"]==0:
            if (z!=ref or any(z[x]!=-1 for x in ("trigger","skill_trigger","visible_trigger"))):
                raise ValueError("changed an untriggered game")
        elif (not 0<=z["first_fix"]<=z["trigger"] or z["trigger"]+z["events"]>(z["steps"]+29)//30
                or z["events"]<0 or z["skill_trigger"] not in range(12) or z["visible_trigger"] not in (0,1)):
            raise ValueError("invalid avoidance record")


def totals(rows):
    z=summary(rows,y.ARMS)
    for k in y.ARMS:
        hit=[r[k] for r in rows if r[k]["events"]>0]
        z[k].update(triggered=len(hit),triggered_wins=sum(r["won"] for r in hit),
                    first_via_memory=sum(r["visible_trigger"]==0 for r in hit),
                    first_skill=dict(Counter(str(r["skill_trigger"]) for r in hit)),
                    median_events=float(np.median([r["events"] for r in hit])) if hit else None,
                    risk=sum(r[k]["risk_ticks"]>0 for r in rows),
                    press600=sum(r[k]["press_peak"]>=120 for r in rows),
                    ram=sum(r[k]["ram"]>0 for r in rows),pin=sum(r[k]["pin"]>0 for r in rows),
                    reset=sum(r[k]["reset"]>0 for r in rows),
                    wins_without_alert=sum(r[k]["won"] and not r[k]["alerts"] for r in rows),
                    wins_without_risk=sum(r[k]["won"] and not r[k]["risk_ticks"] for r in rows))
    return z


def scores(root):
    meta=protocol(root)
    rows,keys=[],[]
    for domain,seed,group in y.batches():
        path=verify_file(root,meta,f"{domain}_{seed}.csv")
        for key,r in zip(group,load_batch(path,domain,group,y.ARMS),strict=True):
            if not all(z["valid"] for z in r.values()):
                continue
            if len({v["dr"] for v in r.values()})!=1 or (domain=="fixed" and r["lag"]["dr"]):
                raise ValueError("mismatched environments")
            validate(r)
            rows.append(r)
            keys.append((domain,*key))
    if not keys or len(set(keys))!=len(keys):
        raise ValueError("invalid sample")
    def split(i):
        return {k:totals([r for key,r in zip(keys,rows,strict=True) if key[i]==k]) for k in sorted({v[i] for v in keys})}
    def comparisons(metric):
        tests=[{k:{"won":int(metric(v))} for k,v in r.items()} for r in rows]
        return {a+"_vs_"+b:compare(keys,tests,a,b) for a,b in y.PAIRS}
    n=sum(len(v) for _,_,v in y.batches())
    return dict(starts=n,boards=len({k[1] for k in keys}),invalid=n-len(keys),
        totals=totals(rows),domain=split(0),role=split(2),
        paired=comparisons(lambda z:z["won"]),risk=comparisons(lambda z:z["risk_ticks"]>0),
        sustained=comparisons(lambda z:z["press_peak"]>=120),
        no_alert_win=comparisons(lambda z:z["won"] and not z["alerts"]))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    result=scores(args.dest)
    out=args.dest/"score.json"
    if args.save:
        with out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    elif out.exists() and result!=y.read(out):
        raise ValueError("archive differs")
    print(result["boards"],result["starts"],result["invalid"])
    print(result["paired"])
    for k in y.ARMS:
        z=result["totals"][k]
        print(k,*[z[p] for p in ("wins","draws","alerts","risk","press600","triggered",
                     "first_via_memory","median_events","wins_without_alert")])
