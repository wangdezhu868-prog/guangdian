"""Recount rejected routes, plan commitments and paired outcomes offline."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
import math
from pathlib import Path

from strategy_v2 import mini_plan as c
import numpy as np
from strategy_v2.portable.skills import BAD_SCORE,_seg_blocked_cpu,_seg_pt_dist_cpu
from strategy_v2.mini_gmr_score import verify_file,check_counters,load_batch,summary,check_fix_times,compare


def protocol(root):
    meta=c.read(root/"finished.json")
    if (dict(meta,files={})!=c.read(root/"protocol.json")
        or meta["reference"]!=c.digest(c.REFERENCE/"protocol.json")
        or meta["arms"]!=list(c.ARMS) or meta["verified"]!=120 or meta["seeds"]!=c.SEEDS
        or set(meta["files"])!={f"{d}_{s}{suffix}.csv" for d,s,_ in c.batches() for suffix in ("","_events")}
        or meta["schedule"]!={str(b):c.g.stamp(c.schedule(group)) for _,b,group in c.batches()}):
        raise ValueError("unexpected route protocol")
    return meta


def classify(row,game):
    z={k:float(row[k]) for k in c.FIELDS}
    t=int(row["tick"])
    if not 0<=30*t<game["steps"] or not all(map(math.isfinite,z.values())):
        raise ValueError("invalid event")
    for k in ("slot","free","lost","count","reason","current","phase","chosen","switch","empty"):
        if not z[k].is_integer():
            raise ValueError("non-integral "+k)
    for i,key in (("slot","old"),("free","alt"),("lost","score")):
        if not -1<=z[i]<64 or (z[i]<0)!=(z[key]==BAD_SCORE) or z[key]<BAD_SCORE:
            raise ValueError("inconsistent slot")
    lost=z["lost"]>=0
    shorter=z["remaining"]>0.
    empty=bool(z["empty"])
    if (not 0<=z["count"]<=64 or (z["count"]>0)!=lost or z["alt"]<z["score"]
            or (lost and z["lost"]==z["slot"]) or z["empty"] not in (0,1)
            or ((empty or shorter) and (z["current"]!=10 or z["phase"]>=6 or z["switch"]))
            or (empty and (z["slot"]>=0 or shorter))
            or (shorter and (z["slot"]<0 or z["chosen"]!=10 or t<=8 or z["phase"]>=3
                or z["replacement"]<0 or z["remaining"]-z["replacement"]<194.399))
            or (not shorter and (z["remaining"] or z["replacement"]))):
        raise ValueError("invalid planning transition")
    reason=0
    if lost:
        if (not 0<=z["age"]<1.8 or z["ox"]<0 or z["seen"] not in (0.,1.)
                or bool(z["seen"])!=(z["age"]==0.) or not 0<=game["first_fix"]<=t):
            raise ValueError("missing rival")
        op=(z["ox"],z["oy"])
        pts=[(z[a+"x"],z[a+"y"]) for a in ("","a","b","s","e")]
        lengths=[]
        for j,(p,q) in enumerate(zip(pts,pts[1:])):
            lengths.append(math.dist(p,q))
            if _seg_blocked_cpu(*p,*q,*op,315. if j==3 else 318.):
                reason|=1 if j==3 else 4 if lengths[-1]<.001 else 2
        eta=.48+(sum(lengths[:3])+1.15*lengths[3])/650.
        risk=max(0.,min(1.,(480.-_seg_pt_dist_cpu(*op,*pts[-2],*pts[-1]))/240.))
        if (not reason or z["reason"]!=reason or abs(z["eta"]-eta)>.0001
                or abs(z["risk"]-risk)>.0001):
            raise ValueError(f"geometry disagrees: {row}")
    elif any(z[k] for k in c.FIELDS[7:24]):
        raise ValueError("spurious route")
    # Match float32 arithmetic used by the reduction.
    threshold=float(np.float32(z["old"])+np.float32(.0001))
    improved=z["alt"]>threshold
    blocked=z["score"]>threshold
    if not (lost or improved or empty or shorter):
        raise ValueError("unexpected trace")
    fresh=t==0 or t*30//40!=(t-1)*30//40
    clock=("fresh" if fresh else "held") if z["seen"] else "missing"
    stage=("entry" if z["phase"]<3 else "push") if z["current"]==10 and z["phase"]<6 else "other"
    return dict(t=t,lost=lost,clock=clock,stage=stage,improved=improved,blocked=blocked,alone=lost and z["slot"]<0,
                alternative=blocked and z["slot"]>=0,empty=empty,shorter=shorter,reason=reason,
                push=bool(reason&1),entry=bool(reason&2),zero=bool(reason&4),zero_only=reason==4,
                unseen=lost and not z["seen"],stale=lost and z["age"]>=1.5,
                carried_with_loss=empty and lost)


def validate(game,events):
    check_fix_times(game)
    stock=game["lag"]
    ticks=[e["t"] for e in events]
    if ticks!=sorted(set(ticks)) or stock["wire"]!=-1:
        raise ValueError("invalid trace order")
    for k,key in (("better","improved"),("empty","empty"),("shorter","shorter")):
        if stock[k]!=sum(e[key] for e in events):
            raise ValueError("trace length mismatch "+k)
    if (game["open"]["inserted"]!=next((e["t"] for e in events if e["improved"]),-1)
        or game["late"]["renewed"]!=next((e["t"] for e in events if e["shorter"]),-1)):
        raise ValueError("counterfactual mismatch")
    for k,z in game.items():
        check_counters(z)
        n=(z["steps"]+29)//30
        if (z["dr"]!=stock["dr"] or not 0<=z["feasible"]<=n or not 0<=z["better"]<=n
            or not 0<=z["shorter"]+z["empty"]<=z["blitz"]<=n or min(z["shorter"],z["empty"])<0
            or any(not -1<=z[v]<n for v in ("inserted","renewed","wire"))
            or (z["inserted"]>=0)!=(k not in ("lag","late") and z["better"]>0)
            or (z["renewed"]>=0)!=(k in ("late","rolling") and z["shorter"]>0)
            or k=="late" and z["better"]):
            raise ValueError("unpaired trial")
        first=min((t for t in (z["inserted"],z["renewed"]) if t>=0),default=n)
        if 0<=z["wire"]<first:
            raise ValueError("changed before intervention")
        if z["wire"]<0 and any(z[f]!=stock[f] for f in
                ("steps","winner","seconds","alerts","press_peak","touch_ticks","risk_ticks","first_fix")):
            raise ValueError("same commands gave different outcomes")


def tally(groups):
    flat=[e for group in groups for e in group]
    names=("lost","improved","blocked","alone","alternative","empty","shorter","push","entry",
           "zero","zero_only","unseen","stale","carried_with_loss")
    def split(field,labels):
        result={}
        for name in labels:
            group=[[e for e in g if e["lost"] and e[field]==name] for g in groups]
            part=[e for g in group for e in g]
            out={}
            for k in ("lost","blocked","alone","carried_with_loss","push","entry"):
                out[k]=[sum(e[k] for e in part),sum(any(e[k] for e in g) for g in group)]
            result[name]=out
        return result
    return dict(ticks={k:sum(bool(e[k]) for e in flat) for k in names},
                games={k:sum(any(e[k] for e in group) for group in groups) for k in names},
                clock=split("clock",("fresh","held","missing")),stage=split("stage",("entry","push","other")),
                reasons=dict(sorted(Counter(str(e["reason"]) for e in flat if e["lost"]).items())))


def totals(rows):
    data=summary(rows,c.ARMS)
    for k in c.ARMS:
        z=[r[k] for r in rows]
        data[k].update({f:sum(v[f]>=0 for v in z) for f in ("inserted","renewed","wire")})
        data[k].update({f:sum(v[f] for v in z) for f in ("blitz","shorter","empty","feasible","better")})
        data[k].update(risk=sum(v["risk_ticks"]>0 for v in z),press600=sum(v["press_peak"]>=120 for v in z),
                     clean=sum(v["won"] and not v["alerts"] for v in z))
    return data


def scores(root):
    meta=protocol(root)
    rows,keys,groups=[],[],[]
    for domain,b,layout in c.batches():
        file=verify_file(root,meta,f"{domain}_{b}.csv")
        events=verify_file(root,meta,f"{domain}_{b}_events.csv")
        games=load_batch(file,domain,layout,c.ARMS)
        stream={key:[] for key in layout}
        with events.open(encoding="utf8",newline="") as f:
            for r in csv.DictReader(f):
                stream[int(r["seed"]),r["role"],int(r["side"])].append(r)
        for key,game in zip(layout,games,strict=True):
            if not all(z["valid"] for z in game.values()):
                continue
            if domain=="fixed" and game["lag"]["dr"]:
                raise ValueError("unexpected delay")
            events=[classify(r,game["lag"]) for r in stream[key]]
            validate(game,events)
            keys.append((domain,*key))
            rows.append(game)
            groups.append(events)
    if not rows or len(set(keys))!=len(rows):
        raise ValueError("invalid sample")
    def by_metric(fn):
        converted=[{k:{"won":int(fn(z))} for k,z in r.items()} for r in rows]
        return {k:compare(keys,converted,k,"lag") for k in c.ARMS[1:]}
    def split(idx):
        return {u:totals([r for key,r in zip(keys,rows,strict=True) if key[idx]==u])
                for u in sorted({key[idx] for key in keys})}
    return dict(starts=960,invalid=960-len(rows),boards=len({k[1] for k in keys}),
        totals=totals(rows),domain=split(0),role=split(2),paired=by_metric(lambda z:z["won"]),
        clean=by_metric(lambda z:z["won"] and not z["alerts"]),risk=by_metric(lambda z:z["risk_ticks"]>0),
        press600=by_metric(lambda z:z["press_peak"]>=120),planning=tally(groups),
        contrasts={a+"_vs_"+b:compare(keys,rows,a,b) for a,b in
                   (("rolling","window"),("open","push"),("open","entry"))})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    result=scores(args.root)
    out=args.root/"score.json"
    if args.save:
        with out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,allow_nan=False,indent=2)
            f.write("\n")
    elif out.exists() and result!=c.read(out):
        raise ValueError("score archive mismatch")
    print(result["boards"],result["starts"],result["invalid"])
    print(result["planning"])
    for k in c.ARMS:
        v=result["totals"][k]
        print(k,*[v[f] for f in ("wins","clean","wire","alerts","risk","press600")],result["paired"].get(k))
