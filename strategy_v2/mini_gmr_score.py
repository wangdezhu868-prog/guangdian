"""Read-only recount of per-board GMR sensitivity experiments and prior phase correction."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np

from strategy_v2 import mini_gmr as g
from strategy_v2.mini_latency_score import read,digest,check_fix_times,summary,compare,load_batch


def verify_file(dest,meta,name):
    path=dest/name
    h=digest(path)
    if not (meta["files"][name]==h and read(path.with_suffix(".json"))=={"sha256":h}):
        raise ValueError("bad batch "+name)
    return path


def verify_protocol(dest):
    meta=read(dest/"finished.json")
    if dict(meta,files={})!=read(dest/"protocol.json"):
        raise ValueError("unfinished or altered protocol")
    names={f"{d}_{s}.csv" for d,s,_ in g.batches()}|{"noise_75200000.csv","noise_75200015.csv"}
    if (meta["verified"]!=960 or meta["reference"]!=digest(g.REFERENCE/"protocol.json")
            or (meta["boards"],meta["count"],meta["blocks"])!=(g.SEEDS,g.COUNT,g.BLOCKS)
            or meta["arms"]!=list(g.ARMS) or meta["uart_us"]!=g.UART_US or set(meta["files"])!=names
            or meta["comparisons"]!=list(map(list,g.PAIRS))
            or meta["schedule"]!={str(s):g.stamp(g.schedule(b)) for _,s,b in g.batches()}):
        raise ValueError("unexpected experimental protocol")
    return meta


def check_counters(z):
    if z["dr"] not in (0,1) or z["alerts"]!=sum(z[k] for k in ("ram","pin","reset")):
        raise ValueError("bad controller or referee counts")
    n=z["steps"]
    if (not 0<n<=12000 or min(z[k] for k in ("changes","reversals","ram","pin","reset"))<0
            or not all(0<=z[k]<=n for k in ("touch_ticks","risk_ticks","press_peak"))):
        raise ValueError("invalid substep counts")
    if z["seconds"]==0.:
        if n!=12000 or z["winner"]!=-1:
            raise ValueError("missing goal timestamp")
    elif abs(z["seconds"]-n*.005)>.00006:
        raise ValueError("substep audit did not stop at the first goal")


def correction(dest,meta):
    old=read(g.REFERENCE/"finished.json")
    affected=Counter()
    changed=Counter()
    before=Counter()
    after=Counter()
    n=0
    for s in (75200000,75200015):
        name=f"noise_{s}.csv"
        layout=g.layout(s,g.COUNT)
        a=load_batch(verify_file(g.REFERENCE,old,name),"noise",layout,g.previous.ARMS)
        path=verify_file(dest,meta,name)
        with path.open(encoding="utf8",newline="") as f:
            raw=list(csv.DictReader(f))
        if len(raw)!=len(a)*len(g.previous.ARMS):
            raise ValueError("unexpected phase audit length")
        for i,(key,v) in enumerate(zip(layout,a,strict=True)):
            dr=int(raw[i]["dr"])
            n+=dr
            for j,k in enumerate(g.previous.ARMS):
                z=raw[i+j*len(a)]
                if (z.pop("domain"),int(z.pop("seed")),z.pop("role"),int(z.pop("side")),z.pop("arm"))!=("noise",*key,k):
                    raise ValueError("phase audit order")
                sec=float(z.pop("seconds"))
                z=dict({key:int(value) for key,value in z.items()},seconds=sec)
                check_counters(z)
                if z["dr"]!=dr or not z["valid"] or z["health"]!=0 or not v[k]["valid"]:
                    raise ValueError("invalid phase audit row")
                z["won"]=int(z["winner"]==key[2])
                diff=any(z[q]!=value for q,value in v[k].items())
                if diff and not (dr and k.startswith("periodic")):
                    raise ValueError("unaffected phase trial changed")
                affected[k]+=int(diff)
                changed[k]+=z["winner"]!=v[k]["winner"]
                before[k]+=v[k]["won"]
                after[k]+=z["won"]
    return dict(starts=240,transport_delay=n,changed_records=dict(affected),
                changed_winner=dict(changed),old_wins=dict(before),source_aligned_wins=dict(after))


def stats(rows):
    out=summary(rows,g.ARMS)
    for arm in out.keys()-{"n"}:
        games=[r[arm] for r in rows]
        out[arm].update({k+"_games":sum(r[k]>0 for r in games) for k in
                         ("ram","pin","reset","reversals","touch_ticks","risk_ticks")})
        out[arm]["press600_games"]=sum(r["press_peak"]>=120 for r in games)
        out[arm]["wins_without_alert"]=sum(r["won"] and not r["alerts"] for r in games)
        out[arm]["wins_without_risk"]=sum(r["won"] and not r["risk_ticks"] for r in games)
    return out


def score(dest):
    meta=verify_protocol(dest)
    old=correction(dest,meta)
    keys,rows=[],[]
    starts=0
    for d,s,layout in g.batches():
        path=verify_file(dest,meta,f"{d}_{s}.csv")
        for (b,role,seat),r in zip(layout,load_batch(path,d,layout,g.ARMS),strict=True):
            starts+=1
            if not all(z["valid"] for z in r.values()):
                continue
            check_fix_times(r)
            if len({v["dr"] for v in r.values()})!=1 or (d=="fixed" and r["lag"]["dr"]):
                raise ValueError("unmatched delay condition")
            for z in r.values():
                check_counters(z)
            keys.append((d,b,role,seat))
            rows.append(r)
    if not rows or len(keys)!=len(set(keys)):
        raise ValueError("invalid matched sample")
    def groups(labels):
        return {str(q):stats([r for k,r in zip(labels,rows,strict=True) if k==q]) for q in sorted(set(labels))}
    paired={a+"_vs_"+b:compare(keys,rows,a,b) for a,b in g.PAIRS}
    clocks=[]
    for seed in sorted({k[1] for k in keys}):
        beat,mcu=g.phase(seed)
        cost=g.costs(seed)
        clocks.extend(np.column_stack([cost,*[g.timeline(cost,beat,mcu,h) for h in (False,True)]]))
    distribution=np.percentile(np.asarray(clocks)/1000.,[50,95,100],axis=0).round(3)
    return dict(starts=starts,invalid=starts-len(rows),boards=len({k[1] for k in keys}),
                legacy=old,profile_ms=dict(zip(("cost","wait","ready"),distribution.T.tolist())),
                totals=stats(rows),paired=paired,
                domain=groups([k[0] for k in keys]),opponent=groups([k[2] for k in keys]),
                phase_ms=groups([g.phase(k[1])[0]//1000 for k in keys]),
                delayed=groups([r["lag"]["dr"] for r in rows]))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    result=score(args.dest)
    target=args.dest/"score.json"
    if args.save:
        with target.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    elif target.exists() and read(target)!=result:
        raise ValueError("stored score changed")
    for k in ("starts","invalid","boards","legacy","profile_ms","paired"):
        print(k,result[k])
    for a,v in result["totals"].items():
        if a!="n":
            print(a,{k:v[k] for k in ("wins","draws","alerts","reset_games","risk_ticks_games","press600_games")})
