"""Reconstruct MCU origin and inhibit counts, then compare locked boards and clocks."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from strategy_v2 import mini_pulse as p
from strategy_v2.mini_gmr_score import verify_file,check_counters,load_batch,summary,check_fix_times,compare


PAIRS=(p.PRIMARY,("single","lag"),("late","lag"),("pair_wait","periodic"),
       ("pair_zero","zero"),("lag","periodic"),("pair","pair_wait"),
       ("zero","lag"),("pair_zero","pair"))
INTERACTIONS=(("pair","lag","pair_wait","periodic"),("pair_zero","zero","pair","lag"))
METRICS={
    "wins":lambda r:r["won"],
    "clean":lambda r:r["won"] and not r["alerts"],
    "alert":lambda r:r["alerts"]>0,
    "risk":lambda r:r["risk_ticks"]>0,
    "press600":lambda r:r["press_peak"]>=120,
}


def verify(root,shift):
    meta=p.read(root/"finished.json")
    if (dict(meta,files={})!=p.read(root/"protocol.json") or meta["verified"]!=120
            or meta["reference"]!=p.digest(p.REFERENCE/"protocol.json")
            or meta["seeds"]!=p.SEEDS or meta["arms"]!=list(p.ARMS)
            or meta["compare"]!=list(p.COMPARE) or meta["primary"]!=list(p.PRIMARY)
            or meta["gaps"]!={k:list(v) for k,v in p.GAPS.items()} or meta["shift_us"]!=shift
            or set(meta["files"])!={f"{d}_{s}.csv" for d,s,_ in p.batches()}):
        raise ValueError("unexpected pulse protocol")
    for key in ("mini_pulse.py","mini_pulse_gpu.py","mini_pulse_kernel.py","mini_heartbeat.py"):
        if p.digest(p.ROOT/key)!=meta["sha256"]["strategy_v2/"+key]:
            raise ValueError("changed model "+key)
    for rel in ("rival_vision/closed_loop.py","hardware_v3/electronics/delivery.py"):
        if p.digest(p.ROOT.parent/rel)!=meta["sha256"][rel]:
            raise ValueError("changed timing dependency "+rel)
    return meta


def validate(group,tables,j):
    check_fix_times(group)
    n=len(tables[1])//len(p.ARMS)
    if group["lag"]!=group["single"]:
        raise ValueError("healthy and one missed sample must agree exactly")
    for i,(arm,base) in enumerate(zip(p.ARMS,p.COMPARE,strict=True)):
        row=group[arm]
        ref=group[base]
        check_counters(dict(row,changes=row["delivered"],reversals=row["turns"]))
        index,zero,paired=tables[1][i*n+j]
        if paired!=p.ARMS.index(base)*n+j or zero!=int(arm in ("zero","pair_zero")):
            raise ValueError("unmatched comparator")
        end=row["steps"]
        delay=row["dr"]*30
        stream=tables[0][index,:max(0,end-delay)]
        cut=np.flatnonzero(stream<0)+delay
        origins=stream[(stream!=p.HOLD)&(stream!=0)]
        delivered=int(np.abs(origins).max(initial=0))
        if (row["dr"]!=group["lag"]["dr"] or delivered!=row["delivered"]
                or not 0<=row["turns"]<=max(0,delivered-1)
                or row["inhibited"]!=len(cut)
                or row["first_inhibit"]!=(int(cut[0]) if len(cut) else -1)
                or not 0<=row["cut_nonzero"]<=len(cut)
                or (row["first_cut"]!=-1)!=(row["cut_nonzero"]>0)
                or row["first_cut"]!=-1 and row["first_cut"] not in cut):
            raise ValueError("invalid terminal sample or inhibited tick")
        raw,target,drive=(row[k] for k in ("raw_diff","target_diff","drive_diff"))
        if (not all(-1<=x<min(end,ref["steps"]) for x in (raw,target,drive))
                or drive!=-1 and not 0<=target<=drive):
            raise ValueError("impossible first difference")
        if arm in ("lag","late","single","pair","pair_wait","pair_zero") and raw!=row["first_cut"]:
            raise ValueError("unexpected raw divergence")
        if arm=="zero" and raw!=-1:
            raise ValueError("zero mode should only affect smoothed targets before divergence")
        if drive==-1 and any(row[k]!=ref[k] for k in (
                "winner","steps","alerts","health","first_fix","risk_ticks","touch_ticks",
                "press_peak","push","opponent","better")):
            raise ValueError("outcome changed without different driving")


def read_groups(root,shift):
    meta=verify(root,shift)
    keys,rows=[],[]
    for d,b,layout in p.batches():
        tables=p.schedule(d,layout,shift)
        if p.stamp(tables)!=meta["schedule"][str(b)]:
            raise ValueError("clock changed")
        path=verify_file(root,meta,f"{d}_{b}.csv")
        for j,(key,group) in enumerate(zip(layout,load_batch(path,d,layout,p.ARMS),strict=True)):
            if any(not row["valid"] for row in group.values()):
                raise ValueError("unhealthy match")
            if d=="fixed" and group["lag"]["dr"]!=0:
                raise ValueError("unmatched fixed conditions")
            validate(group,tables,j)
            keys.append((d,*key))
            rows.append(group)
    if len(set(keys))!=960:
        raise ValueError("incomplete layout")
    return meta,keys,rows


def paired(keys,rows):
    result={}
    for name,fn in METRICS.items():
        data=[{a:{"won":int(fn(v))} for a,v in group.items()} for group in rows]
        result[name]={a+"_vs_"+b:compare(keys,data,a,b) for a,b in PAIRS}
    return result


def totals(rows):
    out=summary(rows,p.ARMS)
    for a in p.ARMS:
        group=[r[a] for r in rows]
        z=out[a]
        for k,fn in METRICS.items():
            z[k]=sum(int(fn(v)) for v in group)
        for k in ("inhibited","cut_nonzero","turns","delivered","steps"):
            z[k]=sum(v[k] for v in group)
        for k in ("first_inhibit","first_cut","raw_diff","target_diff","drive_diff"):
            values=[r[k] for r in group if r[k]>=0]
            z[k]=dict(n=len(values),range_ms=[min(values)*5,max(values)*5] if values else [])
    return out


def estimate(keys,values):
    # The same board under both heartbeats is one sampling unit.
    values=np.asarray(values,float)
    rng=np.random.default_rng(809143)
    sample=np.zeros(16384)
    for d in p.SEEDS:
        seeds=sorted({k[1] for k in keys if k[0]==d})
        sums=np.array([values[[k[0]==d and k[1]==s for k in keys]].sum() for s in seeds])
        sample+=sums[rng.integers(len(sums),size=(len(sample),len(sums)))].sum(1)
    return dict(delta_pp=round(100*float(values.mean()),4),
                interval95_pp=np.quantile(sample*100/len(values),[.025,.975]).round(4).tolist())


def report(root):
    m,keys,a=read_groups(root/"base",0)
    other,keys2,b=read_groups(root/"shift",15000)
    if (keys!=keys2 or any(m[k]!=other[k] for k in ("device","engine","planes","dr_seed","sha256"))
            or any(x["lag"]["dr"]!=y["lag"]["dr"] for x,y in zip(a,b))):
        raise ValueError("not a phase-only intervention")
    def record(rows):
        return dict(totals=totals(rows),paired=paired(keys,rows),
            by_domain={d:totals([g for k,g in zip(keys,rows) if k[0]==d]) for d in p.SEEDS})
    def gains(fn,u,v):
        return np.asarray([[int(fn(g[u]))-int(fn(g[v])) for g in rows] for rows in (a,b)])
    def combined(fn):
        result={}
        for u,v in PAIRS:
            x,y=gains(fn,u,v)
            result[u+"_vs_"+v]=dict(average=estimate(keys,(x+y)/2),shift_effect=estimate(keys,y-x),
                                 both_positive=int(((x==1)&(y==1)).sum()),
                                 both_negative=int(((x==-1)&(y==-1)).sum()),opposite=int((x*y<0).sum()))
        return result
    interactions={f"{u}-{v}_minus_{s}-{t}":estimate(keys,
                  (gains(METRICS["wins"],u,v)-gains(METRICS["wins"],s,t)).mean(axis=0))
                  for u,v,s,t in INTERACTIONS}
    phase={}
    for name in p.ARMS:
        phase[name]=compare(keys,[dict(before=x[name],after=y[name]) for x,y in zip(a,b)],"after","before")
    return dict(unique_boards=120,starts=len(a),matches=(len(a)+len(b))*len(p.ARMS),
                base=record(a),shift=record(b),phase=phase,
                combined={k:combined(fn) for k,fn in METRICS.items()},interactions=interactions)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--save",action="store_true")
    args=cli.parse_args()
    path=args.root/"score.json"
    data=report(args.root)
    if args.save:
        with path.open("x",encoding="utf8",newline="\n") as file:
            json.dump(data,file,allow_nan=False,indent=2)
            file.write("\n")
    if data!=p.read(path):
        raise ValueError("summary changed")
    for name,z in data["combined"]["wins"].items():
        print(name,z["average"],data["base"]["paired"]["wins"][name]["delta_pp"],
              data["shift"]["paired"]["wins"][name]["delta_pp"])
    print("interaction",data["interactions"])
