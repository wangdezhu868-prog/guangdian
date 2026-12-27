"""Offline recount of full/suppressed/delayed opponent input pairs."""
from argparse import ArgumentParser
from pathlib import Path
from collections import Counter

import json
import numpy as np

from strategy_v2 import mini_signal as s
from strategy_v2.mini_gmr_score import verify_file,check_counters,load_batch,summary,check_fix_times,compare

SPATIAL=("winner","seconds","steps","alerts","risk_ticks","press_peak","touch_ticks","reset")
EVENTS=(*s.METRICS,"feed")


def protocol(root):
    meta=s.read(root/"finished.json")
    if s.read(root/"protocol.json")!=dict(meta,files={}):
        raise ValueError("incomplete archive")
    if (meta["reference"]!=s.digest(s.REFERENCE/"protocol.json") or meta["verified"]!=240
            or meta["arms"]!=list(s.ARMS) or meta["seeds"]!=s.SEEDS
            or meta["comparisons"]!=list(map(list,s.PAIRS))
            or set(meta["files"])!={f"{d}_{b}.csv" for d,b,_ in s.batches()}
            or meta["schedule"]!={str(b):s.g.stamp(s.schedule(group)) for _,b,group in s.batches()}):
        raise ValueError("unexpected signal protocol")
    return meta


def check_arm(z,ref,mode):
    check_counters(z)
    if z["first_fix"]!=ref["first_fix"]:
        raise ValueError("first raw fix changed")
    end=(z["steps"]-1)//30
    if any(not -1<=z[k]<=end for k in EVENTS):
        raise ValueError("invalid timeline")
    raw=z["first_fix"]
    expected=raw
    if mode==1:
        expected=-1
    if mode==3:
        expected=raw+1 if 0<=raw<end else -1
    if z["feed"]!=expected:
        raise ValueError("incorrect first delivery")
    if mode==0 and any(z[k]!=-1 for k in s.METRICS):
        raise ValueError("full observation is its own reference")
    if mode in (1,3) and z["input"]!=raw:
        raise ValueError("mistimed intervention")
    if z["input"]>=0 and (raw<0 or z["input"]<raw):
        raise ValueError("no incoming fix")
    for name in ("choice","obs"):
        if z[name]>=0 and z[name]%2:
            raise ValueError("not a policy tick")
    for name in s.METRICS[1:]:
        if z[name]>=0 and (not 0<=z["input"]<=z[name] or 0<=z["wire"]<z[name]):
            raise ValueError("event outside the common trajectory")
    if z["wire"]<0:
        if any(z[k]!=ref[k] for k in SPATIAL):
            raise ValueError("different motion without an input change")
        if any(z[k]!=-1 for k in ("arm_skill","ref_skill","arm_slot","ref_slot","ref_x","ref_y","arm_x","arm_y")):
            raise ValueError("spurious divergence evidence")
    else:
        if z["wire"]*30>=ref["steps"] or (z["ref_x"],z["ref_y"])==(z["arm_x"],z["arm_y"]):
            raise ValueError("invalid wire divergence")
        for key in ("arm","ref"):
            if abs(z[key+"_x"])+abs(z[key+"_y"])>650:
                raise ValueError("wheel budget exceeded")
            if not -1<=z[key+"_skill"]<12 or not -1<=z[key+"_slot"]<32:
                raise ValueError("invalid skill or anchor")


def count(rows):
    report=summary(rows,s.ARMS)
    for i,name in enumerate(s.ARMS):
        a=[r[name] for r in rows]
        events=[r for r in a if r["wire"]>=0]
        lag=[(r["wire"]-r["input"])*150 for r in events]
        # Each difference is measured at most once, before motion can diverge.
        report[name].update(first_differences={k:sum(r[k]>=0 for r in a) for k in s.METRICS},
            used_any=sum(r["feed"]>=0 for r in a),same_tick=lag.count(0),
            conditional_median_ms=float(np.median(lag)) if lag else None,
            risk_games=sum(r["risk_ticks"]>0 for r in a),
            press600=sum(r["press_peak"]>=120 for r in a),
            wins_without_alert=sum(r["won"] and r["alerts"]==0 for r in a),
            wins_without_risk=sum(r["won"] and r["risk_ticks"]==0 for r in a),
            wire_without_choice=sum(r["choice"]<0 for r in events),
            wire_without_route=sum(r["route"]<0 for r in events),
            differing_skill_at_wire=sum(r["ref_skill"]!=r["arm_skill"] for r in events),
            wire_delta_ge100=sum((r["arm_x"]-r["ref_x"])**2+(r["arm_y"]-r["ref_y"])**2>=10000 for r in events),
            outcome_flips=sum(r[name]["winner"]!=r[s.ARMS[i//4*4]]["winner"] for r in rows),
            wire_skills=dict(Counter(f'{r["ref_skill"]}/{r["arm_skill"]}' for r in events)))
    return report


def scores(root):
    meta=protocol(root)
    rows,keys=[],[]
    for d,b,group in s.batches():
        path=verify_file(root,meta,f"{d}_{b}.csv")
        for key,r in zip(group,load_batch(path,d,group,s.ARMS),strict=True):
            if not all(z["valid"] for z in r.values()):
                continue
            check_fix_times(r)
            if len({z["dr"] for z in r.values()})!=1 or (d=="fixed" and r["lag"]["dr"]):
                raise ValueError("unmatched latency")
            for i,name in enumerate(s.ARMS):
                check_arm(r[name],r[s.ARMS[i//4*4]],i%4)
            keys.append((d,*key))
            rows.append(r)
    if not keys or len(keys)!=len(set(keys)):
        raise ValueError("invalid sample")
    n=sum(len(group) for _,_,group in s.batches())
    def split(column):
        return {v:count([r for k,r in zip(keys,rows,strict=True) if k[column]==v])
                for v in sorted({k[column] for k in keys})}
    return dict(starts=n,invalid=n-len(rows),boards=len({k[1] for k in keys}),
                totals=count(rows),domain=split(0),role=split(2),
                paired={a+"_vs_"+b:compare(keys,rows,a,b) for a,b in s.PAIRS})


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
    elif out.exists() and s.read(out)!=result:
        raise ValueError("saved results differ")
    print(result["boards"],result["starts"],result["invalid"])
    print(result["paired"])
    for name in s.ARMS:
        z=result["totals"][name]
        print(name,z["wins"],z["draws"],z["alerts"],z["risk_games"],z["press600"],z["first_differences"])
