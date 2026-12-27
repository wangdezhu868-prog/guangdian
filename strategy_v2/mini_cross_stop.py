"""Probe the wait for visual confirmation with an already moving Mini.

Scalar straight-line sensitivity only. Mirrors the project's GMR target
update and unconstrained body drive, not the contact physics or a vehicle log.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

from hardware_v3.electronics.gmr import smooth,decode_axis
from strategy_v2 import mini_reach as r


@lru_cache(None)
def brake(entry,arrival_ms,wait_ms,scale):
    if entry not in (150,300,450,648) or arrival_ms not in (10,160) or wait_ms not in (150,300):
        raise ValueError("unknown stop profile")
    if scale not in (.8,1.,1.15):
        raise ValueError("unknown drive")
    u=decode_axis(entry)
    x,v=0.,float(u)
    history=[x]
    for ms in range(0,wait_ms,5):
        if ms%10==0:
            u=smooth(u,decode_axis(entry if ms<arrival_ms else 0))
        a=max(-1.8*scale,min(1.8*scale,(float(u)-v)/.035))
        v+=a*.005
        x+=v*5.  # m/s to mm per 5 ms
        history.append(x)
    return tuple(history),v*1000.


def overlap_before(history,gap,y,v,a,age,pad):
    # Exact lateral extrema on the interval where the fixed X line is
    # reachable. X follows the linearly interpolated 5 ms sample positions.
    if gap-history[-1]>pad:
        return False
    start=age
    if gap>pad:
        i=next(i for i,x in enumerate(history) if x>=gap-pad)
        u=(gap-pad-history[i-1])/(history[i]-history[i-1])
        start+=(i-1+u)*.005
    end=age+(len(history)-1)*.005
    samples=[start,end]
    if a and start<-v/a<end:
        samples.append(-v/a)
    lat=[r.position(y,v,a,t) for t in samples]
    return min(lat)<=pad and max(lat)>=-pad


def report():
    groups={}
    for missing in (False,True):
        wait=300 if missing else 150
        fixtures=[]
        for y in range(240,391,15):
            for v in range(150,601,50):
                pair=r.approach(y,v,missing)
                if pair:
                    fixtures.append((y,v,pair[0]))
        data=[]
        for entry in (150,300,450,648):
            for arrival in (10,160):
                for scale in (.8,1.,1.15):
                    path,residual=brake(entry,arrival,wait,scale)
                    z=Counter(before_294=0,before_328=0,allowed=0,already_overlap=0,
                              restored_clear=0,restored_overlap=0)
                    for y,v,row in fixtures:
                        gap=1938.-row["car"][0]
                        delayed=dict(row,car=[row["car"][0]+path[-1],row["car"][1]],
                                     age_s=row["age_s"]+wait*.001)
                        for a in (-r.ACCEL,-.5*r.ACCEL,0.,.5*r.ACCEL,r.ACCEL):
                            xy=r.position(y,v,a,delayed["age_s"])
                            ok=r.after_fix(delayed,y,xy,missing,12.)
                            hit=overlap_before(path,gap,y,v,a,row["age_s"],294.)
                            z["before_294"]+=int(hit)
                            z["before_328"]+=int(overlap_before(path,gap,y,v,a,row["age_s"],328.))
                            if ok:
                                # A post-hoc hit is recorded, never used to veto a decision.
                                safe,risk=r.future(delayed,y,v,a)
                                z.update(allowed=1,already_overlap=int(hit),
                                         restored_clear=int(safe and not hit),restored_overlap=int(risk))
                    data.append(dict(entry=entry,arrival_ms=arrival,scale=scale,
                        travel_mm=round(path[-1],3),residual_mm_s=round(residual,3),**z))
        groups["missing" if missing else "held"]=dict(wait_ms=wait,branches=5*len(fixtures),rows=data)
    return groups


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--save",type=Path)
    args=p.parse_args()
    data=report()
    if args.save:
        with args.save.open("x",encoding="utf8",newline="\n") as f:
            json.dump(data,f,allow_nan=False,indent=2)
            f.write("\n")
    for phase,group in data.items():
        print(phase,group["branches"])
        for row in group["rows"]:
            if row["scale"]==1.:
                print(*[row[k] for k in ("entry","arrival_ms","travel_mm","residual_mm_s",
                            "before_328","before_294","allowed","already_overlap","restored_overlap")])
