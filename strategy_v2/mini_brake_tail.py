"""Conditional zero-versus-one-sidestep probes. No device or policy writes."""
from __future__ import annotations

from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

from scipy.optimize import brentq
from hardware_v3.electronics.gmr import decode_axis,smooth
from strategy_v2 import mini_reach as r
from strategy_v2.mini_cross_demo import _run_controller,new_frame


ENTRIES = (150,300,450,648)
ACCELS = (-r.ACCEL,-.5*r.ACCEL,0.,.5*r.ACCEL,r.ACCEL)
STEP = r.DT
REST = .5                      # mm/s, half an input velocity quantum
LIMIT = 1000.-294./2           # max lateral centre offset before board edge
RIVAL_X = 1938.


def prefix(entry,missing,y,v):
    """Constant longitudinal velocity ending at the original decision point."""
    k = 10 if missing else 9
    x = 1530. if missing else 1515.
    if entry not in ENTRIES or not 240<=y<=390 or not 150<=v<=600:
        raise ValueError("outside crossing fixture")
    rows=[]
    for i in range(k+1):
        fresh=new_frame(i)
        fix=(RIVAL_X,1000.+y+v*(i-8)*.15) if fresh and 2<=i<=8 else None
        rows.append(((x+entry*(i-k)*.15,1000.),fresh,fix))
    return rows


def fixtures(entry,missing):
    for y in range(240,391,15):
        for v in range(150,601,50):
            rows=_run_controller("red",(2100.,1000.),prefix(entry,missing,y,v))
            row=rows[-1]
            if not row["avoid"]:
                continue
            dx,dy=row["cmd"]
            if dx!=0 or abs(dy)!=380. or row["phase"]!=("missing" if missing else "held"):
                raise ValueError("unexpected stock avoidance or camera phase")
            yield row,y,v,int(dy),any(q["avoid"] for q in rows[:-1])


@dataclass(frozen=True)
class Pathway:
    x: tuple
    y: tuple
    speed: tuple
    rest: int                 # index of the first <= REST sample under terminal zero


@lru_cache(None)
def drive(entry,arrival_ms,scale,side=0):
    """At the same arrival instant either zero, or true sidestep for 150 ms then zero.

    10 ms GMR request smoothing, 5 ms semi-implicit, isotropic free-body
    ArenaV2 drive. Speeds in m/s inside this loop, output in mm and mm/s.
    """
    if (entry not in ENTRIES or arrival_ms not in (10,160) or
            scale not in (.8,1.,1.15) or side not in (-380,0,380)):
        raise ValueError("unknown braking case")
    ux,uy=decode_axis(entry),decode_axis(0)
    vx,vy=float(ux),float(uy)
    x,y,speed=[0.],[0.],[vx*1000.]
    zero_at=arrival_ms+(150 if side else 0)
    rest=None
    for ms in range(0,1000,5):
        if ms%10==0:
            ux=smooth(ux,decode_axis(entry if ms<arrival_ms else 0))
            uy=smooth(uy,decode_axis(side if arrival_ms<=ms<zero_at else 0))
        ex,ey=float(ux)-vx,float(uy)-vy
        gain=min(1./.035,1.8*scale/max(math.hypot(ex,ey),1.e-8))
        vx+=STEP*gain*ex
        vy+=STEP*gain*ey
        x.append(x[-1]+vx*5.)
        y.append(y[-1]+vy*5.)
        speed.append(math.hypot(vx,vy)*1000.)
        if rest is None and ms>=zero_at and speed[-1]<=REST:
            rest=len(speed)-1
    if rest is None or min(x)<0. or max(x)>=408. or max(map(abs,y))>=LIMIT:
        raise ValueError("trajectory out of fixture or stop unresolved")
    return Pathway(tuple(x),tuple(y),tuple(speed),rest)


def wall_time(y,v,a,end):
    """First boundary of the specified rival trajectory, seconds since last fix."""
    if abs(y)>LIMIT or abs(v)>r.SPEED or abs(a)>r.ACCEL or end<0.:
        raise ValueError("invalid rival")
    times=[0.,end]
    if a and 0.<-v/a<end:
        times.insert(1,-v/a)
    for left,right in zip(times,times[1:]):
        end_y=r.position(y,v,a,right)
        if abs(end_y)>LIMIT:
            edge=math.copysign(LIMIT,end_y)
            return brentq(lambda t:r.position(y,v,a,t)-edge,left,right)
    return None


def overlaps(path,gap,y,v,a,age,end,pad=294.):
    """Closed square contact along the piecewise-linear ego path.

    For this fixture ego X never passes the rival. On each 5 ms segment the
    relative Y extrema occur at the ends or where rival and ego Y speeds match.
    """
    if gap<=path.x[-1] or not 0.<=end<=(len(path.x)-1)*STEP:
        raise ValueError("unsupported X overtake or time horizon")
    i=bisect_left(path.x,gap-pad)
    if i>=len(path.x):
        return False
    start=0. if i==0 else STEP*(i-1+(gap-pad-path.x[i-1])/(path.x[i]-path.x[i-1]))
    if start>end+1.e-12:
        return False
    for k in range(max(0,i-1),min(len(path.y)-1,int(end/STEP)+1)):
        left,right=max(k*STEP,start),min((k+1)*STEP,end)
        if left>right+1.e-12:
            continue
        slope=(path.y[k+1]-path.y[k])/STEP
        def offset(t):
            return r.position(y,v,a,age+t)-path.y[k]-slope*(t-k*STEP)
        gaps=[offset(left),offset(right)]
        if a and abs(slope)<r.SPEED:
            turn=(slope-v)/a-age
            if left<turn<right:
                gaps.append(offset(turn))
        if min(gaps)<=pad and max(gaps)>=-pad:
            return True
    return False


def classify(path,gap,y,v,a,age,until,limit):
    """Count a witnessed hit before censoring. Never score an unseen tail as clear."""
    if overlaps(path,gap,y,v,a,age,min(until,limit)):
        return "hit"
    return "unknown" if until>limit+1.e-12 else "clear"


def evaluate(cases,missing,entry,arrival,scale):
    wait_ms=300 if missing else 150
    wait=wait_ms*.001
    i=wait_ms//5
    path=drive(entry,arrival,scale)
    rest=max(wait,path.rest*STEP)
    counts=Counter(branches=0,wait_hit=0,allowed=0,allowed_prior_hit=0,
                   denied=0,denied_prior_hit=0,denied_tail_hit=0,denied_clear=0,
                   denied_unknown_horizon=0,denied_unknown_wall=0)
    paired=Counter(both_hit=0,neither_hit=0,stop_only_hit=0,side_only_hit=0,unknown=0)
    for row,y,v,dy,_ in cases:
        gap=RIVAL_X-row["car"][0]
        age=row["age_s"]
        delayed=dict(row,car=[row["car"][0]+path.x[i],1000.],age_s=age+wait)
        side=drive(entry,arrival,scale,dy)
        common=max(rest,side.rest*STEP)
        for a in ACCELS:
            # Keep the original future window after reacquisition. An earlier
            # wall exit also censors the branch. Neither enters the decision.
            wall=wall_time(y,v,a,age+wait+r.H)
            limit=wait+r.H if wall is None else wall-age
            if limit<wait-1.e-12:
                raise ValueError("reacquisition outside the original field")
            ok=r.after_fix(delayed,y,r.position(y,v,a,age+wait),missing,12.)
            hit=overlaps(path,gap,y,v,a,age,wait)
            counts.update(branches=1,wait_hit=int(hit),allowed=int(ok),denied=int(not ok))
            if ok:
                counts["allowed_prior_hit"]+=int(hit)
            elif hit:
                counts["denied_prior_hit"]+=1
            else:
                tail=classify(path,gap,y,v,a,age,rest,limit)
                if tail=="unknown":
                    counts["denied_unknown_horizon" if wall is None else "denied_unknown_wall"]+=1
                else:
                    counts["denied_tail_hit" if tail=="hit" else "denied_clear"]+=1

            # Separate fixed-action comparison on *all* branches. No selection
            # by the future camera fix. Both arms use exactly the same horizon.
            stop_out,side_out=(classify(p,gap,y,v,a,age,common,limit) for p in (path,side))
            if "unknown" in (stop_out,side_out):
                paired["unknown"]+=1
            elif stop_out==side_out:
                paired["both_hit" if stop_out=="hit" else "neither_hit"]+=1
            else:
                paired["stop_only_hit" if stop_out=="hit" else "side_only_hit"]+=1
    return dict(entry=entry,arrival_ms=arrival,scale=scale,
                wait_mm=round(path.x[i],4),wait_mm_s=round(path.speed[i],4),
                rest_ms=path.rest*5,rest_mm=round(path.x[path.rest],4),
                side_rest_ms=drive(entry,arrival,scale,380).rest*5,
                counts=dict(counts),paired=dict(paired))


def report():
    data=dict(scope="synthetic_axial_crossing",rest_mm_s=REST,
              rival_after_fix_ms=round(1000*r.H),groups={})
    for missing in (False,True):
        group=[]
        for entry in ENTRIES:
            cases=list(fixtures(entry,missing))
            group.append(dict(entry=entry,attempted=110,triggered=len(cases),
                              earlier_avoid=sum(c[-1] for c in cases),
                              rows=[evaluate(cases,missing,entry,arrival,scale)
                                    for arrival in (10,160) for scale in (.8,1.,1.15)]))
        data["groups"]["missing" if missing else "held"]=group
    return data


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--save",type=Path)
    args=p.parse_args()
    data=report()
    if args.save:
        with args.save.open("x",encoding="utf8",newline="\n") as f:
            json.dump(data,f,allow_nan=False,indent=2)
            f.write("\n")
    for phase,group in data["groups"].items():
        for e in group:
            print(phase,e["entry"],e["triggered"],e["earlier_avoid"])
            for row in e["rows"]:
                z=row["counts"]
                if row["scale"]==1. or z["denied_tail_hit"]:
                    print(row["arrival_ms"],row["scale"],row["rest_ms"],
                          z["denied"],z["denied_prior_hit"],z["denied_tail_hit"],
                          z["denied_unknown_horizon"],z["denied_unknown_wall"],row["paired"])
