"""Offline set-based crossing checks. No changes to the default policy.

Inspired by CommonRoad SPOT's speed- and acceleration-bounded occupancy
models. Work in field coordinates, mm and seconds, no road constraints.
"""
from argparse import ArgumentParser
from collections import Counter
import json
import math
from pathlib import Path
from strategy_v2 import mini_corridor as geo


H=.28
DT=.005
SPEED=720.            # arena_v2.DomainRandomizationConfig.max_speed_max
ACCEL=1800.*1.15     # arena_v2 drive acceleration, upper drive_scale


def interval(x,y,gap,a,b,error,accel=ACCEL,speed=SPEED):
    """Outer interval over [a,b] seconds since last sample y, measured after x."""
    if not all(map(math.isfinite,(x,y,gap,a,b,error,accel,speed))) or not (
            0.<gap<=.450001 and 0.<=a<=b and min(error,accel,speed)>=0.):
        raise ValueError("invalid samples or bounds")
    if abs(y-x)>speed*gap+2*error+1.e-6:
        raise ValueError("samples exceed assumed speed limit")
    v=(y-x)/gap
    # Error of the final velocity relative to the measured secant. Integrate
    # a bounded acceleration over the last gap, then propagate to time b.
    radius=error+b*(2*error/gap+.5*accel*gap)+.5*accel*b*b
    raw=error+speed*b
    return y+max(-raw,min(v*a,v*b)-radius),y+min(raw,max(v*a,v*b)+radius)


def permit(me,direct,tau,previous,anchor,gap,age,error=0.,pad=328.):
    """Conservative veto for a candidate restoration on a single fixed segment."""
    if previous is None or anchor is None:
        return False
    if (not all(map(math.isfinite,(*me,*direct,*previous,*anchor,tau,gap,age,error,pad)))
        or any(len(p)!=2 for p in (me,direct,previous,anchor))
        or not (0<gap<=.450001 and 0<=age<=.450001 and 0<tau<=.280001 and error>=0 and pad>=294.)):
        return False
    if any(abs(x-y)>SPEED*gap+2*error+1.e-6 for x,y in zip(previous,anchor)):
        return False
    for i in range(56):
        a,b=i*DT,(i+1)*DT
        start=geo.add(me,direct,min(a,tau))
        end=geo.add(me,direct,min(b,tau))
        for j in range(2):
            lo,hi=interval(previous[j],anchor[j],gap,age+a,age+b,error)
            if max(start[j],end[j])+pad+error<lo or min(start[j],end[j])-pad-error>hi:
                break
        else:
            return False
    return True


def position(y,v,a,t):
    """Lateral motion at constant acceleration with saturation at +/- SPEED."""
    if a==0:
        return y+v*t
    until=min(t,(math.copysign(SPEED,a)-v)/a)
    return y+v*until+.5*a*until**2+(t-until)*(v+a*until)


def future(row,y,v,acceleration):
    """Exact closest coordinate gaps for the axis-aligned approach fixture.

    X gap decreases linearly while the rival moves on a fixed X line.
    Over the times when X overlaps, check the whole interval in Y, including
    an internal velocity reversal. The target is beyond the horizon.
    """
    x,y0=row["car"][:2]
    speed,side=row["direct"]
    age=row["age_s"]
    if row["tau"]!=H or speed<=0 or side!=0:
        raise ValueError("fixture requires straight approach")
    def overlap(pad):
        lo=max(0.,(1938.-x-pad)/speed)
        if lo>H:
            return False
        t=[age+lo,age+H]
        if acceleration and t[0]<-v/acceleration<t[1]:
            t.append(-v/acceleration)
        lateral=[1000.+position(y,v,acceleration,u)-y0 for u in t]
        return min(lateral)<=pad and max(lateral)>=-pad
    return not overlap(328.),overlap(294.)


def approach(y,v,missing):
    """Real CPU command path with the same admitted prefix for all futures."""
    from strategy_v2.mini_cross_demo import _run_controller,new_frame
    samples=[]
    for i in range(11 if missing else 10):
        fresh=new_frame(i)
        fix=(1938.,1000.+y+v*(i-8)*.15) if fresh and 2<=i<=8 else None
        samples.append(((1500.+15*(i-8),1000.),fresh,fix))
    rows=_run_controller("red",(2100.,1000.),samples)
    row=rows[-1]
    if not row["avoid"]:
        return None
    actions=dict(row["choices"])
    for error in (0.,12.,24.):
        actions[f"reach_{int(error)}"]=permit(row["car"][:2],row["direct"],row["tau"],
            rows[7]["car"][2:4],rows[8]["car"][2:4],.15,row["age_s"],error)
    return row,actions


def study():
    report={}
    for missing in (False,True):
        choices={}
        slots=clear=hit=mixed=0
        example=None
        for y in range(240,391,15):
            for velocity in range(150,601,50):
                pair=approach(y,velocity,missing)
                if not pair:
                    continue
                row,actions=pair
                # Freeze commands before scoring independent possible futures.
                cases=[future(row,y,velocity,a) for a in (-ACCEL,-.5*ACCEL,0.,.5*ACCEL,ACCEL)]
                slots+=1
                safe=sum(r[0] for r in cases)
                risk=sum(r[1] for r in cases)
                clear+=safe
                hit+=risk
                mixed+=int(bool(safe and risk))
                if safe and risk and actions["relative"] and not actions["reach_0"] and example is None:
                    example=dict(y=y,v=velocity,age=row["age_s"],actions=actions,branches=cases)
                for name,passed in actions.items():
                    z=choices.setdefault(name,Counter(released=0,clear=0,overlap=0))
                    if passed:
                        z.update(released=5,clear=safe,overlap=risk)
        report["missing" if missing else "held"]=dict(
            attempted=110,triggered=slots,branches=slots*5,clear=clear,overlap=hit,
            mixed=mixed,policies={k:dict(v,missed_clear=clear-v["clear"]) for k,v in choices.items()},
            example=example)
    return report


def after_fix(row,last_y,current_y,missing,error):
    """At the next confirmed fix, decide without access to a future or acceleration."""
    xy=row["car"][:2]
    p=(1938.,1000.+current_y)
    if not missing:
        return permit(xy,row["direct"],row["tau"],(1938.,1000.+last_y),p,.30,0.,error)
    # Reacquisition needs two exposures and must not use the pre-gap velocity.
    # Bound every position by a speed-only square throughout this horizon.
    return not geo.static(xy,p,row["direct"],row["tau"],328.+SPEED*H+2*error)


def rescan():
    """Hold position ideally until the first confirmed pair. Timings are
    conditional on successful reacquisition, not runtime timeout settings.
    """
    out={}
    for missing in (False,True):
        wait=.30 if missing else .15
        slots=0
        z={str(e):Counter(released=0,clear=0,overlap=0,original_clear=0,late_loss=0) for e in (0,12,24)}
        total=Counter(clear_before=0,clear_after=0,overlap_after=0)
        for y in range(240,391,15):
            for v in range(150,601,50):
                pair=approach(y,v,missing)
                if not pair:
                    continue
                row=pair[0]
                slots+=1
                delayed=dict(row,age_s=row["age_s"]+wait)
                for a in (-ACCEL,-.5*ACCEL,0.,.5*ACCEL,ACCEL):
                    current=position(y,v,a,delayed["age_s"])
                    if not -853.<=current<=853.:
                        raise ValueError("reacquisition point outside field")
                    allow={k:after_fix(row,y,current,missing,float(k)) for k in z}
                    old_clear=future(row,y,v,a)[0]
                    clear,risk=future(delayed,y,v,a)
                    total.update(clear_before=int(old_clear),clear_after=int(clear),overlap_after=int(risk))
                    for k,ok in allow.items():
                        if ok:
                            z[k].update(released=1,clear=int(clear),overlap=int(risk),
                                        original_clear=int(old_clear),late_loss=int(old_clear and not clear))
        out["missing" if missing else "held"]=dict(wait_ms=int(wait*1000),branches=slots*5,
                **total,policies={k:dict(val) for k,val in z.items()})
    return out


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--save",type=Path)
    p.add_argument("--rescan",action="store_true")
    args=p.parse_args()
    result=rescan() if args.rescan else study()
    if args.save:
        with args.save.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    for phase,data in result.items():
        print(phase,data)
