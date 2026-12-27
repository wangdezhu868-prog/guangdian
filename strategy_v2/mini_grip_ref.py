"""Independent CPU check of the 294 mm force cap and contact-free GMR reversals."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from hardware_v3.electronics import gmr


F=np.float32
MASS=F(1.8)
SCALE=F(.8)
DT=F(.005)
TAU=F(.035)
MODES=("nominal","brake_F","brake_B","brake_L","brake_R","brake_all","drive_all")
PROFILES={"fixed":(.32,.65,1.,1.,.09,1.),"lower":(.32,.55,.75,.8,.09,1.)}
# Body-frame integer requests, already quantized. Both endpoints fit the
# 650 mm/s wheel budget including the commissioning margin.
CASES={
    "forward_to_back":((298,0),(-298,0)),
    "back_to_forward":((-298,0),(298,0)),
    "left_to_right":((0,298),(0,-298)),
    "right_to_left":((0,-298),(0,298)),
    "fast_back":((648,0),(-648,0)),
    "fast_right":((0,648),(0,-648)),
    "diagonal":((324,324),(-324,-324)),
    "brake_and_strafe":((298,0),(-298,300)),
    "small_reverse":((298,0),(-25,0)),
}
STEPS=240
ARCHIVE=Path(__file__).resolve().parent/"results/mini_grip_ref.json"


def pair(values):
    v=np.asarray(values,dtype=F)
    if v.shape!=(2,) or not np.isfinite(v).all():
        raise ValueError("finite planar values required")
    return v


def basis(side):
    if isinstance(side,(bool,np.bool_)) or not isinstance(side,(int,np.integer)) or side not in (0,1):
        raise ValueError("expected arena side 0 or 1")
    return np.array((1,-1) if side==0 else (-1,1),dtype=F)


def norm(v):
    return max(np.sqrt(v[0]*v[0]+v[1]*v[1]),F(1.e-8))


def force(side,velocity,target,dr,mode):
    """Active car only. Inputs in field m/s, after GMR and speed caps. Output qfrc in N."""
    if (isinstance(mode,(bool,np.bool_)) or not isinstance(mode,(int,np.integer))
            or not 0<=mode<len(MODES)):
        raise ValueError("unknown grip mode")
    frame=basis(side)
    params=np.asarray(dr,dtype=F)
    if (params.ndim!=1 or len(params)<4 or not np.isfinite(params).all()
            or min(params[2],params[3])<0):
        raise ValueError("bad DR vector")
    v=pair(velocity)
    error=pair(target)-v
    limit=F(1.8)*params[3]
    acceleration=error*min(F(1.)/TAU,limit/norm(error))
    acceleration[1]*=params[2]
    if mode:
        body=frame*error
        for i in (0,1):
            direction=2*i+(1 if body[i]>0 else 2)
            brake=v[i]*error[i]<0
            if (brake and mode in (direction,5)) or (not brake and mode==6):
                cap=limit*SCALE
                if i==1:
                    cap*=params[2]
                acceleration[i]=min(cap,max(-cap,acceleration[i]))
    return MASS*acceleration


def _speed_cap(raw,dr):
    u=raw.copy()
    lateral=dr[1]*dr[2]
    u[1]=min(lateral,max(-lateral,u[1]))
    return u*min(F(1.),dr[1]/norm(u))


def trace(case,profile,mode,clear,side=0):
    """Start at steady cruise. t=0 is the first MCU tick receiving the swapped command."""
    if case not in CASES or profile not in PROFILES or type(clear) is not bool:
        raise ValueError("unknown reversal fixture")
    frame=basis(side)
    dr=np.asarray(PROFILES[profile],dtype=F)
    before,after=CASES[case]
    prev=np.array([gmr.decode_axis(v) for v in before],dtype=F)*frame
    request=np.array([gmr.decode_axis(v) for v in after],dtype=F)*frame
    smoothed=prev.copy()
    v=np.zeros((STEPS+1,2),dtype=F)
    v[0]=_speed_cap(smoothed,dr)
    u=np.zeros((STEPS,2),dtype=F)
    applied=np.zeros_like(u)
    for k in range(STEPS):
        if k%2==0:
            for i in (0,1):
                pulse=clear and prev[i]*request[i]<0
                smoothed[i]=gmr.smooth(smoothed[i],F(0) if pulse else request[i])
            prev=request
        u[k]=_speed_cap(smoothed,dr)
        applied[k]=force(side,v[k],u[k],dr,mode)
        v[k+1]=v[k]+DT*(applied[k]/MASS)
    # Accumulate displacement from the updated velocities. Return in body axes.
    x=np.vstack((np.zeros(2),np.cumsum(v[1:].astype(float)*5.,axis=0)))
    return dict(target=u*frame,velocity=v*frame,force=applied*frame,mm=x*frame)


def metrics(data,case):
    before,after=map(np.asarray,CASES[case])
    i=int(np.flatnonzero(before*after<0)[0])
    sign=int(np.sign(after[i]))
    def crossed(name):
        t=np.flatnonzero(data[name][:,i]*sign>0.)
        return int(t[0])*5 if len(t) else None
    x=data["mm"]
    return dict(axis=("F","L")[i],target_reversed_ms=crossed("target"),
                velocity_reversed_ms=crossed("velocity"),
                overrun_mm=round(float(np.max(-sign*x[:,i])),4),
                at150_mm=x[30].round(4).tolist(),at300_mm=x[60].round(4).tolist())


def report():
    runs={}
    for p in PROFILES:
        group=runs[p]={}
        for name in CASES:
            item=group[name]={}
            for mode,label in enumerate(MODES):
                entry={}
                for clear,key in ((False,"stock"),(True,"clear")):
                    entry[key]=metrics(trace(name,p,mode,clear),name)
                if any(v["velocity_reversed_ms"] is None for v in entry.values()):
                    raise ValueError("unresolved reversal")
                entry["earlier_ms"]=entry["stock"]["velocity_reversed_ms"]-entry["clear"]["velocity_reversed_ms"]
                entry["less_overrun_mm"]=round(entry["stock"]["overrun_mm"]-entry["clear"]["overrun_mm"],4)
                item[label]=entry
    return dict(schema=1,scope="synthetic_free_motion_from_first_mcu_sample",
                duration_ms=5*STEPS,step_ms=5,sample_ms=10,additional_cap=.8,
                profiles={k:list(v) for k,v in PROFILES.items()},
                body_requests_mm_s={k:[list(u) for u in v] for k,v in CASES.items()},runs=runs)


def main():
    p=ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--save",type=Path)
    group.add_argument("--check",type=Path)
    args=p.parse_args()
    data=report()
    if args.save:
        with args.save.open("x",encoding="utf8",newline="\n") as out:
            json.dump(data,out,allow_nan=False,indent=2)
            out.write("\n")
    if args.check and json.loads(args.check.read_text("utf8"))!=data:
        raise ValueError("reference comparison changed")
    for profile,rows in data["runs"].items():
        for name,m in rows.items():
            print(profile,name,[(key,m[key]["earlier_ms"],m[key]["less_overrun_mm"])
                                for key in ("nominal","brake_all","drive_all")])


if __name__=="__main__":
    main()
