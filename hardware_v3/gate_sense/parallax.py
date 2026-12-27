"""Optional static-piece height veto from a lateral out-and-back observation.

Assumption: a stationary isolated target and one calibrated lens, not a live push.
Estimate the scale error made by projecting a raised top onto the z=17 mm plane.
"""
from __future__ import annotations
from pathlib import Path
from collections import Counter
import argparse
import math
import numpy as np
from .geometry import to_world
from hardware_v3.field.session import write


def _estimate(camera,xy,height):
    u=camera-camera.mean(0)
    v=xy-xy.mean(0)
    if np.sum(u*u)<1.: raise ValueError("degenerate baseline")
    beta=-float(np.sum(u*v)/np.sum(u*u))
    if not -.5<beta<.5: raise ValueError("inconsistent parallax")
    error=np.linalg.norm(v+beta*u,axis=1)
    # q = X + beta (X-C) where beta=(z-17)/(H-z).
    z=(17.+beta*height)/(1.+beta)
    return z,float(np.sqrt(np.mean(error**2)))


def assess(rows,pose_at,centers_xyz,now):
    """Input chronological rows from GateObserver for one ID, no interpolated pieces."""
    def reject(reason): return dict(status="unknown",reason=reason)
    if len(rows)<18: return reject("few_observations")
    key=rows[0]["view"]
    first=rows[0]
    if (not first["label"] or any(r["view"]!=key or r["track"]!=first["track"] or
            r["label"]!=first["label"] or r["state"]!="inside" for r in rows)):
        return reject("ambiguous_identity")
    c=np.asarray(centers_xyz[key],float)
    if c.shape!=(3,) or not np.isfinite(c).all() or not 150<c[2]<=300 or max(abs(c[:2]))>150:
        raise ValueError("lens origin must be measured")
    ts=np.asarray([r["time_s"] for r in rows],float)
    if (not np.isfinite(ts).all() or not (ts[0]>=0 and 0<=now-ts[-1]<.15)
            or min(np.diff(ts))<=0. or max(np.diff(ts))>.18 or ts[-1]-ts[0]>3.5):
        return reject("stale_or_gapped")
    poses=[pose_at(t) for t in ts]
    if any(p is None or np.shape(p)!=(3,) or not np.isfinite(p).all() for p in poses):
        return reject("missing_pose")
    camera=np.array([to_world(p,c[:2]) for p in poses])
    xy=np.asarray([r["xy_mm"] for r in rows],float)
    if xy.shape!=camera.shape or not np.isfinite(xy).all(): return reject("invalid_points")
    span=np.linalg.norm(camera-camera[0],axis=1)
    turn=int(span.argmax())
    if (turn<7 or turn>len(rows)-8 or span[turn]<260. or span[-1]>40.):
        return reject("need_out_and_back")
    try:
        z,rms=_estimate(camera,xy,c[2])
        a,_=_estimate(camera[:turn+1],xy[:turn+1],c[2])
        b,_=_estimate(camera[turn:],xy[turn:],c[2])
    except ValueError:
        return reject("motion")
    if rms>10. or abs(a-b)>6. or math.dist(xy[0],xy[-1])>20.:
        return reject("motion_or_drift")
    status="raised_veto" if z>=28. else "plane_consistent" if 12.<=z<=22. else "unknown"
    return dict(status=status,top_z_mm=float(z),residual_rms_mm=rms,
                baseline_mm=float(span[turn]),first_z_mm=float(a),return_z_mm=float(b))


def simulated(seed,z,*,sigma=4.,drift=False,moving=False):
    # Camera y goes 320 mm and back over 2 s. A 240-mm-high camera is 116 mm
    # forward of the vehicle center. Synthetic poses are keyed by exposure time.
    poses={}
    origin=(116.,0.,240.)
    path=np.r_[np.linspace(840.,1160.,21),np.linspace(1144.,840.,20)]
    rng=np.random.default_rng(seed)
    rows=[]
    for i,y in enumerate(path):
        t=.05*i
        vehicle=(750.,y,180.)
        camera=to_world(vehicle,origin[:2])
        point=np.array([214.,960.+(i*2.5 if moving else 0.)])
        projected=camera+(point-camera)*(240.-17.)/(240.-z)
        # A correlated odometric bias is deliberately confounded with height.
        err=.0825*(y-1000.) if drift else 0.
        poses[t]=(750.,y+err,180.)
        obs=projected+rng.normal(0,sigma,size=2)+[0.,err]
        rows.append(dict(time_s=t,view="front",track=1,label=("red","rook"),
                         state="inside",xy_mm=obs.tolist()))
    return rows,poses.get,{"front":origin},2.04


def experiment():
    stats={}
    for key,z,kwargs in [("floor",17.,{}),("raised",34.,{}),("noisy",34.,dict(sigma=9.)),
                         ("correlated_drift",34.,dict(drift=True)),("moving",17.,dict(moving=True))]:
        counts=Counter()
        for seed in range(200):
            proof=assess(*simulated(54200+seed,z,**kwargs))
            counts[proof["status"]]+=1
        stats[key]=dict(counts)
    return dict(source="synthetic",seeds=200,first_seed=54200,results=stats,
                warning="Plane consistency does not certify table contact. Correlated drift can mimic height.")


if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--out",type=Path,required=True)
    result=experiment()
    write(cmd.parse_args().out,result)
    print(result)
