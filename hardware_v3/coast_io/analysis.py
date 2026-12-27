"""Reconstruct passive coast and strict goal margins from the offline overhead stream."""
from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import cv2
from scipy.optimize import least_squares
from hardware_v3.stop.log import check
from hardware_v3.stop.overhead import lens_hash
from hardware_v3.field.session import read,write
from .tracking import recover,measure


def margin(xy,front,top,radius):
    x,y=np.moveaxis(np.asarray(xy,float),-1,0)
    return np.minimum.reduce((x-front,front+400.-x,y-top,top+600.-y))-radius


def state(d,error):
    return "in" if d>error else "out" if d < -error else "uncertain"


def goals(cfg,t,xy,pin,final):
    result=[]
    r=cfg["plane"]["radius_mm"]
    o=cfg["optics"]
    error=o["pose_bound_mm"]+o["line_bound_mm"]
    for f in cfg["front_lines_mm"]:
        for y in cfg["top_lines_mm"]:
            d=margin(xy,f,y,r)
            finish=float(margin(final,f,y,r))
            j=np.flatnonzero(d>error)
            hit=int(j[0]) if len(j) else None
            bracket=None
            if hit is not None:
                k=np.flatnonzero(d[:hit]<-error)
                bracket=[int(t[k[-1]]) if len(k) else None,int(t[hit])]
            near=d[pin-1:pin+2]
            initial="in" if near.min()>error else "out" if near.max() < -error else "uncertain"
            result.append(dict(front_mm=f,top_mm=y,at_pin=initial,final=state(finish,error),
                pin_margin_mm=float(d[pin]),final_margin_mm=finish,nominal_strict_in=bool(finish>0),
                observed_in_bracket_ns=bracket,
                entered_after_stop=bool(initial=="out" and state(finish,error)=="in"),
                sampled_in_then_out=bool(hit is not None and state(finish,error)=="out")))
    return result


def fit_free(t,xy,eps):
    """Fit the position trace directly. The plateau has bounded weight and no numeric derivative."""
    u=(t-t[0])*1e-9
    end=np.median(xy[u>=u[-1]-.3],axis=0)
    dr=end-xy[0]
    dist=np.linalg.norm(dr)
    if dist<max(12.,10*eps):return dict(accepted=False,reason="too_little_motion")
    near=np.flatnonzero(np.linalg.norm(xy-end,axis=1)>eps*2)
    cutoff=min(len(u)-1,int(near[-1])+6)
    if len(near)<5:return dict(accepted=False,reason="few_moving_samples")
    angle=np.arctan2(dr[1],dr[0])
    tau0=np.clip(u[near[-1]]*1.2,.04,1.5)
    def pred(z,times):
        x,y,theta,d,tau=z
        q=np.minimum(times/tau,1.)
        return [x,y]+(d*q*(2.-q))[:,None]*np.array([np.cos(theta),np.sin(theta)])
    def residual(z):
        return (pred(z,u[:cutoff+1])-xy[:cutoff+1]).ravel()
    r=least_squares(residual,[*xy[0],angle,dist,tau0],loss="soft_l1",f_scale=max(.15,eps/2),
            bounds=([-100,-100,-10.,0.,.025],[1600.,1100.,10.,1200.,2.5]),x_scale="jac")
    d,tau=r.x[-2:]
    err=np.linalg.norm(pred(r.x,u)-xy,axis=1)
    rate=float(2.*d/tau**2)
    ok=bool(r.success and sum(u<tau)>=6 and tau<u[-1]-.25 and
            max(err)<=max(1.,eps*2) and abs(r.x[2]-angle)<.3 and np.all(r.active_mask==0))
    return dict(accepted=ok,reason=None if ok else "poor_fit_or_no_observed_plateau",
        v_start_mm_s=float(2.*d/tau),a_mm_s2=rate,continuous_a_over_g=rate/9810.,
        fitted_duration_s=float(tau),distance_mm=float(d),heading_deg=float(np.rad2deg(r.x[2])),
        p95_residual_mm=float(np.percentile(err,95)),max_residual_mm=float(max(err)),
        n_moving=int(sum(u<tau)))


def collision(cfg,t,tr,k):
    if cfg["mode"]=="free":return None
    d=k["obstacle"]
    j=int(np.argmin(d))
    eps=cfg["optics"]["rest_jitter_mm"]
    bound=cfg["optics"]["pose_bound_mm"]*(2 if cfg["mode"]=="pair" else 1)
    local_step=max(0.,float(d[max(j-1,0)]-d[j]))
    pair=cfg["mode"]=="pair"
    delta=tr[7][:,:2]-tr[4][:,:2] if pair else -tr[4][:,:2]
    move=float(np.linalg.norm(k["final"][7]-np.median(tr[7][:k["pin"],:2],axis=0))) if pair else None
    separation=float(np.median(d[-10:])-d[j])
    possible=bool(j>k["pin"] and d[j]<=bound+cfg["optics"]["line_bound_mm"]+local_step)
    confirmed=bool(possible and (move if pair else separation)>max(2.*eps,2.*bound))
    result=dict(closest_gap_mm=float(d[j]),closest_ns=int(t[j]),second_travel_mm=move,
                observed_separation_mm=separation,
                evidence="response" if confirmed else "near_unconfirmed" if possible else "no_hit",
                velocity_proxy=None)
    if not confirmed or j<k["pin"]+4 or j+4>=len(t):return result
    n=delta[j]/np.linalg.norm(delta[j]) if pair else np.array([1.,0.])
    # Average relative separation speed over three frames on each side. Do not
    # treat a 33 ms apparent ratio as instantaneous restitution or solver solref.
    def slope(start):
        tt=(t[start:start+3]-t[start])*1.e-9
        return float(np.polyfit(tt,delta[start:start+3]@n,1)[0])
    vi,vo=-slope(j-3),slope(j+1)
    if min(vi,vo)>0 and vo*(t[j+3]-t[j+1])*1.e-9>=2.*eps:
        result["velocity_proxy"]=dict(normal_xy=n.tolist(),approach_mm_s=vi,separation_mm_s=vo,
            apparent_separation_ratio=vo/vi,approximation_only=True)
    return result


def analyze(log,lens,cfg):
    t,tr,quality=recover(log,lens,cfg)
    k=measure(t,tr,cfg)
    pin,j=k["pin"],k["release"]
    xy=tr[4][:,:2]
    final=k["final"]
    step=(t-t[pin])*1.e-9
    report=dict(schema=1,source=cfg["source"],run_id=cfg["run_id"],settings=cfg,offline_only=True,
        raw_sha256=log["raw_sha256"],lens_sha256=lens_hash(lens),quality=quality,clock=log["clock"],
        pin_ns=int(t[pin]),pin_adjacent_ns=[int(t[pin-1]),int(t[pin+1])],
        first_clear_ns=None if j is None else int(t[j]),
        center_at_pin_mm=xy[pin].tolist(),after_stop_xy_mm=(final[4]-xy[pin]).tolist(),
        final_centres_mm={str(key):v.tolist() for key,v in final.items() if key!=6},
        goals={str(i):goals(cfg,t,tr[i][:,:2],pin,final[i]) for i in tr if i!=6},
        collision=collision(cfg,t,tr,k),coast_fit=None,initial_window=None)
    eps=cfg["optics"]["rest_jitter_mm"]
    if j is not None:
        if cfg["mode"]=="free":
            report["coast_fit"]=fit_free(t[j:],xy[j:],eps)
        # Always use exactly the first four verifiably separated samples to
        # initialize a transfer. Later measurements are evaluation targets.
        stop=j+4
        if stop<len(t) and (t[stop-1]-t[j])<=80_000_000 and (
             np.min(k["obstacle"][j:stop])>2*cfg["optics"]["pose_bound_mm"]+1.) and (
             xy[stop-1,0]-xy[j,0]>max(7.,6*eps)):
            report["initial_window"]=[j,stop]
    report["trajectory"]=dict(sample_ns=t.tolist(),seconds_from_pin=step.tolist(),
         id4=tr[4].tolist(),id6=tr[6].tolist(),gap_mm=k["gap"].tolist())
    if 7 in tr:report["trajectory"]["id7"]=tr[7].tolist()
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("log",type=Path)
    for key in ("settings","lens","out"):p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    cv2.setNumThreads(1)
    report=analyze(read(a.log),read(a.lens),read(a.settings))
    write(a.out,report)
    print(report["run_id"],report["after_stop_xy_mm"],report["coast_fit"],report["collision"])
