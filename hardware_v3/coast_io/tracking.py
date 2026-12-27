"""Rectified ID4 and ID7 disc centres plus ID6 sled. All times stay in the top camera clock."""
from __future__ import annotations
import math
from collections import Counter
import numpy as np
from hardware_v3.stop.overhead import Bench,marks,GROUND,lens_hash
from hardware_v3.stop.log import stamp,CLOCK,check


def valid_num(x,lo,hi):
    return type(x) in (float,int) and math.isfinite(x) and lo<=x<=hi


def config(cfg):
    check(cfg["schema"]==1 and cfg["mode"] in ("free","wall","pair") and
         cfg["source"] in ("pi","synthetic") and cfg["split"] in ("fit","holdout") and
         all(type(cfg[k]) is str and cfg[k].strip() for k in ("run_id","setup_id","surface","piece_id")),
         "experiment, split and unique sample information")
    for key in ("front_lines_mm","top_lines_mm"):
        values=cfg[key]
        check(type(values) is list and 0<len(values)<=30 and all(valid_num(v,0.,1500.) for v in values)
              and len(values)==len(set(values)),"goal dimensions")
    optics=cfg["optics"]
    for name,lo,hi in (("minimum_side_px",12.,100.),("max_anchor_error_mm",.01,10.),
             ("max_side_error_mm",.01,6.),("max_exposure_us",1.,5000.),("pose_bound_mm",.01,10.),
             ("line_bound_mm",0.,10.),("rest_jitter_mm",.01,5.)):
        check(valid_num(optics[name],lo,hi),"measure "+name)
    p=cfg["plane"]
    check(valid_num(p["radius_mm"],32.,35.) and valid_num(p["plate_x_mm"],144.,150.),"measured disc and sled")
    check(valid_num(p["wall_x_mm"],985.,1440.) if cfg["mode"]=="wall" else p["wall_x_mm"] is None,
          "wall coordinate does not match mode")
    ids=[4,6]+([7] if cfg["mode"]=="pair" else [])
    for i in ids:
        tag=cfg["id"+str(i)]
        h,b=(6.,50.) if i==6 else (17.,32.)
        off=np.array([4.,-161.] if i==6 else [0.,0.])
        raw=np.asarray(tag["offset_forward_right_mm"])
        check(valid_num(tag["height_mm"],h-3,h+3) and valid_num(tag["black_mm"],b-1.,b+1.)
              and valid_num(tag["yaw_offset_deg"],-360.,360.) and raw.shape==(2,)
              and np.linalg.norm(raw-off)<(6. if i==6 else 3.),"tag geometry")
    return ids


def recover(log,lens,cfg):
    ids=config(cfg)
    check(log["source"]==cfg["source"]==lens["source"] and log["schema"]==1 and log["boot"] and
          log["run_id"]==cfg["run_id"] and log["clock"]==CLOCK and log["complete"] is True and
          log["offline_only"] is True and not lens["reject"] and log["profile"]==lens["profile"] and
          log["camera"]==lens["camera"] and log["lens"]==lens_hash(lens),"wrong camera, clock or run")
    w,h=log["profile"]["size"]
    options=cfg["optics"]
    frames=log["events"]
    check(30<=len(frames)<=4000,"frame count")
    quads=[marks(e,w,h,options["minimum_side_px"]) for e in frames]
    ref=[q for q in quads if set(GROUND)<=set(q)]
    bench=Bench(ref,lens["rectified_K"])
    errors=[]
    samples=[]
    times=[]
    rejects=Counter()
    oldt=last=prev=-1
    skip=0
    for e,q in zip(frames,quads):
        us=e["exposure_us"]
        t=stamp(e["sensor_ns"])
        seq=stamp(e["seq"])
        check(valid_num(us,1,100000.) and oldt<t and last<seq and
              t+round(us*1000)<=stamp(e["received_ns"])<=stamp(e["saved_ns"]) and prev<e["saved_ns"],
              "invalid sequence, exposure or timestamp")
        if last>=0:skip+=seq-last-1
        oldt,last,prev=t,seq,e["saved_ns"]
        err=bench.anchor_error(q)
        if err is None:
            rejects["no_anchor"]+=1
            continue
        errors.append(err)
        if max(err)>options["max_anchor_error_mm"]:
            rejects["anchor_shift"]+=1
            continue
        if us>options["max_exposure_us"]:
            rejects["slow_shutter"]+=1
            continue
        if cfg["mode"]!="pair":check(7 not in q,"unexpected second disc")
        objects=[bench.body(q[k],cfg["id"+str(k)],options["max_side_error_mm"]) if k in q else None for k in ids]
        if None in objects:
            rejects["missing_or_warped_tag"]+=1
            continue
        times.append(t+round(us*500))
        samples.append(objects)
    check(len(times)>=30 and len(times)>=.85*len(frames),"insufficient verified views")
    t=np.asarray(times,dtype=np.int64)
    gaps=np.diff(t)*1e-6
    check(gaps.min()>0 and gaps.max()<=36. and np.median(gaps)<=25.1,"gapped or slow camera")
    tracks={i:np.asarray(samples,float)[:,k,:] for k,i in enumerate(ids)}
    for key,arr in tracks.items():
        arr[:,2]=np.rad2deg(np.unwrap(np.deg2rad(arr[:,2])))
        check(np.isfinite(arr).all() and np.all((arr[:,:2]>0)&(arr[:,:2]<[1500,1000])),
              "outside reference area")
        speed=np.linalg.norm(np.diff(arr[:,:2],axis=0),axis=1)/gaps*1000
        check(max(speed)<3000.,"track jump")
    check(np.max(np.abs(np.diff(tracks[6][:,2])))<10.,"sled tag rotation")
    quality=dict(frames=len(frames),usable=len(times),missed_sequence_numbers=skip,rejected=dict(rejects),
                 median_gap_ms=float(np.median(gaps)),max_gap_ms=float(max(gaps)),
                 max_anchor_and_check_mm=np.max(errors,axis=0).tolist(),
                 bench_xyz_mm=(bench.center*[1.,1.,-1.]).tolist())
    return t,tracks,quality


def spread(xy):
    return np.linalg.norm(xy-np.median(xy,axis=0),axis=1)


def measure(t,tracks,cfg):
    """Reproducible markers of hand stop and separation, not a command timestamp."""
    p=cfg["plane"]
    disc=tracks[4][:,:2]
    plate=tracks[6]
    opts=cfg["optics"]
    eps=opts["rest_jitter_mm"]
    bound=opts["pose_bound_mm"]
    first=t<=t[0]+350_000_000
    last=t>=t[-1]-450_000_000
    check(t[-1]-t[0]>=1_300_000_000,"begin/end at rest")
    final={}
    for key,pts in tracks.items():
        check(max(spread(pts[first,:2]))<=eps and max(spread(pts[last,:2]))<=eps,
              "start or finish not stationary")
        check(np.ptp(pts[last,2])<=12.,"tag still spinning")
        final[key]=np.median(pts[last,:2],axis=0)
    check(final[6][0]-np.median(plate[first,0])>80. and
          np.ptp(plate[:,1])<=10. and max(abs(plate[:,2]))<3. and
          np.min(np.diff(plate[:,0]))>=-2.*eps,"check guide or reversal")
    still=np.linalg.norm(plate[:,:2]-final[6],axis=1)<=eps
    pin=int(np.flatnonzero(~still)[-1])+1
    check(t[pin]-t[0]>.35e9 and t[-1]-t[pin]>.45e9,"trimmed stop")
    delta=disc-plate[:,:2]
    a=np.deg2rad(plate[:,2])
    along=delta[:,0]*np.cos(a)+delta[:,1]*np.sin(a)
    radial=-delta[:,0]*np.sin(a)+delta[:,1]*np.cos(a)
    gap=along-p["plate_x_mm"]-p["radius_mm"]
    # Heading at a long lever arm affects centre-to-plane distance. Use a measured bound.
    margin=2*bound
    close=(abs(gap)<=margin+1.)&(abs(radial)<=140.)&(t<=t[pin]+35_000_000)
    touch=np.flatnonzero(close)
    check(len(touch)>=2 and touch[-1]>=pin-9 and np.median(disc[first,0])+20.<disc[pin,0],
          "no recent push before stop")
    check(gap.min()>=-margin-2.,"plate penetration or bad registration")
    if cfg["mode"]=="pair":
        obstacle=np.linalg.norm(tracks[7][:,:2]-disc,axis=1)-2*p["radius_mm"]
        check(np.max(spread(tracks[7][:pin,:2]))<=eps,"second piece moved before stop")
    elif cfg["mode"]=="wall":
        obstacle=p["wall_x_mm"]-p["radius_mm"]-disc[:,0]
    else:obstacle=np.full(len(t),np.inf)
    check(np.min(obstacle[:pin+1])>margin,"collision before sled stops")
    check(np.min(obstacle)>=-margin-1.,"impossible overlap")
    clear=np.flatnonzero((np.arange(len(t))>=pin)&(gap>margin+1.))
    release=int(clear[0]) if len(clear) else None
    if release is not None and np.min(gap[release:])<margin-1.:
        release=None
    return dict(pin=pin,release=release,final=final,obstacle=obstacle,gap=gap)
