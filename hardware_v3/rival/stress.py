"""Synthetic keypoint tracks; no image model, I/O, motion policy or motors."""
from collections import Counter
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .rig import ideal_calibrations, plane_to_pixel
from .tracker import RivalTracker, _rotation


def stats(values):
    if not values:
        return None
    q = np.quantile(values, [.50,.95])
    return dict(n=len(values),p50=round(float(q[0]),2),p95=round(float(q[1]),2),
                rmse=round(float(np.mean(np.square(values))**.5),2))


def world(t):
    # Drives one full field-side circuit every ~12 s, with lateral slaloms.
    p = np.array([1500.+72*np.sin(.73*t),1000.+57*np.sin(.57*t),6*np.sin(.36*t)])
    a = .52*t+.12*np.sin(1.47*t)
    da = .52+.12*1.47*np.cos(1.47*t)
    target = np.array([1500.+810*np.cos(a),1000.+705*np.sin(a)])
    vel = da*np.array([-810*np.sin(a),705*np.cos(a)])
    return p, target, vel


def run(mode, seed=773, frames=2400, fps=20, sigma_accel=1300.):
    tr=RivalTracker(ideal_calibrations(plane_z_mm=17.),sigma_accel=sigma_accel)
    matrices={cam:plane_to_pixel(cam) for cam in tr.cameras}
    rng=np.random.default_rng(seed)
    events=Counter()
    raw=[];corrected=[];filtered=[];speed=[];diff=[];all_single=[]
    prev=None
    outages=[]
    no_fix=0
    for i in range(frames):
        t=i/fps
        pose,truth,velocity=world(t)
        measured_pose=pose+rng.normal(size=3)*[12,12,.9]
        anchor=truth.copy()
        true_origin=truth-pose[:2]
        axis=np.zeros(2)
        j=int(np.argmax(abs(true_origin)))
        axis[j]=np.sign(true_origin[j])
        if mode=="near_face": anchor-=147*axis
        local=_rotation(-pose[2])@(anchor-pose[:2])
        detections=[]
        outage=i%400 in range(242,256)
        if outage: events["forced_outage_frames"]+=1
        for cam,H in matrices.items():
            p=H@[local[0],local[1],1.]
            if p[2]<=0: continue
            u,v=p[:2]/p[2]
            if not (3<=u<317 and 3<=v<189): continue
            events["in_frame_keypoints"]+=1
            if outage or rng.random()<.13: continue
            uv=np.array([u,v])+rng.normal(size=2)*1.5
            if rng.random()<.055:
                uv+=rng.normal(size=2)*32
                events["spurious"]+=1
            d=dict(camera=cam,time_s=t,confidence=.94,contact_confidence=.91,
                   contact_type=mode,contact_uv=uv,image_size_px=[320,192])
            if mode=="near_face":
                # Known depth and face orientation, not inferred by the tracker.
                d.update(half_depth_mm=147.,normal_cw_deg=float(np.degrees(np.arctan2(*axis[::-1]))))
            detections.append(d)
        jitter=rng.random()
        now=t+(.32 if jitter<.015 else .025)
        # Delayed frame arrives out of order. Never reverse the processing clock.
        if now<tr.now: now=tr.now
        if now-t>=tr.max_age: events["stale_groups"]+=1
        if len(detections)>1: events["two_view_input"]+=1
        if detections: events["input_groups"]+=1
        ms={}
        for d in detections:
            try:
                ms[d["camera"]]=tr.cameras[d["camera"]].project(d,measured_pose)
            except ValueError:
                continue
        if ms:
            first=next(iter(ms.values()))
            all_single.append(np.linalg.norm(first.xy-truth))
        fix=tr.update(detections,lambda ts: measured_pose if ts==t else None,now)
        if fix is None:
            no_fix+=1
            continue
        if no_fix: outages.append(no_fix/fps)
        no_fix=0
        if fix.time_s!=t or now-t>=tr.max_age or outage:
            events["bad_publication"]+=1
        assert fix.time_s==t and now-t<tr.max_age and not outage
        if len(fix.cameras)>1: events["fused_groups"]+=1
        # Fixed camera order for single-view baseline, identical accepted times.
        first=next(iter(ms.values()))
        raw.append(np.linalg.norm(first.anchor_xy-truth))
        corrected.append(np.linalg.norm(first.xy-truth))
        filtered.append(np.linalg.norm(np.array(fix.xy)-truth))
        if prev is not None and t-prev[0]<.45:
            diff.append(np.linalg.norm((first.xy-prev[1])/(t-prev[0])-velocity))
            speed.append(np.linalg.norm(np.array(fix.velocity)-velocity))
        prev=t,first.xy
    if no_fix: outages.append(no_fix/fps)
    return dict(mode=mode,seed=seed,frames=frames,fps=fps,sigma_accel=sigma_accel,events=dict(events),
                confirmed_fraction=round(len(filtered)/frames,4),
                gap_max_s=max(outages,default=0),expired_or_extrapolated_published=events["bad_publication"],
                rejected=dict(tr.rejected),single_all_projectable_mm=stats(all_single),
                paired_mm=dict(raw_anchor=stats(raw),corrected_single=stats(corrected),
                               filtered=stats(filtered)),
                paired_mm_s=dict(two_frame_difference=stats(diff),filtered=stats(speed)))


def reversals(sigma_accel, seed=774, fps=20, cycles=36):
    """Worst-case instantaneous lateral switches. Measure two-hit sign lag."""
    tr=RivalTracker(ideal_calibrations(),sigma_accel=sigma_accel)
    H=plane_to_pixel()
    rng=np.random.default_rng(seed)
    pose=np.array([1000.,1000.,0.])
    errors=[];speeds=[];lags=[];reacquired=0
    frames=cycles*fps
    for j in range(cycles):
        sign=1 if j%2==0 else -1
        onset=None
        previous=None
        for k in range(fps):
            t=j+k/fps
            truth=np.array([800.,sign*(k/fps-.5)*800.])
            p=H@[truth[0],truth[1],1.]
            uv=p[:2]/p[2]+rng.normal(size=2)*1.5
            measured=pose+rng.normal(size=3)*[12,12,.9]
            row=dict(camera="front",time_s=t,contact_type="center",confidence=.94,
                     contact_confidence=.91,contact_uv=uv,image_size_px=[320,192])
            f=tr.update([row],lambda _:measured,t+.025)
            if f is None:
                previous=None
                continue
            errors.append(np.linalg.norm(np.array(f.xy)-pose[:2]-truth))
            speeds.append(np.linalg.norm(np.array(f.velocity)-[0.,sign*800.]))
            correct=sign*f.velocity[1]>200.
            if onset is None and correct and previous:
                onset=k/fps+.025
            previous=correct
        if j and onset is not None:
            reacquired+=1
            lags.append(1000*onset)
    return dict(mode="instant_reversals_800_mm_s",seed=seed,frames=frames,fps=fps,
                sigma_accel=sigma_accel,confirmed_fraction=round(len(errors)/frames,4),
                reversals=cycles-1,recovered_in_1s=reacquired,lag_ms=stats(lags),
                position_mm=stats(errors),velocity_mm_s=stats(speeds),rejected=dict(tr.rejected))


if __name__=="__main__":
    cv2.setNumThreads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=[run(mode) for mode in ("center","near_face")]
    result.append(run("center",sigma_accel=4500.))
    result.extend(reversals(a) for a in (1300.,4500.))
    report=json.dumps(result,indent=2,allow_nan=False)
    if args.output:
        args.output.write_text(report+"\n",encoding="utf8")
    print(report)
