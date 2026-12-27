"""Training and audit rows. Only obs_* and horizon_s are causal features.

The bench-only future trajectory, motion labels and forecasts are separated
explicitly. No sample obtains a fresh sensor timestamp during interpolation.
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from .geometry import gaps
from .log import check,HORIZONS


def window_label(ref,times,dist,start,end,spatial):
    # Simultaneous samples inside the requested window, accounting for clock
    # uncertainty at both endpoints. A discrete near miss can certify a positive
    # label. A negative label additionally needs a justified speed bound.
    reserve=ref.quality["reserve_mm"]
    unc=ref.max_error_ms*.001
    inside=(times>=start+unc)&(times<=end-unc)
    upper=float(dist[inside].min()+spatial) if inside.any() else None
    lower=None
    bound=ref.quality.get("relative_edge_speed_bound_mm_s")
    if bound is not None:
        left=max(0,int(times.searchsorted(start,side="right"))-1)
        right=min(len(times),int(times.searchsorted(end))+1)
        tt=times[left:right]
        if len(tt)>=2 and tt[0]<=start and tt[-1]>=end:
            lower=float(dist[left:right].min()-spatial-(.5*np.diff(tt).max()+unc)*bound)
    near=None
    if upper is not None and upper<=reserve: near=1
    elif lower is not None and lower>reserve: near=0
    return lower,upper,near


def pairs(report,ref,s):
    check(ref.with_dummy and s["camera"],"need a dummy and onboard camera frames")
    times=np.intersect1d(ref.poses["own"][0],ref.poses["dummy"][0])
    check(len(times)>1,"missing simultaneous observations")
    dist=gaps(ref.at(times),ref.at(times,"dummy"),*ref.sizes)
    labels=report["clearance"]["footprint_error_mm"]
    forecasts={r["anchor_ns"]:r for r in s["forecast"]}
    ready={r["ready_ns"] for r in s["camera"]}
    for anchor in sorted(ready|set(forecasts)):
        if not ref.start<=anchor<ref.end: continue
        # For identical completion times, prefer the most recent valid exposure.
        last=next((v for v in reversed(s["camera"]) if v["ready_ns"]<=anchor and
                   v["opponent_mm"] is not None),None)
        age=None if last is None else (anchor-last["sensor_ns"])*1.e-6
        ok=age is not None and age<=ref.quality["max_prediction_age_ms"]
        xy=last["opponent_mm"] if ok else [None,None]
        vel=last["velocity_mm_s"] if ok and last["velocity_mm_s"] is not None else [None,None]
        f=forecasts.get(anchor)
        pred={} if f is None else {float(k):v for k,v in f["positions_mm"].items()}
        for h in HORIZONS:
            end=anchor+round(h*1.e9)
            if end>ref.end: continue
            t,u=ref.seconds(anchor),ref.seconds(end)
            x,y=ref.at(u,"dummy")[:2]
            low,high,near=window_label(ref,times,dist,t,u,labels)
            active=h in pred and f["ready_ns"]<end
            px,py=pred[h] if active else (None,None)
            yield dict(source=report["source"],setup_id=report["setup_id"],run_id=report["run_id"],
               anchor_ns=anchor,horizon_s=h,audit_end_ns=end,
               audit_last_sensor_ns=None if last is None else last["sensor_ns"],
               audit_last_ready_ns=None if last is None else last["ready_ns"],
               obs_valid=int(ok),obs_age_ms=age,obs_x_mm=xy[0],obs_y_mm=xy[1],
               obs_vx_mm_s=vel[0],obs_vy_mm_s=vel[1],
               label_x_mm=x,label_y_mm=y,label_min_lower_mm=low,label_min_upper_mm=high,
               label_within_reserve=near,audit_reserve_mm=ref.quality["reserve_mm"],
               audit_model_requested=int(h in pred),audit_model_usable=int(active),
               audit_model_ready_ns=f["ready_ns"] if h in pred else None,
               audit_model_x_mm=px,audit_model_y_mm=py)


def save_pairs(path,report,ref,s):
    rows=list(pairs(report,ref,s))
    check(rows,"no complete horizon")
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
