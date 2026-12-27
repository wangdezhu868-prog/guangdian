"""Evaluate the hand-moved dummy in an audited, unpowered hand_dummy run."""
from pathlib import Path
import argparse,json
import numpy as np
from hardware_v3.stop.analysis import replay
from hardware_v3.stop.geometry import rotation
from .measure import require
from .stations import motions

NAMES=("approach","lateral","lateral_full")


def summarize(name,t,measured,origin,uncertainty,observations,clock_bound):
    """Path deviations and first observed reversal. All times in s within one segment."""
    marks=[p for p in motions() if p["test"]==name]
    require(len(marks)==5,"unknown track")
    begin,end=[np.array([marks[i]["ID6_x"],marks[i]["ID6_y"]]) for i in (0,2)]
    length=np.linalg.norm(end-begin)
    axis=(end-begin)/length
    t=np.asarray(t,float)
    q=np.asarray(measured,float)
    require(len(t)>=8 and q.shape==(len(t),3) and np.isfinite(q).all() and
            np.isfinite(t).all() and np.all(np.diff(t)>0) and t[-1]-t[0]>1,
            "invalid samples")
    require(np.isfinite([uncertainty,clock_bound]).all() and 0<uncertainty<length/2 and clock_bound>=0,
            "invalid uncertainty")
    world=rotation(np.deg2rad(origin[2]))
    xy=(q[:,:2]-origin[:2])@world
    along=(xy-begin)@axis
    cross=(xy-begin)@[-axis[1],axis[0]]
    yaw=np.rad2deg(q[:,2])-origin[2]
    peak=int(along.argmax())
    high=float(along[peak])
    # The interval spans all frames indistinguishable from the furthest point
    # at the reference error bound. A long dwell is left unresolved in time.
    band=np.flatnonzero(along>=high-2*uncertainty)
    head=float(np.median(along[t<=t[0]+.5]))
    tail=float(np.median(along[t>=t[-1]-.5]))
    out=dict(plan=name,planned_one_way_mm=float(length),
        start_offset_mm=head,return_offset_mm=tail,peak_offset_mm=high-float(length),
        cross_track_abs_p95_mm=float(np.percentile(abs(cross),95)),
        cross_track_abs_max_mm=float(max(abs(cross))),yaw_abs_max_deg=float(np.max(abs((yaw+180)%360-180))),
        velocity_reversal=None)
    if high-min(head,tail)<=4*uncertainty or band[0]==0 or band[-1]==len(t)-1 or len(band)==len(t):
        out["reason"]="turn_not_resolved"
        return out
    if high-max(head,tail)<=4*uncertainty:
        out["reason"]="no_return"
        return out
    first=float(t[band[0]-1])-clock_bound
    last=float(t[band[-1]+1])+clock_bound
    out.update(turn_near_peak_s=[first,last],observed_travel_mm=high-head)
    # Report the first negative SIGN only after the return is apparent from
    # the overhead samples. It is not a motor response or stability proof.
    seen=[]
    for sensor,ready,v in observations:
        if v is None or sensor<=last or sensor>t[-1] or ready>t[-1]:continue
        require(sensor<=ready and np.isfinite(v).all(),"invalid velocity log")
        if np.dot(v,world@axis)<0:seen.append((ready,sensor))
    if not seen:
        out["reason"]="no_return_velocity_after_turn"
        return out
    ready,sensor=min(seen)
    out["velocity_reversal"]=dict(first_negative_velocity_sensor_s=float(sensor),
        first_negative_velocity_ready_s=float(ready),ready_minus_turn_ms=[(ready-last)*1000,(ready-first)*1000])
    return out


def evaluate(name,body,log,lens,settings):
    report,ref,streams=replay(body,log,lens,settings)
    require(ref.mode=="hand_dummy","approach test only with drive disabled")
    t,q=ref.poses["dummy"]
    keep=(t>=0)&(t<=ref.length)
    seen=[(ref.seconds(r["sensor_ns"]),ref.seconds(r["ready_ns"]),r["velocity_mm_s"]) for r in streams["camera"]]
    values=summarize(name,t[keep],q[keep],np.asarray(ref.cfg["world_from_bench_mm_deg"]),
                     ref.quality["reference_error_mm"],seen,ref.max_error_ms/1000)
    return dict(source=report["source"],run_id=report["run_id"],mode=ref.mode,motion_authorized=False,
                sha256=report["sha256"],clearance=report["clearance"],stationary=report["stationary"],hand=values)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=NAMES)
    for k in ("body","log","lens","settings","out"):p.add_argument("--"+k,type=Path,required=True)
    args=vars(p.parse_args())
    path=args.pop("out")
    result=evaluate(**args)
    with path.open("x",encoding="utf8") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(result["hand"])
