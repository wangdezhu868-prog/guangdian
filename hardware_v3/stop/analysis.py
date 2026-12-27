"""Offline causality, braking and opponent forecasting audit. No motor authority."""
from __future__ import annotations
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from hardware_v3.field.session import quant, read, write
from .geometry import Reference, drift, rotation
from .overhead import extract, lens_hash
from .log import check, load, HORIZONS


def describe(numbers):
    return dict(n=len(numbers), q=quant(numbers))


def delays(stream, first, last):
    return describe([(r[last]-r[first])*1.e-6 for r in stream])


def error(a,b):
    return float(np.linalg.norm(a-b))


def operational(ref,streams):
    names=dict(camera="sensor_ns",feedback="received_ns",tx="sent_ns",forecast="anchor_ns")
    return {k:[v for v in streams[k] if ref.start<=v[ts]<=ref.end] for k,ts in names.items()}


def perception(ref,s):
    camera=s["camera"]
    by_id={r["seq"]:r for r in camera}
    pairs=[(by_id[r["frame_seq"]],r) for r in s["tx"] if r["frame_seq"] in by_id]
    exposure=[r["sensor_ns"] for r in camera]
    fresh=[r for r in camera if r["opponent_mm"] is not None and r["ready_ns"]<=ref.end and
           (r["ready_ns"]-r["sensor_ns"])*1e-6<=ref.quality["max_prediction_age_ms"]]
    last=-1
    times=[ref.start]
    for v in sorted(fresh,key=lambda v:v["ready_ns"]):
        if v["sensor_ns"]>last:
            times.append(v["ready_ns"])
            last=v["sensor_ns"]
    times.append(ref.end)
    return dict(frames=len(camera),missing_seq=(camera[-1]["seq"]-camera[0]["seq"]+1-len(camera)
                if camera else None),observed=sum(r["opponent_mm"] is not None for r in camera),
            sensor_intervals_ms=describe([(b-a)*1.e-6 for a,b in zip(exposure,exposure[1:])]),
            fresh_publications=len(times)-2,
            max_gap_between_fresh_publications_including_edges_ms=max(
                b-a for a,b in zip(times,times[1:]))*1.e-6 if ref.with_dummy else None,
            sensor_to_receive_ms=delays(camera,"sensor_ns","received_ns"),
            receive_to_ready_ms=delays(camera,"received_ns","ready_ns"),
            sensor_to_ready_ms=delays(camera,"sensor_ns","ready_ns"),
            captured_in_window_linked_tx=len(pairs),tx_count=len(s["tx"]),
            ready_to_decision_ms=describe([(c["decision_ns"]-a["ready_ns"])*1.e-6 for a,c in pairs]),
            sensor_to_tx_ms=describe([(c["sent_ns"]-a["sensor_ns"])*1.e-6 for a,c in pairs]),
            decision_to_tx_ms=delays(s["tx"],"decision_ns","sent_ns"))


def opponent(ref,s):
    valid=[v for v in s["camera"] if v["opponent_mm"] is not None]
    available=[]
    residuals=[]
    for v in valid:
        residuals.append(error(v["opponent_mm"],ref.at(ref.seconds(v["sensor_ns"]),"dummy")[:2]))
        if v["ready_ns"]<=ref.end:
            available.append(error(v["opponent_mm"],ref.at(ref.seconds(v["ready_ns"]),"dummy")[:2]))
    result=dict(sensor_error_mm=describe(residuals),ready_hold_error_mm=describe(available),
            model_compute_ms=delays(s["forecast"],"anchor_ns","ready_ns"),by_horizon_s={})
    # Predictions at shared anchors are compared only with observations actually
    # available at anchor time, never future labels or data arriving during inference.
    for h in HORIZONS:
        advance=round(h*1.e9)
        direct=[]
        direct_cv=[]
        direct_late=0
        for v in valid:
            end=v["sensor_ns"]+advance
            if end>ref.end: continue
            if v["ready_ns"]>=end:
                direct_late+=1
                continue
            observed=ref.at(ref.seconds(end),"dummy")[:2]
            base=np.array(v["opponent_mm"])
            direct.append(error(base,observed))
            if v["velocity_mm_s"] is not None:
                direct_cv.append(error(base+h*np.array(v["velocity_mm_s"]),observed))
        outside=late=stale=no_velocity=0
        model=[]
        on_common=[]
        hold=[]
        cv=[]
        for f in s["forecast"]:
            values={float(k):v for k,v in f["positions_mm"].items()}
            if h not in values: continue
            a=f["anchor_ns"]
            end=a+advance
            if end>ref.end:
                outside+=1
                continue
            if f["ready_ns"]>=end:
                late+=1
                continue
            observed=ref.at(ref.seconds(end),"dummy")[:2]
            model.append(error(values[h],observed))
            last=next((r for r in reversed(valid) if r["ready_ns"]<=a),None)
            if last is None or (a-last["sensor_ns"])*1e-6>ref.quality["max_prediction_age_ms"]:
                stale+=1
                continue
            if last["velocity_mm_s"] is None:
                no_velocity+=1
                continue
            base=np.array(last["opponent_mm"])
            extrapolated=base+np.array(last["velocity_mm_s"])*((end-last["sensor_ns"])*1.e-9)
            on_common.append(model[-1])
            hold.append(error(base,observed))
            cv.append(error(extrapolated,observed))
        result["by_horizon_s"][str(h)]=dict(
            all_observations=dict(hold_mm=describe(direct),cv_mm=describe(direct_cv),late=direct_late),
            network_mm=describe(model),outside=outside,late=late,missing_or_stale=stale,
            no_velocity=no_velocity,
            matched=dict(network_mm=describe(on_common),hold_mm=describe(hold),cv_mm=describe(cv),
                network_minus_cv_mean_mm=float(np.mean(np.subtract(on_common,cv))) if cv else None))
    return result


def world_speed(ref,t,u,v):
    return rotation(ref.at(t)[2])@np.array([u,-v])


def stopping(ref,s):
    cfg=ref.quality
    tx=s["tx"]
    marked=[i for i,c in enumerate(tx) if c["brake"]]
    check(len(marked)==1 and marked[0]>0,"mark first sustained zero once")
    j=marked[0]
    event=tx[j]
    t=ref.seconds(event["sent_ns"])
    cmd_time=np.array([ref.seconds(c["sent_ns"]) for c in tx])
    check(np.diff(np.r_[0.,cmd_time,ref.length]).max()*1000<=cfg["max_tx_gap_ms"]+1.e-7,
          "missing command heartbeat")
    check(any(tx[j-1]["body_mm_s"][:2]) and all(not any(c["body_mm_s"]) for c in tx[j:]),
          "brake restart or zero already active")
    start=t-cfg["pre_duration_s"]
    check(start>=0 and t+cfg["rest_duration_s"]<=ref.length,"window too short")
    pre=(cmd_time>=start)&(cmd_time<t)
    check(pre.sum()>=3 and all(any(c["body_mm_s"][:2]) for c,ok in zip(tx,pre) if ok),
          "need a continuous preceding translation")
    # Measure the pre-brake approach direction before any smoothing crosses zero TX.
    tt=ref.grid
    window=cfg["speed_window_s"]
    approach=(tt>=start)&(tt<=t-.5*window)
    check(approach.sum()>=3,"too few approach samples")
    velocity=np.stack([ref.velocity(x) for x in tt])
    initial=np.median(velocity[approach],axis=0)
    norm=float(np.linalg.norm(initial))
    check(norm>3*cfg["rest_speed_mm_s"],"motion too small for this measurement threshold")
    axis=initial/norm
    check(np.min(velocity[approach]@axis)>cfg["rest_speed_mm_s"],"approach direction changed")
    command_errors=[]
    for u,c in zip(cmd_time,tx):
        if start<=u<=t-.5*window:
            command_errors.append(error(world_speed(ref,u,*c["body_mm_s"][:2]),ref.velocity(u)))
    check(len(command_errors)>=2,"insufficient comparable commands")
    feedback=[]
    for r in s["feedback"]:
        state=r["state"]
        check(not state.disabled,"disabled feedback in powered run")
        u=ref.seconds(r["received_ns"])
        if start<=u<=t-.5*window:
            estimate=world_speed(ref,u,state.forward*1000,state.left*1000)
            feedback.append(error(estimate,ref.velocity(u)))
    final=np.median(ref.own[tt>=ref.length-cfg["rest_duration_s"]],axis=0)
    stable=((np.linalg.norm(velocity,axis=1)<=cfg["rest_speed_mm_s"])&
            (np.linalg.norm(ref.own[:,:2]-final[:2],axis=1)<=cfg["stationary_radius_mm"])&
            (abs(np.rad2deg(ref.own[:,2]-final[2]))<=cfg["stationary_yaw_deg"]))
    settled=np.flatnonzero(np.logical_and.accumulate(stable[::-1])[::-1]&(tt>=t))
    check(len(settled) and tt[settled[0]]<=ref.length-cfg["rest_duration_s"],"no sustained rest")
    rest=float(tt[settled[0]])
    def drop(fraction):
        below=(velocity@axis)<=fraction*norm
        idx=np.flatnonzero((tt>=t)&np.logical_and.accumulate(below[::-1])[::-1])
        return None if not len(idx) else float((tt[idx[0]]-t)*1000.)
    def trace(ts):
        if ts is None or ts<ref.start: return None
        u=ref.seconds(ts)
        origin=ref.at(u)[:2]
        offset=ref.own[tt>=u,:2]-origin
        return dict(start_s=u,until_settled_s=rest-u,
            max_advance_mm=float(max(0.,np.max(offset@axis))),
            max_abs_lateral_mm=float(np.max(abs(offset@np.array([-axis[1],axis[0]])))),
            final_advance_mm=float((final[:2]-origin)@axis))
    capture=next((c["sensor_ns"] for c in s["camera"] if c["seq"]==event["frame_seq"]),None)
    return dict(pre_world_mm_s=initial.tolist(),pre_speed_mm_s=norm,
             tx_to_sustained_90pct_ms=drop(.9),tx_to_sustained_50pct_ms=drop(.5),
             pre_tx_error_mm_s=describe(command_errors),pre_feedback_at_receipt_error_mm_s=describe(feedback),
             settled_s=rest,from_tx=trace(event["sent_ns"]),from_decision=trace(event["decision_ns"]),
             from_sensor=trace(capture),sensor_to_first_zero_ms=None if capture is None else
             (event["sent_ns"]-capture)*1e-6,
             linked_sensor_stale=None if capture is None else
             (event["decision_ns"]-capture)*1e-6>cfg["max_prediction_age_ms"])


def replay(body,log,lens,settings):
    header,streams=load(body)
    conf=read(settings)
    check(isinstance(conf.get("setup_id"),str) and conf["setup_id"].strip(),"identify rig, surface, load, speed group")
    raw=extract(read(log),read(lens),conf)
    ref=Reference(header,streams,raw,conf)
    s=operational(ref,streams)
    if ref.mode=="hand_dummy":
        check(not any(any(v["body_mm_s"]) or v["brake"] for v in streams["tx"]),
              "manual dummy trial must not use motion commands")
        check(s["camera"],"no onboard frames")
    if ref.mode=="open_brake":
        check(not any(f["dummy"] is not None for f in raw["events"]),
              "dummy marker detected during no-target run")
    still=None
    if ref.with_dummy:
        key="own" if ref.mode=="hand_dummy" else "dummy"
        d,yaw=drift(getattr(ref,key))
        check(d<=ref.quality["stationary_radius_mm"] and yaw<=ref.quality["stationary_yaw_deg"],
              "stationary subject moved")
        still=dict(subject=key,radius_mm=d,yaw_deg=yaw)
    if "stationary" in header:
        check(ref.mode=="hand_dummy","stationary capture must use hand_dummy")
        expected=np.asarray(header["stationary"]["static_world_pose"],float)
        median=np.median(ref.own,axis=0)
        dyaw=abs((np.rad2deg(median[2])-expected[2]+180.)%360.-180.)
        check(error(expected[:2],median[:2])<=ref.quality["reference_error_mm"] and
              dyaw<=ref.quality["reference_yaw_error_deg"],"static pose differs from overhead benchmark")
        still["onboard"]=header["stationary"]
    report=dict(schema=1,source=header["source"],run_id=header["run_id"],mode=ref.mode,
            setup_id=conf["setup_id"],profile=lens_hash({k:v for k,v in conf.items() if k!="run_id"}),
            sha256={k:sha256(Path(p).read_bytes()).hexdigest() for k,p in
                    dict(body=body,log=log,lens=lens,settings=settings).items()},
            motion_authorized=False,reference=ref.report,overhead=raw["summary"],stationary=still,
            perception=perception(ref,s),opponent=opponent(ref,s) if ref.with_dummy else None,
            clearance=ref.gap_report(),braking=None if ref.mode=="hand_dummy" else stopping(ref,s))
    return report,ref,s


def analyze(body,log,lens,settings):
    return replay(body,log,lens,settings)[0]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("body","log","lens","settings","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--pairs",type=Path,help="optional causal input / future label CSV")
    opts=vars(parser.parse_args())
    out=opts.pop("out")
    pairs=opts.pop("pairs")
    result,ref,s=replay(**opts)
    if pairs:
        from .pairs import save_pairs
        save_pairs(pairs,result,ref,s)
    write(out,result)
    print(result["source"],result["mode"],result["run_id"],result["clearance"])
