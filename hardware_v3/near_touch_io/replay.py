"""Causal replay and partial G10 examples. No controller is constructed."""
from __future__ import annotations
import argparse
from bisect import bisect_right
from collections import Counter
import csv
import math
from pathlib import Path
import cv2
from hardware_v3.field.d54 import check_binding
from hardware_v3.field.session import quant
from hardware_v3.touch_io.reader import require,ns,CLOCK_PAD_NS
from hardware_v3.touch_io.calibrate import read,save,digest
from .association import Timeline,PERIOD_NS,BUFFER_NS,MAX_AGE_NS,g10_rows
from .heads import Fixture


def parse_heads(obj):
    parser=Fixture(obj["heads"])
    samples=[]
    foil=[]
    ready=-1
    stream_faults=Counter()
    for e in obj["events"]:
        t=ns(e["ns"])
        seen=ns(e["ready_ns"])
        require(t<=seen and seen>=ready,"retroactive release")
        ready=seen
        if e["kind"]=="foil":
            require(e["level"] in (0,1) and obj["reference_channel"] in parser.channels and
                    (not foil or t>foil[-1]["ns"]),"foil channel or time")
            foil.append(e)
        r=parser.feed(e)
        if r is None:continue
        if "stream_reason" in e:require(r["reason"]==e["stream_reason"],"different stream decoder")
        r["ready_ns"]=seen
        if r["sample_ns"] is not None and seen-r["sample_ns"]+CLOCK_PAD_NS>MAX_AGE_NS:
            r.update(heads={},edges=[],reason="late_delivery")
        if r["reason"] and obj["start_ns"]<=t<=obj["end_ns"]:
            stream_faults[r["reason"]]+=1
        samples.append(r)
    require(len(samples)>2,"no optical packets")
    return samples,foil,stream_faults


def validate(obj):
    require(obj["schema"]==1 and obj["clock"]=="CLOCK_BOOTTIME" and obj["complete"] is True and
            obj["source"]==obj["heads"]["source"] and obj["boot"] and obj["run_id"] and
            obj["setup"]==obj["heads"]["setup"] and obj["fixture"] in ("static","sliding")
            and obj["calibration_sha256"]==digest(obj["heads"]),"source, clock or setup")
    a,b=ns(obj["start_ns"]),ns(obj["end_ns"])
    require(a<b<=a+120_000_000_000,"trial length")
    for f in obj["frames"]:
        require(f["active"]==(a<=f["sensor_ns"]<=b),"camera segment")
    cam=obj["camera"]
    if obj["source"]=="pi" or "lens" in cam:
        lens=cam["lens"]
        check_binding("near",dict(source=obj["source"],profiles={"near":lens["profile"]}),cam["plane"],lens)
        require(cam["plane"]["rectified_K"]==lens["rectified_K"],"camera matrix")
        if obj["source"]=="pi":require(len(cam["network_sha256"])==64,"unknown weights")
    return a,b


def status_at(rows,ready,decision,channels):
    # Emulate the delayed pressure window used for G10. A late packet never
    # causes an earlier decision to be regenerated. Do not bypass newer faults.
    cut=decision-BUFFER_NS
    newest=bisect_right(ready,decision)-1
    j=newest
    while j>=0 and rows[j]["sample_ns"] is not None and rows[j]["sample_ns"]>cut:
        j-=1
    reasons={}
    out={}
    for k in channels:
        h=None
        t=None
        reason="no_packet"
        if j>=0:
            row=rows[j]
            t=row["sample_ns"]
            h=row["heads"].get(k)
            reason=row["reason"]
            if h is not None:reason=h["reason"]
            if t is not None and decision-t+CLOCK_PAD_NS>MAX_AGE_NS:reason="stale"
            if any(s["reason"] is not None or
                   s["heads"].get(k,{}).get("reason") not in (None,"confirming","ambiguous")
                   for s in rows[j+1:newest+1]):reason="newer_fault"
        valid=bool(h and h["valid"] and reason is None)
        out[k]=dict(valid=valid,pressed=h["pressed"] if valid else None,
                     reason=reason,quality=h["quality"] if valid else 0.,
                     sample_ns=t,age_ms=(decision-t+CLOCK_PAD_NS)*1e-6 if t is not None else None)
    front=None
    if len(out)==2 and all(h["valid"] for h in out.values()):
        front=any(h["pressed"] for h in out.values())
    return out,front


def replay(obj,pose=None,*,include_rows=True):
    a,b=validate(obj)
    if pose is not None:
        require(obj["fixture"]=="static" and len(pose)==3 and all(math.isfinite(v) for v in pose),
                "absolute pose is only allowed for the stationary fixture")
    frames=obj["frames"]
    video=Timeline(frames,obj["camera"]["readout_bound_ms"])
    rows,foil,failures=parse_heads(obj)
    ready=[r["ready_ns"] for r in rows]
    events=[]
    ticks=[]
    active=[r for r in rows if a<=r["rx_ns"]<=b]
    channels=sorted(obj["heads"]["heads"])
    for idx,row in enumerate(rows):
        for e in row["edges"]:
            t=e["sample_ns"]
            if not a<=t<=b:continue
            e=dict(e,ready_ns=row["ready_ns"])
            if e["ready_ns"]>b:continue
            immediate=video.attribute(e,e["ready_ns"])
            due=t+PERIOD_NS
            later=None
            if due<=b and due>=e["ready_ns"]:
                later=video.attribute(e,due)
                j=bisect_right(ready,due)
                if not j or due-rows[j-1]["rx_ns"]>30_000_000 or any(
                    s["reason"] or s["heads"].get(str(e["channel"]),{}).get("reason")
                         not in (None,"confirming","ambiguous") for s in rows[idx+1:j]):
                    later.update(status="unknown",color=None,reason="optical_fault_after_event",points=None,
                                 track=None,relative_velocity_mm_s=None)
            events.append(dict(edge=e,immediate=immediate,plus_150ms=later))
    for t in range(a+PERIOD_NS,b+1,PERIOD_NS):
        half,front=status_at(rows,ready,t,channels)
        aligned=[j for j,item in enumerate(events) if item["edge"]["ready_ns"]<=t and
                 BUFFER_NS<=t-item["edge"]["sample_ns"]<=MAX_AGE_NS-CLOCK_PAD_NS]
        entry=dict(decision_ns=t,halves=half,front=front,eligible_edges=aligned,
                   masks_complete=False,field_pads=None,tracks_32x6=None)
        if pose is not None:
            entry["tracks_32x6"]=g10_rows(video,t,pose)
            if pose[2]%90==0.:
                # World directions +X,+Y,-X,-Y. Unmeasured directions stay null.
                entry["field_pads"]=[None]*4
                entry["field_pads"][int((pose[2]%360.)/90.)]=front
        ticks.append(entry)
    working=[f for f in frames if f["active"]]
    seq_gap=sum(right["seq"]-left["seq"]-1 for left,right in zip(working,working[1:]))
    optical_gap=quant([(r["rx_ns"]-q["rx_ns"])*1.e-6 for q,r in zip(active,active[1:])])
    total=Counter()
    for row in active:
        total.update(str(k)+":"+str(h["reason"]) for k,h in row["heads"].items() if h["reason"])
    summary=dict(presses=sum(x["edge"]["pressed"] for x in events),camera_frames=len(working),
        camera_seq_gaps=seq_gap,exposure_to_ready_ms=quant([(r["ready_ns"]-r["sensor_ns"])*1.e-6 for r in working]),
        packet_count=len(active),packet_intervals_ms=optical_gap,transport_faults=dict(failures),
        head_reasons=dict(total),foil_changes=len(foil),
        tick_comparisons=len(ticks),observed_front_ticks=sum(r["front"] is not None for r in ticks))
    for key in ("immediate","plus_150ms"):
        summary[key]=dict(Counter("late_or_cropped" if x[key] is None else x[key]["reason"] or "candidate"
                        for x in events if x["edge"]["pressed"]))
    result=dict(schema=1,clock="CLOCK_BOOTTIME",source=obj["source"],setup=obj["setup"],
        run_id=obj["run_id"],fixture=obj["fixture"],input_sha256=digest(obj),motion_authorized=False,
        fixture_pose_mm_deg=pose,summary=summary,events=events,g10=ticks)
    if include_rows:
        result["visual_frames"]=video.rows
        result["optical_samples"]=active
    return result


def annotation_template(obj,path):
    """Independent foil only. Missing ground truth should stay unlabelled."""
    a,b=validate(obj)
    with Path(path).open("x",newline="",encoding="utf8") as f:
        writer=csv.writer(f)
        writer.writerow(["source","run_id","channel","reference_ns","expected","annotation_basis"])
        for e in obj["events"]:
            if e["kind"]=="foil" and e["level"]==0 and a<=e["ns"]<=b:
                writer.writerow([obj["source"],obj["run_id"],obj["reference_channel"],e["ns"],"","foil"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("session",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--static-pose",nargs=3,type=float,metavar=("X","Y","CW_DEG"))
    p.add_argument("--template",type=Path)
    a=p.parse_args()
    cv2.setNumThreads(1)
    data=read(a.session)
    result=replay(data,a.static_pose)
    if a.template:annotation_template(data,a.template)
    save(a.out,result)
    print(result["summary"])
