"""Independent reference event audit and optional offline geometric labels."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
from bisect import bisect_right
from collections import Counter
import numpy as np
from hardware_v3.touch_io.calibrate import read,save,digest,stats
from hardware_v3.touch_io.reader import require
from vision.detect import rotation


def labels_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def identity(session,report):
    require(session["source"]==report["source"] and report["run_id"]==session["run_id"] and
            report["input_sha256"]==digest(session),"mixed report and source session")


def evaluate(session,report,labels,mode="plus_150ms"):
    identity(session,report)
    require(mode in ("immediate","plus_150ms"),"prediction timing")
    marks=[e["ns"] for e in session["events"] if e["kind"]=="foil" and e["level"]==0 and
           session["start_ns"]<=e["ns"]<=session["end_ns"]]
    evidence=[]
    for r in labels:
        require(r["source"]==session["source"] and r["run_id"]==session["run_id"] and
                r["expected"] in ("red","white","ambiguous","non_piece","unlabelled"),
                "missing label, wrong colour, run or source")
        t,i=int(r["reference_ns"]),int(r["channel"])
        require(str(i) in session["heads"]["heads"] and session["start_ns"]<=t<=session["end_ns"],
                "out of session reference")
        if r["annotation_basis"]=="foil":
            require(i==session["reference_channel"] and t in marks,"not a reference edge")
        elif r["annotation_basis"]=="synthetic":
            require(session["source"]=="synthetic","no simulated labels for a real run")
        else:require(r["annotation_basis"]=="manual_sync","label origin")
        evidence.append((t,i,r["expected"]))
    require(all(any(r["annotation_basis"]=="foil" and int(r["reference_ns"])==t for r in labels)
                for t in marks),"unlabelled foil edge, mark unlabelled explicitly")
    evidence.sort()
    by_channel={}
    for t,i,_ in evidence:
        require(t-by_channel.get(i,-10**18)>180_000_000,"overlapping reference windows or foil bounce")
        by_channel[i]=t
    presses=[x for x in report["events"] if x["edge"]["pressed"]]
    used=set()
    counts=Counter()
    detail=[]
    delay=[]
    for t,i,truth in evidence:
        candidates=[(j,e) for j,e in enumerate(presses) if j not in used and
                    e["edge"]["channel"]==i and t<=e["edge"]["ready_ns"]<=t+180_000_000]
        positive=truth in ("red","white")
        negative=truth in ("ambiguous","non_piece")
        counts["reference"]+=1
        if positive: counts["unique_piece"]+=1
        if negative: counts["do_not_assign"]+=1
        if len(candidates)!=1:
            counts["no_single_edge"]+=1
            color=None
            reason="missing" if not candidates else "multiple_edges"
        else:
            j,item=candidates[0]
            used.add(j)
            counts["one_edge"]+=1
            delay.append((item["edge"]["ready_ns"]-t)/1.e6)
            answer=item[mode]
            color=answer["color"] if answer else None
            reason=answer["reason"] if answer else "late_or_cropped"
        if positive:
            counts["correct" if truth==color else "wrong_color" if color else "abstained_or_missed"]+=1
        if negative:
            counts["false_attribution" if color else "correct_unknown"]+=1
        if not positive and not negative:counts["unlabelled"]+=1
        detail.append(dict(reference_ns=t,channel=i,expected=truth,color=color,reason=reason))
    counts["unmatched_presses"]=len(presses)-len(used)
    return dict(source=session["source"],run_id=session["run_id"],mode=mode,counts=dict(counts),
                reference_to_press_ready_ms=stats(delay),detail=detail)


def offline_world(session,report,rows):
    """Interpolate surveyed pose to each original exposure. Never an online feature."""
    identity(session,report)
    require(len(rows)>=2 and session["fixture"]=="sliding","need a moving fixture and surveyed poses")
    times=[]
    poses=[]
    uncertainty=[]
    for r in rows:
        stamp=int(r["sample_ns"])
        uncertainty.append(float(r["uncertainty_ms"]))
        require(r["source"]==session["source"] and r["run_id"]==session["run_id"] and
                0<=stamp<=int(r["ready_ns"]) and (not times or stamp>times[-1]) and
                0<=uncertainty[-1]<=40,"pose uncertainty, timestamp or origin")
        times.append(stamp)
        poses.append([float(r[k]) for k in ("x_mm","y_mm","yaw_cw_deg")])
    require(np.isfinite(poses).all(),"pose values")
    labels=[]
    missing_frames=0
    for view in report["visual_frames"]:
        t=view["sensor_ns"]
        j=bisect_right(times,t)
        if not 0<j<len(times) or times[j]-times[j-1]>55_000_000:
            missing_frames+=1
            continue
        p,q=np.array(poses[j-1]),np.array(poses[j])
        q[2]=p[2]+(q[2]-p[2]+180)%360-180
        ego=p+(q-p)*((t-times[j-1])/(times[j]-times[j-1]))
        for o in view["current"]:
            xy=ego[:2]+rotation(ego[2])@np.array([o["x_mm"],-o["y_left_mm"]])
            labels.append(dict(track=o["track"],sensor_ns=t,pose_uncertainty_ms=max(uncertainty[j-1:j+1]),
                   audit_world_x_mm=float(xy[0]),audit_world_y_mm=float(xy[1])))
    return dict(source=session["source"],run_id=session["run_id"],offline_only=True,unbracketed=missing_frames,
                detections_at_reference_pose=labels)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("session",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("--out",type=Path,required=True)
    opts=p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--labels",type=Path)
    opts.add_argument("--pose",type=Path)
    a=p.parse_args()
    data,report=read(a.session),read(a.report)
    if a.labels:
        labels=labels_csv(a.labels)
        result={k:evaluate(data,report,labels,k) for k in ("immediate","plus_150ms")}
    else:result=offline_world(data,report,labels_csv(a.pose))
    save(a.out,result)
