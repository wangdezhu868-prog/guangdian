"""Offline single-disc fixture. No transport, no actuator access, no policy update."""
import argparse
import csv
from collections import Counter
import json
import math
from pathlib import Path
import re
import numpy as np
from .gap import cases,clearance,world,single,require

FIELDS=("run_id","source","case_id","side","team","heading_quarters","x_forward_mm","y_left_mm",
        "disc_diameter_mm","half_x_mm","half_y_mm","reference_bound_mm","tracking_bound_mm")
FRAME_KEYS=("schema","run_id","source","case_id","side","heading_quarters","tick","clock","sensor_ns",
            "received_ns","ready_ns","decision_ns","new_cam","car_mm","tracks","track_sensor_ns")
CLOCK="CLOCK_BOOTTIME"


def template(path):
    with Path(path).open("x",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,fieldnames=FIELDS)
        out.writeheader()
        for ident in cases():out.writerow(dict(case_id=ident))


def frame(*,run_id,source,case_id,side,heading_quarters,tick,sensor_ns,received_ns,ready_ns,
          decision_ns,new_cam,car_mm,tracks,track_sensor_ns):
    """Pass exact live pre-action car and belief; the independent reference never enters this function."""
    car=np.asarray(car_mm)
    tr=np.asarray(tracks)
    require(car.shape in ((2,),(7,)) and tr.shape in ((32,6),(32,9)),"wrong snapshot dimensions")
    return dict(schema=1,clock=CLOCK,run_id=run_id,source=source,case_id=case_id,side=side,
                heading_quarters=heading_quarters,tick=tick,sensor_ns=sensor_ns,received_ns=received_ns,
                ready_ns=ready_ns,decision_ns=decision_ns,new_cam=new_cam,car_mm=car[:2].tolist(),
                tracks=tr[:,:6].tolist(),track_sensor_ns=list(track_sensor_ns))


def reference(path):
    matrix=cases()
    table={}
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        require(reader.fieldnames==list(FIELDS),"use the unmodified header from shots.csv")
        for row in reader:
            require(set(row)==set(FIELDS) and None not in row.values(),"wrong columns")
            p={k:v.strip() for k,v in row.items()}
            ident=p["case_id"]
            require(ident in matrix,"unknown case "+ident)
            if not any(v for k,v in p.items() if k!="case_id"):continue
            run=p["run_id"]
            require(re.fullmatch(r"[a-zA-Z0-9_.-]+",run) and run not in table,"missing/duplicate run_id")
            require(p["source"] in ("pi","synthetic"),"wrong source")
            for name,limit in (("side",2),("team",2),("heading_quarters",4)):
                require(p[name] in tuple(map(str,range(limit))),"invalid "+name)
                p[name]=int(p[name])
            for k in FIELDS[6:]:
                p[k]=float(p[k])
                require(math.isfinite(p[k]),"missing or non-finite "+k)
            require(64<=p["disc_diameter_mm"]<=70 and all(140<=p[k]<=150 for k in ("half_x_mm","half_y_mm")),
                    "fixture supports M294 and nominal 67 mm disc only")
            ref=p["reference_bound_mm"]
            require(0<ref<100 and 0<p["tracking_bound_mm"]<100,"positive error bound required")
            p["relative"]=[p["x_forward_mm"],p["y_left_mm"]]
            x,y,g=matrix[ident]
            p["target_gap_mm"]=g
            p["set_error_mm"]=math.dist([x,y],p["relative"])
            p["reference_mm"]=float(clearance(p["relative"],p["disc_diameter_mm"]/2,p["half_x_mm"],p["half_y_mm"]))
            p["nominal_mm"]=float(clearance(p["relative"]))
            require(p["reference_mm"]>=-ref,"independent position would overlap plate")
            table[run]=p
    require(table and len({t["source"] for t in table.values()})==1,"need one non-empty source")
    return table


def classify(gap,bound):
    if gap+bound<100:return "near"
    if gap-bound>=100:return "far"
    return "uncertain"


def pair(shot,f,last=None):
    require(type(f) is dict and set(f)==set(FRAME_KEYS),"snapshot fields")
    for key in ("run_id","source","case_id","side","heading_quarters"):
        require(type(f[key]) is type(shot[key]) and f[key]==shot[key],"mismatched "+key)
    require(type(f["schema"]) is int and f["schema"]==1 and f["clock"]==CLOCK,"clock or schema")
    for key in ("sensor_ns","received_ns","ready_ns","decision_ns","tick"):
        require(type(f[key]) is int and f[key]>=0,"integer "+key)
    require(type(f["new_cam"]) is bool and f["sensor_ns"]<=f["received_ns"]<=f["ready_ns"]<=f["decision_ns"],
            "future measurement or unknown image state")
    age=(f["decision_ns"]-f["sensor_ns"])*1e-9
    if last is not None:
        require(f["tick"]==last["tick"]+1 and f["decision_ns"]>last["decision_ns"],"nonconsecutive control samples")
        require((f["new_cam"] and f["sensor_ns"]>last["sensor_ns"] and f["ready_ns"]>=last["ready_ns"] and
                f["received_ns"]>=last["received_ns"]) or
                (not f["new_cam"] and all(f[k]==last[k] for k in ("sensor_ns","received_ns","ready_ns"))),
                "frame replay or clock rollback")
    car=np.asarray(f["car_mm"])
    tr=np.asarray(f["tracks"])
    require(car.shape==(2,) and tr.shape==(32,6) and car.dtype.kind in "uif" and tr.dtype.kind in "uif" and
            np.isfinite(car).all() and np.isfinite(tr).all(),"bad track array")
    require(((car>=0)&(car<=[3000,2000])).all(),"car outside field")
    active=tr[:,4]>=0.
    stamps=f["track_sensor_ns"]
    require(type(stamps) is list and len(stamps)==32,"need one exposure stamp per slot")
    physical_age=np.full(32,-1,np.int64)
    for i,stamp in enumerate(stamps):
        if not active[i]:
            require(stamp is None,"inactive track supplied a timestamp")
            continue
        require(type(stamp) is int and 0<=stamp<=f["sensor_ns"],"missing or future track exposure time")
        physical_age[i]=f["decision_ns"]-stamp
        if last is not None:
            prev=last["track_sensor_ns"][i]
            require((prev is None or prev<=stamp) and (f["new_cam"] or stamp==prev),
                    "track exposure reversal or changed without a frame")
    require(np.isin(tr[:,2],[-1,0,1]).all() and ((tr[:,5]>=0)&(tr[:,5]<=1)).all() and
            ((tr[active,:2]>=0)&(tr[active,:2]<=[3000,2000])).all(),"invalid confidence, team, or position")
    obs=single(f["side"],car,tr)
    # Never replace the original feature or its cutoff. This independent clock screen
    # for real sensor validity has integer nanosecond precision.
    timed=tr.astype(np.float32)
    timed[:,4]=np.where(physical_age<0,-1.,np.where(physical_age<610_000_000,0.,1.))
    physical=single(f["side"],car,timed)
    eligible=active&(tr[:,2]==1-f["side"])&(tr[:,5].astype(np.float32)>=np.float32(.60))
    model_ok=tr[:,4].astype(np.float32)<np.float32(.61)
    age_conflicts=int(np.sum(eligible&(model_ok!=(physical_age<610_000_000))))
    offsets=abs(physical_age[active]*1e-6-tr[active,4]*1000.)
    slot=None
    if obs["found"]:slot=int(obs["slot"])
    fresh=tr.astype(np.float32)
    for i,stamp in enumerate(stamps):
        if not f["new_cam"] or stamp!=f["sensor_ns"]:fresh[i,4]=-1
    new_near=bool(single(f["side"],car,fresh)["gap"]<100.)
    g=float(obs["gap"])
    present=bool(obs["found"])
    own=shot["side"]==shot["team"]
    truth=shot["reference_mm"]
    reference_band=classify(truth,shot["reference_bound_mm"])
    selected=classify(g,shot["tracking_bound_mm"]) if present else "unobserved"
    xy_error=abs_err=None
    if present and not own:
        xy_error=math.dist(obs["observed_xy"],world(shot["relative"],f["heading_quarters"]))
        abs_err=abs(g-truth)
    if shot["set_error_mm"]>shot["reference_bound_mm"]:status="check_placement"
    elif age_conflicts:status="age_gate_conflict"
    elif f["decision_ns"]-f["sensor_ns"]>=600_000_000:status="expired_frame"
    elif own:status="false_other" if present else "control_no_other"
    elif not present:
        opponent=tr[:,2]==1-f["side"]
        if (opponent&active&~model_ok).any():status="stale_track"
        elif (opponent&active&(tr[:,5].astype(np.float32)<np.float32(.6))).any():status="low_confidence"
        elif obs["unknown"]:status="unknown_team"
        elif ((tr[:,2]==f["side"])&active).any():status="wrong_team"
        else:status="no_track"
    elif obs["other_count"]!=1:status="multiple_other"
    elif g==900.:status="sentinel_ambiguous"
    elif xy_error>shot["tracking_bound_mm"]+shot["reference_bound_mm"] or abs_err>shot["tracking_bound_mm"]+shot["reference_bound_mm"]:
        status="outside_error_budget"
    elif reference_band=="uncertain" or selected=="uncertain":status="uncertain"
    elif reference_band!=selected:status="disagree"
    else:status="consistent"
    return dict(run_id=f["run_id"],case_id=f["case_id"],source=f["source"],tick=f["tick"],status=status,
                team=shot["team"],side=f["side"],heading_quarters=f["heading_quarters"],
                placement_error_mm=shot["set_error_mm"],target_mm=shot["target_gap_mm"],
                reference_mm=truth,reference_group=reference_band,nominal_box_mm=shot["nominal_mm"],
                other_gap=g,group=selected,raw_feature_lt100=g<100,
                n_other=int(obs["other_count"]),model_minimizer_age_s=float(obs["track_age"]) if present else None,
                exposure_age_ms=float(physical_age[slot]*1e-6) if present else None,age_gate_conflicts=age_conflicts,
                max_abs_age_offset_ms=float(offsets.max()) if len(offsets) else None,
                other_gap_age_screen_mm=float(physical["gap"]),age_screen_has_candidate=bool(physical["found"]),
                center_error_mm=xy_error,gap_error_mm=abs_err,sensor_age_ms=age*1000.,
                sensor_ns=f["sensor_ns"],received_ns=f["received_ns"],ready_ns=f["ready_ns"],decision_ns=f["decision_ns"],
                capture_to_ready_ms=(f["ready_ns"]-f["sensor_ns"])/1e6,
                new_cam=f["new_cam"],history_only=bool(g<100 and not new_near),
                model_zero_age_near=bool(obs["current"]<100))


def reject_duplicates(pairs):
    d=dict(pairs);require(len(d)==len(pairs),"duplicate JSON key")
    return d


def evaluate(sheet,log):
    table=reference(sheet)
    rows=[]
    previous={}
    with Path(log).open(encoding="utf-8-sig") as f:
        for j,line in enumerate(f,1):
            row=json.loads(line,object_pairs_hook=reject_duplicates)
            require(type(row) is dict and row.get("run_id") in table,"unknown run at line "+str(j))
            run=row["run_id"]
            rows.append(pair(table[run],row,previous.get(run)))
            previous[run]=row
    require(set(previous)==set(table),"missing frame logs for some planned runs")
    counts=Counter(x["status"] for x in rows)
    available=[x["gap_error_mm"] for x in rows if x["gap_error_mm"] is not None and x["n_other"]==1]
    return dict(source=rows[0]["source"],runs=len(table),frames=len(rows),status=dict(counts),
                p50_p95_max_if_one_other_mm=np.percentile(available,[50,95,100]).tolist() if available else [],
                history_only=sum(x["history_only"] for x in rows),
                use="fixture_diagnostics_only",details=rows)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    p=a.add_subparsers(dest="action",required=True)
    p.add_parser("template").add_argument("file",type=Path)
    cmd=p.add_parser("check")
    cmd.add_argument("sheet",type=Path)
    cmd.add_argument("frames",type=Path)
    cmd.add_argument("--out",type=Path)
    args=a.parse_args()
    if args.action=="template":template(args.file)
    else:
        result=evaluate(args.sheet,args.frames)
        if args.out:
            with args.out.open("x",encoding="utf8") as f:
                json.dump(result,f,allow_nan=False,indent=2)
        result.pop("details")
        print(json.dumps(result,allow_nan=False,indent=2))
