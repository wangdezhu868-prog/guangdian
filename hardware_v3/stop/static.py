"""Compare overhead pose measurements with independent surveyed stationary poses."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
from hardware_v3.field.session import read,write
from .analysis import describe
from .geometry import rotation
from .log import check
from .overhead import extract,lens_hash


def check_stations(csv_path,logs,lens,settings):
    check(lens["source"]==settings["source"],"source mismatch")
    frame=np.asarray(settings["world_from_bench_mm_deg"],float)
    check(frame.shape==(3,) and np.isfinite(frame).all(),"world transform")
    with Path(csv_path).open(encoding="utf-8-sig",newline="") as file:
        rows=list(csv.DictReader(file))
    by_id={r["sample"]:r for r in rows}
    check(len(by_id)==len(rows),"unique sample names required")
    poses={}
    errors=[]
    filenames=set()
    for path in logs:
        raw=read(path)
        sample=raw["run_id"]
        check(sample in by_id and sample not in poses,"missing or duplicate station")
        fingerprint=lens_hash(raw["events"])
        check(fingerprint not in filenames,"duplicated corner stream")
        filenames.add(fingerprint)
        row=by_id[sample]
        if lens["source"]=="pi":
            check(row["source"]=="measured" and row["visibility"] in ("range_only","full","clipped")
                  and bool(row["image"].strip())==(row["visibility"]!="range_only"),
                  "require measured two-target static survey")
            check(abs(float(row["measured_tag_mm"])-settings["dummy"]["height_mm"])<1.e-6,
                  "measured dummy height differs from setup")
        poses[sample]={}
        rec=extract(raw,lens,settings)
        for key,id_num in (("own",4),("dummy",6)):
            target=np.asarray([row[f"id{id_num}_{k}"] for k in ("x_mm","y_mm","cw_deg")],float)
            check(np.isfinite(target).all(),"use measured coordinates")
            frames=np.asarray([r[key] for r in rec["events"] if r[key] is not None])
            check(len(frames)>=8,"too few static frames")
            frames[:,:2]=frames[:,:2]@rotation(np.deg2rad(frame[2])).T+frame[:2]
            frames[:,2]+=frame[2]
            xy=np.linalg.norm(frames[:,:2]-target[:2],axis=1)
            yaw=abs((frames[:,2]-target[2]+180.)%360.-180.)
            poses[sample][key]=dict(reference=target.tolist(),height_mm=settings[key]["height_mm"],
                      total_frames=len(raw["events"]),
                      center_mm=describe(xy),yaw_deg=describe(yaw))
            errors.append([float(max(xy)),float(max(yaw))])
    check(len(poses)>=1,"empty static series")
    return dict(schema=1,source=lens["source"],motion_authorized=False,stations=poses,
        observed_max_mm_deg=np.max(errors,axis=0).tolist(),lens=lens_hash(lens),
        note="Observed discrepancies only. Include survey, printing, extrinsics, motion and occlusion allowances.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs",nargs="+",type=Path)
    for name in ("survey","settings","lens","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    data=check_stations(a.survey,a.logs,read(a.lens),read(a.settings))
    write(a.out,data)
    print(data["source"],"measured discrepancies mm/deg",data["observed_max_mm_deg"])
