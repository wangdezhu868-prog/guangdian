"""Real rectified bench image scorer. Accepts annotated images only, no motor link."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np

from hardware_v3.rival.tracker import RivalTracker
from .infer import GroundDetector


def evaluate(csv_path,caldir,centers,detector=None):
    detector=GroundDetector() if detector is None else detector
    with csv_path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    if not rows:raise ValueError("empty benchmark")
    names={row["camera"] for row in rows}
    if not names<={"front","rear","left","right"}:raise ValueError("camera")
    cals={k:json.loads((caldir/(k+".json")).read_text("utf8")) for k in names}
    tracker=RivalTracker(cals,centers=centers,min_score=detector.threshold)
    files=set()
    result=[]
    for i,row in enumerate(rows):
        path=(csv_path.parent/row["image"]).resolve()
        if path in files:raise ValueError("one row per image")
        files.add(path)
        im=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
        if im is None:raise ValueError(path)
        k=row["camera"]
        if tracker.cameras[k].size!=(im.shape[1],im.shape[0]):raise ValueError("wrong calibrated size")
        if row["visibility"] not in ("full","clipped","absent"):raise ValueError("visibility")
        detections=detector.detect(im,k,float(i))
        entry=dict(image=row["image"],camera=k,visibility=row["visibility"],detected=bool(detections),
                   accepted=False,error_mm=None)
        if row["visibility"]=="full":
            truth=np.array([1500.+float(row["x_forward_mm"]),1000.-float(row["y_left_mm"])])
            if not np.isfinite(truth).all():raise ValueError("nonfinite label")
        if detections:
            try:
                point=tracker.cameras[k].project(detections[0],(1500.,1000.,0.),min_score=detector.threshold)
            except ValueError as exc:
                entry["reject"]=str(exc)
            else:
                entry["accepted"]=True
                entry["mm_forward_left"]=[float(point.xy[0]-1500.),float(1000.-point.xy[1])]
                if row["visibility"]=="full":entry["error_mm"]=float(np.linalg.norm(truth-point.xy))
        result.append(entry)
    errors=[r["error_mm"] for r in result if r["error_mm"] is not None]
    return dict(n=len(result),full=sum(r["visibility"]=="full" for r in result),
                accepted=sum(r["accepted"] for r in result),within150=sum(e<=150 for e in errors),
                empty_accepted=sum(r["accepted"] and r["visibility"]=="absent" for r in result),
                clipped_accepted=sum(r["accepted"] and r["visibility"]=="clipped" for r in result),
                percentiles_mm=np.percentile(errors,[50,90,95]).tolist() if errors else None,rows=result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("labels",type=Path)
    p.add_argument("caldir",type=Path)
    p.add_argument("centers",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    report=evaluate(a.labels,a.caldir,json.loads(a.centers.read_text("utf8")))
    with a.out.open("x",encoding="utf8") as f:json.dump(report,f,indent=2,allow_nan=False)
    print({k:v for k,v in report.items() if k!="rows"})
