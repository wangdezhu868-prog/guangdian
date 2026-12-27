"""Validate measured near-face pixels on the hardware_v3/bench flat targets."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .tracker import RivalTracker


def check(rows,cals,*,centers=None):
    tr=RivalTracker(cals,centers=centers)
    errors={k:[] for k in cals}
    seen=set()
    for r in rows:
        k=r["camera"]
        if k not in cals: continue
        x,y,nx,ny,z=[float(r[col]) for col in (
            "center_x_mm","center_y_mm","near_x_mm","near_y_mm","ground_z_mm")]
        sign={"front":1,"rear":-1}[k]
        if not (x*sign in (450,650,950,1100) and y in (0,160,-160) and
                nx==x-sign*147 and ny==y and z==0 and (k,x,y) not in seen):
            raise ValueError("fixture layout mismatch or duplicate row")
        seen.add((k,x,y))
        # These are bench measurements in the robot frame, not live timestamps.
        m=tr.cameras[k].project(dict(camera=k,image_size_px=cals[k]["image_size_px"],
            time_s=0.,confidence=1.,contact_confidence=1.,contact_type="near_face",
            contact_uv=[float(r["observed_u"]),float(r["observed_v"])],
            half_depth_mm=147.,normal_cw_deg=0. if sign==1 else 180.),(1500.,1000.,0.))
        errors[k].append(float(np.linalg.norm(m.xy-[1500.+x,1000.-y])))
    if any(len(v)!=12 for v in errors.values()): raise ValueError("12 observations per camera required")
    return {k:dict(n=len(v),max_mm=max(v),rms_mm=float(np.sqrt(np.mean(np.square(v)))),
                   errors_mm=v) for k,v in errors.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("csv",type=Path)
    parser.add_argument("calibration_dir",type=Path)
    parser.add_argument("--centers",type=Path,required=True)
    parser.add_argument("--cameras",choices=["front","rear"],nargs="+",default=["front","rear"])
    args=parser.parse_args()
    cal={k:json.loads((args.calibration_dir/(k+".json")).read_text(encoding="utf8")) for k in args.cameras}
    with args.csv.open(encoding="utf-8-sig",newline="") as f:
        result=check(csv.DictReader(f),cal,centers=json.loads(args.centers.read_text(encoding="utf8")))
    print(json.dumps(result,indent=2))
