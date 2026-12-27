"""Create physical templates, then verify the calibrated robot-frame homography.
Project root usage: python -m hardware_v3.electronics.calibrate_rig
See README before use. This does not calibrate lens distortion or detect markers.
"""
import csv
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from vision.detect import Calibration

ROOT=Path(__file__).resolve().parent
CAMS=("front","left","rear","right")
# Forward distance, lateral LEFT offset, relative to mechanical chassis center.
POINTS=((280,250),(280,-250),(950,-900),(950,900),
        (335,0),(460,-360),(460,360),(740,0),(840,-735),(840,735))


def target(name):
    a=CAMS.index(name)*math.pi/2
    c,s=math.cos(a),math.sin(a)
    # vision.detect uses camera-planar x forward and y RIGHT, not body y LEFT.
    return np.array([(round(c*x-s*y),-round(s*x+c*y)) for x,y in POINTS],np.float32)


def template(dst):
    with dst.open("x",newline="",encoding="utf8") as stream:
        w=csv.writer(stream)
        w.writerow(["camera","marker","usage","x_forward_mm","y_left_mm","z_mm","u_undist","v_undist"])
        for name in CAMS:
            for i,(x,yr) in enumerate(target(name)):
                w.writerow([name,i,"fit" if i<4 else "check",int(x),int(-yr),17,"",""])


def fit(name,uv,w,h,max_error):
    pts=target(name)
    uv=np.array(uv,dtype=np.float32)
    if (uv.shape!=pts.shape or not np.isfinite(uv).all() or (uv<0).any() or
            (uv[:,0]>=w).any() or (uv[:,1]>=h).any() or not 0<max_error<=30):
        raise ValueError("Invalid image observations or threshold")
    cfg=dict(frame="robot",image_points=uv[:4].tolist(),plane_points_mm=pts[:4].tolist(),
             image_size_px=[w,h],pixels_per_mm=1.)
    cal=Calibration(cfg)
    local=cv2.perspectiveTransform(uv.reshape(-1,1,2),cal.transform).reshape(-1,2)/cal.scale+cal.minimum
    errors=np.linalg.norm(local[4:]-pts[4:],axis=1)
    if not np.isfinite(errors).all() or max(errors)>max_error:
        raise ValueError(f"{name}: held-out reprojection {errors.round(1)} mm")
    return cfg,dict(checks=6,max_mm=round(float(max(errors)),3),
                    rms_mm=round(float(np.sqrt(np.mean(errors**2))),3))


def convert(source,out,w,h,max_error,sides):
    chosen=CAMS if sides else ("front","rear")
    rows={name:{} for name in chosen}
    with source.open("r",encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key=row["camera"]
            if key not in CAMS: raise ValueError(key)
            if key not in rows: continue
            idx=int(row["marker"])
            if idx in rows[key] or idx not in range(len(POINTS)): raise ValueError("Marker ID")
            x,yr=target(key)[idx]
            if (float(row["x_forward_mm"]),float(row["y_left_mm"]),float(row["z_mm"]))!=(x,-yr,17):
                raise ValueError("Layout differs from the rigid fixture")
            rows[key][idx]=float(row["u_undist"]),float(row["v_undist"])
    files={}
    stats={}
    for name in chosen:
        obs=[rows[name][i] for i in range(len(POINTS))]
        files[name],stats[name]=fit(name,obs,w,h,max_error)
    out.mkdir(parents=True,exist_ok=False)
    for k,v in files.items():
        (out/(k+".json")).write_text(json.dumps(v,indent=2),encoding="utf8")
    (out/"errors.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    print(stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--template",type=Path)
    parser.add_argument("--input",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--size",type=int,nargs=2,default=[1920,1080])
    parser.add_argument("--sides",action="store_true")
    parser.add_argument("--max-error",type=float,default=10.)
    args=parser.parse_args()
    if args.template:
        template(args.template)
    elif args.input and args.out:
        convert(args.input,args.out,*args.size,args.max_error,args.sides)
    else:
        parser.error("Choose --template CSV or --input measured.csv --out NEW_DIR [--sides]")
