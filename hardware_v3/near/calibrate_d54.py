"""D54 auxiliary camera only. All calibration points stay in measured ROI."""
from pathlib import Path
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[name]="1"
import numpy as np
import cv2
import csv,json,argparse
from vision.detect import Calibration
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
ROOT=Path(__file__).resolve().parent
# Body-frame +Y left. Convert to image-right coordinates at the interface.
FIT=((165,155),(165,-155),(615,-440),(615,360))
CHECK=((180.5,-147),(180.5,-100),(180.5,0),(180.5,100),(180.5,147),
       (215,-168),(215,168),(340,215),(340,-235),(560,-320),(560,280))
FIELDS=("camera","marker","usage","x_forward_mm","y_left_mm","z_mm","u_undist","v_undist")
def points():
    return [("D54",i,"fit" if i<4 else "check",x,y,17) for i,(x,y) in enumerate(FIT+CHECK)]

def template():
    with (ROOT/"D54_template.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f);w.writerow(FIELDS)
        w.writerows([*v,"",""] for v in points())

def map2(xy,H):
    return cv2.perspectiveTransform(np.asarray(xy,np.float64).reshape(1,-1,2),H)[0]

def fit(uv,size):
    u=np.array(uv,float)
    if u.shape!=(len(FIT+CHECK),2) or not np.isfinite(u).all() or (u<0).any() or (u>=np.array(size)).any():
        raise ValueError("All measured pixels must be in the undistorted frame")
    plane=np.array(FIT+CHECK)*[1,-1]
    cfg=dict(frame="robot",camera="near",mount="D54",plane_z_mm=17.,
             image_points=u[:4].tolist(),plane_points_mm=plane[:4].tolist(),image_size_px=list(size),pixels_per_mm=1.)
    cal=Calibration(cfg)
    delta=map2(u[4:],cal.transform)/cal.scale+cal.minimum-plane[4:]
    err=np.linalg.norm(delta,axis=1)
    if not np.isfinite(err).all() or err.max()>10:
        raise ValueError(f"Check residuals in mm exceed 10: {err.round(2)}")
    if not all(cv2.pointPolygonTest(cal.target_polygon,tuple((xy-cal.minimum)*cal.scale),True)>=0 for xy in plane[4:]):
        raise ValueError("Check point outside D54 polygon")
    return cfg,dict(held_out_mm=err.round(4).tolist(),rms_mm=round(float(np.mean(err**2)**.5),4))

def from_csv(path,size):
    with path.open("r",encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    if len(rows)!=len(points()): raise ValueError("Incomplete D54 survey")
    for r,p in zip(rows,points()):
        if tuple(r[k] for k in FIELDS[:3])!=tuple(map(str,p[:3])) or tuple(float(r[k]) for k in FIELDS[3:6])!=p[3:]:
            raise ValueError("D54 marker order or coordinates changed")
    return fit([[float(r[k]) for k in FIELDS[-2:]] for r in rows],size)

def test():
    x0,y0,t=137,-47,54
    s,c=np.sin(np.radians(t)),np.cos(np.radians(t))
    def uv(x,y):
        d=(x-x0)*c+223*s
        return [960-960/np.tan(np.radians(51))*(y-y0)/d,540+540/np.tan(np.radians(33.5))*(223*c-(x-x0)*s)/d]
    px=[uv(*q) for q in FIT+CHECK]
    cfg,check=fit(px,[1920,1080])
    bad=np.array(px)
    bad[4,0]+=130
    try: fit(bad,[1920,1080])
    except ValueError: pass
    else: raise AssertionError("Bad holdout accepted")
    cal=Calibration(cfg)
    frame=cal.rectify(np.zeros((1080,1920,3),np.uint8))
    assert frame.shape[:2]==tuple(reversed(cal.shape))
    print("Nominal geometry only",check)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    cmd=p.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--template",action="store_true")
    cmd.add_argument("--test",action="store_true")
    cmd.add_argument("--input",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--size",type=int,nargs=2,default=[1920,1080])
    args=p.parse_args()
    if args.template:template()
    elif args.test:test()
    else:
        if not args.out:p.error("Supply a fresh output path")
        cfg,report=from_csv(args.input,args.size)
        with args.out.open("x",encoding="utf8") as f:json.dump(cfg,f,indent=2)
        print(report)
