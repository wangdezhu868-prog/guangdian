"""Offline calibration check. One native-pixel rectification and one existing YOLO11n call.
Returns target-plane coordinates from the lens foot. No motor, official score or in-vehicle geometry.
"""
from pathlib import Path
import csv,argparse,json
import numpy as np
import cv2
from hardware_v3.far_gate.bench import check
from hardware_v3.far_gate.optics import CAMERAS
from vision_net.infer import YoloDetector,CLASSES
from vision.detect import VALUES
SIZE=512
TO_VIEW=np.array([[0.,-511/640,255.5],[-511/670,0.,2740*511/670],[0.,0.,1.]])
def xy(p,h):
    a=np.asarray(p,"d").reshape(-1,1,2)
    return cv2.perspectiveTransform(a,h)[:,0]
def mapping(rows):
    info=check(rows)
    a=np.array([[float(r[k]) for k in ("x_mm","y_left_mm","u","v")] for r in rows])
    h,_=cv2.findHomography(np.ascontiguousarray(a[:4,2:]),np.ascontiguousarray(a[:4,:2]),method=0)
    if h is None or not np.isfinite(h).all() or abs(np.linalg.det(h))<1.e-15:raise ValueError("homography")
    rect=TO_VIEW@h
    return info,rect
def native(frame,rows):
    info,h=mapping(rows)
    w,v=CAMERAS[info["profile"]][:2]
    if frame.shape!=(v,w,3) or frame.dtype!=np.uint8:raise ValueError("need undistorted native-resolution BGR")
    # Warp the undistorted original directly, preserving every sensor row until the final sampling.
    img=cv2.warpPerspective(frame,h,(SIZE,SIZE),flags=cv2.INTER_LINEAR,borderValue=(114,114,114))
    return info,img
def boxes(img,det,h=None):
    if h is None:h=np.linalg.inv(TO_VIEW)
    out=[]
    for (x,y,u,v),i,s in det.boxes(img):
        cx,cy=xy([[(x+u)*.5,(y+v)*.5]],h)[0]
        team,kind=CLASSES[i].split("_")
        if s<det.identity:kind="unknown"
        out.append(dict(x_mm=round(float(cx),2),y_left_mm=round(float(cy),2),
                 team=team,kind=kind,value=VALUES.get(kind),confidence=round(s,5)))
    return out
def read(rows,file,det):
    frame=cv2.imdecode(np.fromfile(file,np.uint8),cv2.IMREAD_COLOR)
    if frame is None:raise ValueError("invalid frame")
    if any(v["source"]!="measured" for v in rows):raise ValueError("measured calibration required")
    info,patch=native(frame,rows)
    return dict(image=str(file),calibration=info,coordinate_system="bench_mm_forward_and_left_at_top_z17",
        diagnostic_only=True,pieces=boxes(patch,det))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--points",type=Path,required=True)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    with args.points.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    result=read(rows,args.image,YoloDetector())
    with args.out.open("x",encoding="utf8") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(result["calibration"],len(result["pieces"]))
