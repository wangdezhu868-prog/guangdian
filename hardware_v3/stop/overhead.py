"""Calibrate the fixed global-shutter bench camera and recover vehicle poses.

Run only offline. Inputs are the rectified-camera corner log and independent
intrinsics. The world frame has +X right, +Y down, and positive heights up.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from hashlib import sha256
import math
import numpy as np
import cv2
from hardware_v3.field.session import read,write
from .log import stamp,check

GROUND={0:(0.,0.),1:(1500.,0.),2:(1500.,1000.),3:(0.,1000.),5:(750.,0.)}
UNITS=np.array([[0,0],[1,0],[1,1],[0,1]],np.float32)


def dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def sheet():
    rows=['<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
          '<rect width="210" height="297" fill="white"/>',
          '<text x="15" y="13" font-size="5">STOP   /   ArUco 4x4_50   /   A4 at 100%   /   black = 50 mm</text>']
    for i in range(7):
        # Two upright A4 pages would be needed for seven 66.667 mm tags
        # in two columns. Use three stagger-free columns on a borderless page
        # by putting the first and last cuts at 5 and 205 mm.
        x=5+200/3*(i%3)
        y=22+79*(i//3)
        rows.append(f'<g transform="translate({x},{y}) scale({50/6})"><rect width="8" height="8" fill="white" stroke="#999" stroke-width=".01"/>')
        for r,c in np.argwhere(cv2.aruco.generateImageMarker(dictionary(),i,6)==0):
            rows.append(f'<rect x="{c+1}" y="{r+1}" width="1" height="1"/>')
        rows.append(f'</g><text x="{x+32}" y="{y+72}" font-size="4" text-anchor="middle">ID {i}   +X &#8594;</text>')
    rows.extend(['<path d="M55 266h100 M55 263v6 M155 263v6" stroke="black" stroke-width=".2"/>',
                 '<text x="105" y="275" font-size="5" text-anchor="middle">100 mm</text>',
                 '<text x="105" y="285" font-size="4" text-anchor="middle">4 = car / 6 = dummy. Keep quiet zones. Bench use only.</text></svg>'])
    return "\n".join(rows)+"\n"


def detector():
    p=cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize=3
    return cv2.aruco.ArucoDetector(dictionary(),p)


def detect(image,det):
    corners,ids,_=det.detectMarkers(image)
    result={}
    if ids is None: return result
    for k,q in zip(ids.ravel(),corners):
        if not 0<=k<=6: continue
        if str(k) in result: return {} # duplicate marker identity
        result[str(k)]=q.reshape(4,2).astype(float).tolist()
    return result


def marks(row,width,height,min_px):
    result={}
    for key,pts in row["corners"].items():
        p=np.asarray(pts,np.float32)
        check(p.shape==(4,2) and np.isfinite(p).all(),"nonfinite corner")
        if not cv2.isContourConvex(p) or np.any(p<1.) or np.any(p>=np.array([width,height])-1): continue
        if np.linalg.norm(p-np.roll(p,1,axis=0),axis=1).min()<min_px: continue
        result[int(key)]=p
    return result


def center(quad):
    H=cv2.getPerspectiveTransform(UNITS,quad)
    return cv2.perspectiveTransform(np.array([[[.5,.5]]],np.float32),H)[0,0]


class Bench:
    """Recover a 3D ray using K and known heights. Do not flatten roof tags onto the floor."""
    def __init__(self,frames,K):
        check(len(frames)>=8,"too few usable anchor frames")
        target=np.array([[*GROUND[i],0.] for i in range(4)],float)
        pixels=np.median([[center(mark[i]) for i in range(4)] for mark in frames],axis=0).astype(float)
        K=np.asarray(K,float)
        check(K.shape==(3,3) and np.isfinite(K).all() and K[0,0]>0 and K[1,1]>0,"intrinsics")
        ok,rotation,t=cv2.solvePnP(target,pixels,K,None,flags=cv2.SOLVEPNP_ITERATIVE)
        check(ok,"camera pose")
        R=cv2.Rodrigues(rotation)[0]
        self.center=(-R.T@t).ravel()
        self.matrix=R.T@np.linalg.inv(K)
        check(self.center[2]<-300.,"overhead pose is inverted")

    def plane(self,uv,height):
        uv=np.asarray(uv).reshape(-1,2)
        ray=np.column_stack((uv,np.ones(len(uv))))@self.matrix.T
        check(np.all(ray[:,2]>0) and 0<=height<-self.center[2],"ray or tag height")
        s=(-height-self.center[2])/ray[:,2]
        return self.center[:2]+s[:,None]*ray[:,:2]

    def body(self,q,tag,side_tolerance):
        z=tag["height_mm"]
        xy=self.plane(q,z)
        sides=np.linalg.norm(xy-np.roll(xy,1,axis=0),axis=1)
        if max(abs(sides-tag["black_mm"]))>side_tolerance: return None
        vec=(xy[1]+xy[2]-xy[0]-xy[3])*.5
        angle=math.atan2(vec[1],vec[0])-math.radians(tag["yaw_offset_deg"])
        c,s=math.cos(angle),math.sin(angle)
        off=np.asarray(tag["offset_forward_right_mm"],float)
        check(off.shape==(2,) and np.isfinite(off).all(),"marker offset")
        location=xy.mean(0)-np.array([[c,-s],[s,c]])@off
        return [*location.tolist(),math.degrees(math.remainder(angle,math.tau))]

    def anchor_error(self,markers):
        if not set(GROUND)<=set(markers): return None
        points=self.plane([center(markers[k]) for k in GROUND],0.)
        delta=np.linalg.norm(points-np.array(list(GROUND.values())),axis=1)
        return [float(max(delta[:4])),float(delta[-1])]


def extract(log,lens,settings):
    check(log["schema"]==1 and log["source"]==lens["source"] and not lens["reject"] and
          log["profile"]==lens["profile"] and log["camera"]==lens["camera"] and
          log["lens"]==lens_hash(lens),"camera or rectification mismatch")
    rows=log["events"]
    cfg=settings["optics"]
    for key in ("minimum_side_px","max_anchor_error_mm","max_side_error_mm","max_exposure_us"):
        check(isinstance(cfg[key],(int,float)) and math.isfinite(cfg[key]) and cfg[key]>0,key)
    for key in ("own","dummy"):
        tag=settings[key]
        check(0<tag["height_mm"]<1.e4 and 0<tag["black_mm"]<1.e4 and
              math.isfinite(tag["yaw_offset_deg"]),"tag physical measurements")
    width,height=log["profile"]["size"]
    sample=[marks(r,width,height,cfg["minimum_side_px"]) for r in rows]
    valid=[q for q in sample if set(GROUND)<=set(q)]
    bench=Bench(valid,lens["rectified_K"])
    trials=[]
    errors=[]
    light=[]
    for row,q in zip(rows,sample):
        sensor=stamp(row["sensor_ns"])
        us=float(row["exposure_us"])
        check(0<us<1.e6 and sensor<=stamp(row["received_ns"])<=stamp(row["processed_ns"]),"exposure metadata")
        if row.get("level") is not None:
            light.append(dict(sensor_ns=sensor,exposure_us=us,level=row["level"]))
        e=bench.anchor_error(q)
        if e is not None: errors.append(e)
        obj=dict(sensor_ns=sensor,exposure_us=us,seq=row.get("seq"),own=None,dummy=None)
        if e is not None and max(e)<=cfg["max_anchor_error_mm"] and us<=cfg["max_exposure_us"]:
            for name,idx in (("own",4),("dummy",6)):
                if idx in q:
                    obj[name]=bench.body(q[idx],settings[name],cfg["max_side_error_mm"])
        trials.append(obj)
    check(len(errors)>0,"no valid floor check")
    summary=dict(camera_center_xy_height_mm=(bench.center*[1.,1.,-1.]).tolist(),frames=len(rows),
            anchors_seen=len(errors),max_anchor_mm=np.max(errors,axis=0).tolist(),
            usable={k:sum(r[k] is not None for r in trials) for k in ("own","dummy")})
    return dict(**{k:log[k] for k in ("schema","source","clock","boot","run_id")},
                events=trials,light=light,summary=summary)


def lens_hash(lens):
    import json
    return sha256(json.dumps(lens,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sheet",type=Path)
    cli.add_argument("--log",type=Path)
    cli.add_argument("--lens",type=Path)
    cli.add_argument("--settings",type=Path)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    if args.sheet:
        with args.sheet.open("x",encoding="utf8") as f: f.write(sheet())
    elif all((args.log,args.lens,args.settings,args.out)):
        data=extract(read(args.log),read(args.lens),read(args.settings))
        write(args.out,data)
        print(data["summary"])
    else: cli.error("supply --sheet or --log --lens --settings --out")
