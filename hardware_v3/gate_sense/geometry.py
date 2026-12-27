"""Mini/D54 gate visibility using surveyed chess-top regions, not nominal FOV alone."""
from __future__ import annotations
from pathlib import Path
import argparse
import csv
import math
import numpy as np

from hardware_v3.field.session import write
from vision.detect import rotation

RAD=33.5
HERE=Path(__file__).resolve().parent
TEAMS=("red","white")
# Lens centers in vision.detect coordinates, right positive. For nominal experiments only.
LENSES={"front":(116.,0.),"rear":(-116.,0.),"near":(137.,47.)}


def nominal():
    with (HERE.parent/"field"/"stock_d54.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    roi={name:np.asarray([(float(r["x_forward_mm"]),-float(r["y_left_mm"]))
                        for r in rows if r["camera"]==name and r["usage"]=="fit"])
         for name in ("front","near")}
    roi["rear"]=-roi["front"]
    return roi


def to_world(pose,local):
    return np.asarray(local)@rotation(pose[2]).T+np.asarray(pose[:2])


def margin(xy,team):
    """Positive iff all four edges strictly contain the whole 67 mm projection."""
    x,y=xy
    if team not in TEAMS: raise ValueError("team")
    if team=="white": x=3000.-x
    return min(x-RAD,400.-RAD-x,y-700.-RAD,1300.-RAD-y)


def in_body(xy,pose):
    local=(np.asarray(xy)-pose[:2])@rotation(pose[2])
    return (np.maximum(abs(local)-147.,0.)**2).sum(axis=-1)<RAD**2-1e-6


def inset(points,polygon,radius=0.):
    """Vectorized convex polygon test after disc erosion."""
    edges=np.roll(polygon,-1,axis=0)-polygon
    normal=np.stack([-edges[:,1],edges[:,0]],axis=1)
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    sign=np.sign(((polygon.mean(0)-polygon)*normal).sum(axis=-1))
    offset=(polygon*normal).sum(axis=1)
    return (((points@normal.T-offset)*sign)>=radius-1e-6).all(axis=-1)


def shadow(origin,target,rival,pad=0.):
    """Occlusion of projected ray by an axis-aligned 300 mm opponent envelope.

    Conservative square dilation and full height. The caller supplies a fresh rival
    position at the exposure, never an old observation relabelled as new.
    """
    if rival is None: return False
    lo=0.
    hi=1.
    for c,t,e in zip(origin,target,rival):
        d=t-c
        r=150.+pad
        if abs(d)<1.e-8:
            if abs(c-e)>r: return False
        else:
            a,b=(e-r-c)/d,(e+r-c)/d
            lo=max(lo,min(a,b))
            hi=min(hi,max(a,b))
            if lo>hi: return False
    return True


def samples(step=2.):
    xs=np.arange(RAD+step/2,400.-RAD,step)
    ys=np.arange(700.+RAD+step/2,1300.-RAD,step)
    xx,yy=np.meshgrid(xs,ys)
    return dict(goal=np.stack((xx.ravel(),yy.ravel()),axis=1),
              throat=np.stack((np.full_like(ys,400.-RAD),ys),axis=1))


def coverage(points,pose,rois):
    """Report % of all legal center locations and of those not occupied by our car."""
    free=~in_body(points,pose)
    centers=full=np.zeros(len(points),bool)
    for roi in rois:
        poly=to_world(pose,roi)
        centers=centers|inset(points,poly)
        full=full|inset(points,poly,RAD)
    def pct(v,d=len(points)): return round(100.*int(v.sum())/int(d),3) if d else None
    return dict(car_blocks_pct=pct(~free),center_all_pct=pct(centers&free),
                center_free_pct=pct(centers&free,free.sum()),full_free_pct=pct(full&free,free.sum()))


def survey():
    regions=nominal()
    points=samples()
    # Red, standard coordinates. White uses a mirrored vehicle placement.
    layouts={"out_front_near":(0.,("front","near")),
             "out_front_rear":(0.,("front","rear")),
             "home_near_rear":(180.,("near","rear")),
             "home_front_near":(180.,("front","near"))}
    results={}
    for label,(yaw,names) in layouts.items():
        rows={}
        for depth,y in ((383.5,1000.),(450.,1000.),(550.,1000.),(625.,1000.),
                         (690.,1000.),(750.,1000.),(800.,1000.),(750.,1130.)):
            pose=(depth,y,yaw)
            key=f"{depth:g}_{y:g}"
            rows[key]={k:coverage(p,pose,[regions[n] for n in names]) for k,p in points.items()}
        results[label]=rows
    return dict(grid_step_mm=2.,disclaimer="Geometry only. No traffic, dynamic occlusion or detection errors.",
                red_yaw_deg={"home":180.,"out":0.},layouts=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    result=survey()
    write(parser.parse_args().out,result)
    for name,rows in result["layouts"].items():
        print(name)
        for k,r in rows.items():
            print(k,r["goal"]["center_free_pct"],r["goal"]["full_free_pct"],r["throat"]["center_free_pct"])
