"""Optional onboard wall-line angle updates. Only previously verified ground/scan points."""
from __future__ import annotations
import math
import cv2
import numpy as np
from hardware_v3.stop.log import check,stamp
from .fit import wrap
from .ingest import finite,header


def line(points):
    v=cv2.fitLine(np.asarray(points,np.float32),cv2.DIST_HUBER,0,0.01,.0001).ravel()
    direction=v[:2].astype(float)
    residual=(points-v[2:])@np.array([-direction[1],direction[0]])
    return direction,residual


def wall_fix(meta,*,sample_ns,ready_ns,xy_forward_left_mm,heading_seed_cw_deg,origin,sigma_floor_deg,
             orthogonal_wall_confirmed):
    """Use a single known wall. No rival, piece, tag, bench pose or four isolated sonar echoes."""
    check(origin in ("onboard_wall_line","onboard_lidar_lines") and orthogonal_wall_confirmed is True,
          "wall provenance")
    check(stamp(sample_ns)<=stamp(ready_ns),"clock")
    p=np.asarray(xy_forward_left_mm,float)
    check(p.ndim==2 and p.shape[1]==2 and len(p)>=16 and np.isfinite(p).all(),"need wall points")
    v,res=line(p)
    keep=np.abs(res)<=6.
    check(np.mean(keep)>=.8 and keep.sum()>=15,"too many nonwall points")
    p=p[keep]
    v,res=line(p)
    d=p@v
    length=np.ptp(d)
    check(length>=450. and np.percentile(np.abs(res),95)<=4.,"wall too short or rough")
    check(len(np.unique(np.floor((d-d.min())/50.).astype(int)))>=9,"sparse wall")
    seed=finite(heading_seed_cw_deg)
    # World +Y points down. The body wall-line direction is CCW from the nose.
    axis=math.degrees(math.atan2(v[1],v[0]))
    nearest=axis+90.*round((seed-axis)/90.)
    check(abs(wrap(nearest-seed))<=12.,"axis ambiguity")
    halves=np.array_split(p[np.argsort(d)],2)
    angles=[]
    for part in halves:
        e,_=line(part)
        angles.append(math.degrees(math.atan2(e[1],e[0])))
    difference=abs((angles[0]-angles[1]+90.)%180.-90.)
    check(difference<=1.5,"unstable half-line agreement")
    # No independent-pixel assumption. Floor must come from independent calibration.
    floor=finite(sigma_floor_deg)
    check(.02<=floor<=5.,"invalid sigma floor")
    uncertainty=max(floor,difference*.5,math.degrees(math.atan2(np.std(res)*2.,length)))
    return dict(**header(meta),sample_ns=sample_ns,ready_ns=ready_ns,yaw_cw_deg=wrap(nearest),
                sigma_deg=uncertainty,origin=origin)
