"""Optional three-edge gate consistency check on an undistorted primary view.

Solve on the floor (z=0) instead of applying a chess-top homography directly.
No on-field targets, no image writes or vehicle control.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import cv2
from hardware_v3.field.session import write
from vision.detect import Calibration
from .geometry import to_world,nominal,TEAMS

SIZE=(516,736)
SHIFT=np.array([48.,-632.])


def anchors(cal,center,pose,team):
    """Four floor ray intersections expressed in canonical goal coordinates."""
    if cal.frame!="robot" or team not in TEAMS: raise ValueError("use local chess calibration")
    cx,cy,z=center
    if (not 17.<z<=300. or max(abs(cx),abs(cy))>150. or
            not np.isfinite([*pose,*center]).all()): raise ValueError("camera origin or pose")
    points=cal.target_polygon/cal.scale+cal.minimum
    floor=(points-center[:2])*z/(z-17.)+center[:2]
    xy=to_world(pose,floor)
    if team=="white": xy[:,0]=3000.-xy[:,0]
    return np.asarray(xy+SHIFT,np.float32)


def _edge(edges,valid,x,lo,hi):
    # Each strip row votes once. Reject unresolved parallel contours.
    radii=38
    u=np.arange(-radii,radii+1)
    flags=edges[lo:hi,x+u]&valid[lo:hi,x+u]
    votes=np.asarray([np.count_nonzero(np.any(flags[:,abs(u-c)<=5],axis=1)) for c in u])
    density=np.convolve(flags.sum(0),np.exp(-np.arange(-9,10)**2/32.),mode="same")
    best=int(density.argmax())
    peak=u[best]
    if votes[best]<.62*len(flags) or votes[abs(u-peak)>=13].max()>.32*len(flags): return None
    y,r=np.nonzero(flags & (abs(u-peak)<=6))
    offsets=np.bincount(y,weights=u[r])/np.maximum(1,np.bincount(y))
    y=np.unique(y)
    if np.ptp(y)<.8*len(flags): return None
    points=np.column_stack([y-len(flags)*.5,offsets[y]]).astype(np.float32)
    vx,vy,mx,my=cv2.fitLine(points,cv2.DIST_HUBER,0,.01,.01).ravel().tolist()
    if abs(vx)<.95: return None
    slope=vy/vx
    delta=my-slope*mx
    residual=points[:,1]-slope*points[:,0]-delta
    if abs(slope)>.020 or np.percentile(abs(residual),90)>3. or abs(delta)>32.: return None
    return (delta,slope,len(points)/len(flags))


def inspect(image,cal,center,pose,team):
    """Return a pose cross-check, or None when all three actual edges are not clear."""
    if image.shape[:2]!=tuple(cal.source_size[::-1]) or image.ndim!=3 or image.shape[-1]!=3:
        raise ValueError("raw undistorted BGR at calibration resolution required")
    dest=anchors(cal,center,pose,team)
    transform=cv2.getPerspectiveTransform(cal.source,dest)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    patch=cv2.warpPerspective(gray,transform,SIZE)
    domain=np.zeros(patch.shape,np.uint8)
    cv2.fillConvexPoly(domain,np.rint(dest).astype(np.int32),255)
    valid=cv2.erode(domain,np.ones((11,11),np.uint8))>0
    e=cv2.Canny(cv2.GaussianBlur(patch,(5,5),.95),28,80)>0
    end=_edge(e,valid,448,108,628)
    top=_edge(e.T,valid.T,68,98,410)
    bottom=_edge(e.T,valid.T,668,98,410)
    if end is None or top is None or bottom is None: return None
    if abs(top[0]-bottom[0])>5. or max(abs(s[1]+end[1]) for s in (top,bottom))>.018:
        return None
    dx=end[0]*(1 if team=="red" else -1)
    dy=.5*(top[0]+bottom[0])
    return dict(projected_minus_field_mm=[dx,dy],support=[end[2],top[2],bottom[2]],
                suspect_pose=bool(max(abs(dx),abs(dy))>12.))


def render(team="red",offset=(0.,0.),occluded=False,seed=2):
    """Known pinhole test. Render black floor lines through an inclined camera."""
    rng=np.random.default_rng(seed)
    pose=(750.,1000.,180.) if team=="red" else (2250.,1000.,0.)
    center=(116.,0.,240.)
    xy=nominal()["front"]
    # Nominal wide optical axes x forward, y right. uv vertical increases down.
    a=np.deg2rad(31.)
    x=xy[:,0]-116.
    depth=x*np.cos(a)+223.*np.sin(a)
    uv=np.stack([960+xy[:,1]*(960/np.tan(np.deg2rad(51)))/depth,
                 540+(223.*np.cos(a)-x*np.sin(a))*(540/np.tan(np.deg2rad(33.5)))/depth],1)
    cal=Calibration(dict(frame="robot",image_points=uv.tolist(),plane_points_mm=xy.tolist(),
                    image_size_px=[1920,1080],pixels_per_mm=1))
    source=np.full(SIZE[::-1],177,np.uint8)
    cv2.rectangle(source,(48,68),(448,668),209,-1)
    cv2.rectangle(source,(48,68),(448,668),30,3)
    cv2.circle(source,(248,353),33,40,-1)
    if occluded: cv2.rectangle(source,(350,157),(503,570),135,-1)
    source=np.clip(source+rng.normal(0,4,source.shape),0,255).astype(np.uint8)
    hom=cv2.getPerspectiveTransform(anchors(cal,center,pose,team),cal.source)
    image=cv2.warpPerspective(source,hom,(1920,1080),borderValue=177)
    return cv2.cvtColor(image,cv2.COLOR_GRAY2BGR),cal,center,(pose[0]+offset[0],pose[1]+offset[1],pose[2]),team


def benchmark():
    rows=[]
    for team in TEAMS:
        for delta in ((0.,0.),(17.,-15.),(-23.,21.),(8.,-4.)):
            sample=inspect(*render(team,delta))
            if sample is None: raise AssertionError("synthetic edge lost")
            error=float(np.linalg.norm(np.asarray(sample["projected_minus_field_mm"])-delta))
            assert error<2. and sample["suspect_pose"]==(max(map(abs,delta))>12.)
            rows.append(dict(team=team,offset_mm=delta,error_mm=error,**sample))
        assert inspect(*render(team,occluded=True)) is None
    return dict(source="synthetic",cases=rows,occluded_rejected=2)


if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--out",type=Path,required=True)
    cv2.setNumThreads(1)
    write(cmd.parse_args().out,benchmark())
