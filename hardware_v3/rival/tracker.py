"""Single opponent, calibrated camera observations, SI clock and millimetres.

A Kalman filter is maintained in field coordinates, not in pixel coordinates.
No camera opening or motor control. Public use from the project root.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math
from typing import Mapping

import cv2
import numpy as np

from vision.detect import Calibration

# Measured optical center required on a real assembly. Nominals below match
# hardware_v3/mechanical. Local axes are x forward, y RIGHT (vision.detect).
NOMINAL={"front":(116.,0.,240.), "rear":(-116.,0.,240.),
         "left":(0.,-139.,240.), "right":(0.,139.,240.)}
CHI2_GATE_2D_99=9.21034


def _array(a,n,reason):
    v=np.asarray(a,dtype=float)
    if v.shape!=(n,) or not np.isfinite(v).all(): raise ValueError(reason)
    return v


def _rotation(angle):
    a=math.radians(angle)
    return np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])


def _time(t):
    if isinstance(t,bool) or not math.isfinite(t) or t<0: raise ValueError("bad_time")
    return float(t)


def _pose(p):
    x,y,a=_array(p,3,"pose_missing")
    if not (0<=x<=3000 and 0<=y<=2000): raise ValueError("pose_outside")
    return x,y,a


class PoseBuffer:
    """Bracket exposure with two measured poses. No nearest-pose extrapolation."""
    def __init__(self,max_gap=.10):
        self.data=deque(maxlen=128)
        if not (0<max_gap<=.25): raise ValueError("pose gap")
        self.max_gap=max_gap

    def reset(self): self.data.clear()

    def push(self,t,pose):
        t=_time(t)
        if self.data and t<=self.data[-1][0]: return False
        self.data.append((t,_pose(pose)))
        return True

    def __call__(self,t):
        t=_time(t)
        newer=None
        for ts,v in reversed(self.data):
            if ts==t: return v
            if ts<t:
                if newer is None or newer[0]-ts>self.max_gap+1e-9: break
                a=(t-ts)/(newer[0]-ts)
                p=newer[1]
                return (v[0]+a*(p[0]-v[0]),v[1]+a*(p[1]-v[1]),
                        v[2]+a*math.remainder(p[2]-v[2],360.))
            newer=(ts,v)
        return None


@dataclass(frozen=True)
class Fix:
    time_s:float
    xy:tuple
    velocity:tuple
    cameras:tuple
    sigma_mm:tuple


@dataclass
class Measurement:
    camera:str
    time_s:float
    xy:np.ndarray
    covariance:np.ndarray
    score:float
    anchor_xy:np.ndarray
    center_method:str


class CameraPlane:
    """Convert an undistorted pixel through the rig's chess-top homography."""
    def __init__(self,name,config,center):
        if name not in NOMINAL: raise ValueError("unknown camera")
        self.name=name
        self.cal=Calibration(config)
        if self.cal.frame!="robot": raise ValueError("need moving robot calibration")
        self.height=float(config.get("plane_z_mm",17.))
        self.c=_array(center,3,"bad_camera_center")
        if not (0<=self.height<self.c[2]<=300 and np.all(np.abs(self.c[:2])<=150)):
            raise ValueError("invalid camera height or position")
        self.H=self.cal.transform.astype(float)
        self.size=tuple(self.cal.source_size)
        if (len(self.size)!=2 or any(int(n)!=n or n<16 for n in self.size)
                or np.any(self.cal.source<0) or np.any(self.cal.source>=self.size)):
            raise ValueError("bad calibration image domain")

    def local(self,u,v,z):
        # A ray meets two parallel planes at distances proportional to
        # camera height minus plane height. Never use chess top as the floor.
        p=self.H@np.array([u,v,1.])
        if abs(p[2])<1e-8: raise ValueError("horizon")
        chess=p[:2]/p[2]/self.cal.scale+self.cal.minimum
        return self.c[:2]+(chess-self.c[:2])*(self.c[2]-z)/(self.c[2]-self.height)

    def project(self,d,pose,*,half_depth_mm=None,assume_axis_aligned=False,
                min_score=.60,pose_sigma_mm=18.,yaw_sigma_deg=1.5):
        x,y,a=_pose(pose)
        t=_time(d["time_s"])
        if d["camera"]!=self.name: raise ValueError("wrong_camera")
        if tuple(d["image_size_px"])!=self.size: raise ValueError("image_size")
        if d.get("truncated") or d.get("occluded"): raise ValueError("blocked_contact")
        w,h=self.size
        # Image-space coordinates are always in the calibrated frame. When
        # inference ran on a resized *full* image, each detector pixel spans
        # (sx,sy) original pixels. Legacy producers default to the native grid.
        sx=sy=1.
        domain=self.cal.source
        if "detector_size_px" in d:
            gw,gh=_array(d["detector_size_px"],2,"detector_size")
            if not (16<=gw<=65536 and 16<=gh<=65536 and gw.is_integer() and gh.is_integer()):
                raise ValueError("detector_size")
            sx,sy=w/gw,h/gh
            domain=np.ascontiguousarray(domain/[sx,sy],dtype=np.float32)
        score=float(d["confidence"])
        if not min_score<=score<=1: raise ValueError("confidence")
        box=None
        if d.get("bbox_xyxy") is not None:
            l,top,r,b=_array(d["bbox_xyxy"],4,"bad_bbox")
            if not (sx<=l<r<w-sx and sy<=top<b<h-sy and r-l>=8*sx and b-top>=8*sy):
                raise ValueError("bbox_clipped")
            box=l,top,r,b
        explicit=d.get("contact_uv") is not None
        kind=d.get("contact_type","near_face")
        if explicit:
            u,v=_array(d["contact_uv"],2,"bad_contact")
            q=float(d["contact_confidence"])
            if not min_score<=q<=1: raise ValueError("contact_confidence")
            score=min(score,q)
            if box is not None and kind=="near_face" and not (l<=u<=r and b-.25*(b-top)<=v<=b+3.*sy):
                raise ValueError("contact_not_lower_edge")
            if box is not None and kind=="center" and not (l<=u<=r and top<=v<=b+3.*sy):
                raise ValueError("center_outside_box")
        elif box is not None and kind=="near_face":
            u,v=(l+r)/2,b
        else:
            raise ValueError("need_contact")
        if not (sx<=u<w-sx and sy<=v<h-sy): raise ValueError("pixel_bounds")
        if cv2.pointPolygonTest(domain,(float(u/sx),float(v/sy)),True)<2.:
            raise ValueError("uncalibrated_area")
        z=float(d.get("contact_z_mm",0.))
        if not 0<=z<=80 or z>=self.c[2]: raise ValueError("unknown_contact_height")
        R=_rotation(a)
        self_xy=np.array([x,y])
        local=self.local(u,v,z)
        anchor=self_xy+R@local
        bearing=R@(local-self.c[:2])
        norm=np.linalg.norm(bearing)
        if not np.isfinite(norm) or norm<10.: raise ValueError("bad_ray")
        bearing/=norm
        center=anchor.copy()
        method=kind
        extra=0.
        if kind=="near_face":
            depth=d.get("half_depth_mm",half_depth_mm)
            if depth is None or not 0<float(depth)<=150.: raise ValueError("unknown_depth")
            if d.get("normal_cw_deg") is not None:
                angle=float(d["normal_cw_deg"])
                if not math.isfinite(angle): raise ValueError("bad_normal")
                axis=_rotation(angle)[:,0]
                method="face_normal"
            elif assume_axis_aligned:
                i=int(np.argmax(abs(bearing)))
                axis=np.zeros(2);axis[i]=np.sign(bearing[i])
                method="assumed_axes"
                extra=20.
            else:
                raise ValueError("unknown_normal")
            # Near the corner a bottom-centre pixel can be on a different face.
            if axis@bearing<math.cos(math.radians(57. if explicit else 24.)):
                raise ValueError("ambiguous_face")
            center=anchor+axis*float(depth)
        elif kind!="center": raise ValueError("bad_contact_type")
        if not (0<=anchor[0]<=3000 and 0<=anchor[1]<=2000 and
                0<=center[0]<=3000 and 0<=center[1]<=2000):
            raise ValueError("field_bounds")
        if np.linalg.norm(center-self_xy)<155.: raise ValueError("ego_overlap")
        # First-order propagation of pixel and heading errors. These are tuning
        # priors, not experimentally calibrated probabilities.
        # Differentiate by one detector pixel along each axis. This keeps
        # the same finite-difference estimate as the native 320x192 path.
        J=R@np.column_stack((self.local(u+sx,v,z)-local,self.local(u,v+sy,z)-local))
        sigma=(1.5 if explicit else 4.)/score
        angle_j=R@np.array([-local[1],local[0]])*math.radians(yaw_sigma_deg)
        C=(sigma*sigma)*(J@J.T)+np.outer(angle_j,angle_j)
        C+=np.eye(2)*(pose_sigma_mm**2+extra**2+(8. if explicit else 42.)**2)
        if not np.isfinite(C).all() or np.linalg.eigvalsh(C)[-1]>150.**2:
            raise ValueError("ill_conditioned")
        return Measurement(self.name,t,center,C,score,anchor,method)


class RivalTracker:
    """SORT-style constant velocity Kalman tracker. No prediction-only returns.

    Filters in field millimetres. Observe separate MINIMUM two capture
    instants before publishing. Use reset() whenever the round clock resets.
    """
    def __init__(self,calibrations:Mapping,*,centers=None,half_depth_mm=None,
                 assume_axis_aligned=False,max_age=.30,skew=.035,track_timeout=.45,
                 min_score=.60,sigma_accel=1300.,pose_sigma_mm=18.,yaw_sigma_deg=1.5):
        if not calibrations or not set(calibrations)<=set(NOMINAL):
            raise ValueError("known camera names and at least one calibration required")
        if not (0<=skew<.1 and 0<max_age<=track_timeout<=.45 and 0<min_score<=1
                and 0<sigma_accel<=10000 and 0<pose_sigma_mm<150 and 0<yaw_sigma_deg<=15):
            raise ValueError("invalid filter limits")
        if half_depth_mm is not None and not 0<half_depth_mm<=150: raise ValueError("half depth")
        c=NOMINAL if centers is None else centers
        self.cameras={k:CameraPlane(k,v,c[k]) for k,v in calibrations.items()}
        self.options=dict(half_depth_mm=half_depth_mm,assume_axis_aligned=assume_axis_aligned,
                          min_score=min_score,pose_sigma_mm=pose_sigma_mm,yaw_sigma_deg=yaw_sigma_deg)
        self.sigma_accel=sigma_accel
        self.max_age=max_age
        self.skew=skew
        self.timeout=track_timeout
        self.reset()

    def reset(self):
        self.x=None
        self.P=None
        self.last=-1.
        self.now=-1.
        self.seen={}
        self.hits=0
        self.rejected=Counter()
        self.last_packet=-1.

    def _predict(self,t):
        dt=t-self.last
        F=np.eye(4)
        F[0,2]=F[1,3]=dt
        G=np.vstack((.5*dt**2*np.eye(2),dt*np.eye(2)))
        return F@self.x,F@self.P@F.T+(self.sigma_accel**2)*(G@G.T)

    def _joint(self,candidates):
        # Motion-compensate small skew to latest accepted timestamp. Equal
        # covariance intersection avoids assuming independent pose errors.
        t=max(m.time_s for m in candidates)
        means=[];info=[]
        for m in candidates:
            dt=t-m.time_s
            mu=m.xy if self.x is None else m.xy+self.x[2:]*dt
            C=m.covariance+np.eye(2)*(1000.*dt)**2
            if any(np.linalg.norm(mu-v)>120. for v in means):
                self.rejected["conflicting_views"]+=1
                return None
            means.append(mu)
            info.append(np.linalg.inv(C))
        C=np.linalg.inv(np.mean(info,axis=0))
        z=C@np.mean([i@v for i,v in zip(info,means)],axis=0)
        return t,z,C

    def _collect(self,detections,pose_at,now):
        chosen={}
        conflict=set()
        pending={}
        for d in detections:
            if not isinstance(d,Mapping):
                self.rejected["bad_row"]+=1
                continue
            try:
                cam=d["camera"]
                t=_time(d["time_s"])
                if cam not in self.cameras: raise ValueError("unknown_camera")
                if t>now+1.e-9 or now-t>=self.max_age-1.e-9: raise ValueError("stale_or_future")
                if t<=max(self.seen.get(cam,-1.),self.last): raise ValueError("duplicate")
                pose=pose_at(t)
                if pose is None: raise ValueError("pose_missing")
                m=self.cameras[cam].project(d,pose,**self.options)
            except (KeyError,TypeError,ValueError,IndexError,OverflowError) as ex:
                self.rejected[str(ex)[:60] or "invalid"]+=1
                continue
            pending[cam]=max(pending.get(cam,-1.),t)
            if self.x is not None:
                xp,Pp=self._predict(t)
                residual=m.xy-xp[:2]
                S=Pp[:2,:2]+m.covariance
                d2=residual@np.linalg.solve(S,residual)
                if d2>CHI2_GATE_2D_99:
                    self.rejected["motion_gate"]+=1
                    continue
            prev=chosen.get(cam)
            if prev is not None and prev.time_s==t and np.linalg.norm(prev.xy-m.xy)>120.:
                conflict.add((cam,t))
            if prev is None or (t,m.score)>(prev.time_s,prev.score): chosen[cam]=m
        self.seen.update(pending)
        for cam,t in conflict:
            if chosen[cam].time_s==t:
                del chosen[cam]
                self.rejected["conflicting_boxes"]+=1
        if not chosen: return []
        latest=max(m.time_s for m in chosen.values())
        views=[m for m in chosen.values() if latest-m.time_s<=self.skew+1e-9]
        self.rejected["skew"]+=len(chosen)-len(views)
        return views

    def update(self,detections,pose_at,now):
        now=_time(now)
        if now<self.now: raise ValueError("clock reversed; reset the tracker")
        self.now=now
        if self.x is not None and now-self.last>=self.timeout-1.e-9:
            self.x=None
            self.P=None
            self.hits=0
        views=self._collect(detections,pose_at,now)
        if not views: return None
        joint=self._joint(views)
        if joint is None: return None
        t,z,R=joint
        if not (0<=z[0]<=3000 and 0<=z[1]<=2000):
            self.rejected["outside"]+=1
            return None
        if self.x is None:
            self.x=np.r_[z,0.,0.]
            self.P=np.diag([0.,0.,500.**2,500.**2])
            self.P[:2,:2]=R
            self.last=t
            self.hits=1
            return None
        if t-self.last<.015-1e-9:
            self.rejected["too_close"]+=1
            return None
        x,P=self._predict(t)
        # Kalman correction in Joseph form, as in FilterPy.
        K=np.linalg.solve(P[:2,:2]+R,P[:2,:]).T
        result=x+K@(z-x[:2])
        A=np.eye(4);A[:,:2]-=K
        cov=A@P@A.T+K@R@K.T
        if (not np.isfinite(result).all() or not np.isfinite(cov).all() or
                not (0<=result[0]<=3000 and 0<=result[1]<=2000)):
            self.rejected["bad_update"]+=1
            return None
        self.x=result;self.P=cov
        self.last=t;self.hits+=1
        return Fix(t,tuple(map(float,result[:2])),tuple(map(float,result[2:])),
                   tuple(sorted(m.camera for m in views)),tuple(np.sqrt(np.diag(cov)[:2]).tolist()))

    def ingest(self,loop,detections,pose_at,now,packet,*,view_times=None):
        """One completed camera group. Caller supplies fresh pose separately.

        Golden SensorLoop couples opponent and camera times. Suppress an
        unsynchronized target instead of stamping it with a different exposure.
        Only one producer should write the loop's camera and tracker channels.
        """
        t=_time(packet["time_s"])
        now=_time(now)
        if t<=self.last_packet or t>now+1e-9 or now-t>=self.max_age-1e-9:
            self.rejected["packet_age"]+=1
            return None
        if packet.get("frame")!="field" or packet.get("units")!="mm":
            raise ValueError("mm field packet required")
        if view_times is not None:
            if not view_times or abs(max(_time(v) for v in view_times.values())-t)>1.e-9:
                raise ValueError("camera packet clock does not agree with exposure group")
        self.last_packet=t
        rows=[]
        for d in detections:
            try:
                dt=t-_time(d["time_s"])
                if not -1.e-9<=dt<=self.skew+1.e-9:
                    self.rejected["packet_skew"]+=1
                    continue
                if view_times is not None and abs(_time(view_times[d["camera"]])-d["time_s"])>1.e-9:
                    self.rejected["wrong_exposure"]+=1
                    continue
                if "views" in packet and d["camera"] not in packet["views"]:
                    self.rejected["unknown_packet_view"]+=1
                    continue
            except (TypeError,ValueError,KeyError,OverflowError):
                self.rejected["malformed_detection"]+=1
                continue
            rows.append(d)
        fix=self.update(rows,pose_at,now)
        if loop.golden and fix is not None and abs(t-fix.time_s)>1.e-8:
            self.rejected["gold_unsynced"]+=1
            fix=None
        if not loop.camera(t,packet,fix.xy if loop.golden and fix is not None else None):
            self.rejected["camera_not_accepted"]+=1
            return None
        if not loop.golden and fix is not None and not loop.radar(fix.time_s,fix.xy,fix.velocity):
            self.rejected["tracker_not_accepted"]+=1
            return None
        return fix
