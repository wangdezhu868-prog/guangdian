"""Offline bench trajectories, calibrated reference interpolation and rectangle clearances."""
from __future__ import annotations
import math
import numpy as np
from .log import check,stamp
from .sync import ClockMap


def rotation(rad):
    a,b=math.cos(rad),math.sin(rad)
    return np.array([[a,-b],[b,a]])


def gaps(a,b,sa,sb):
    """Vectorized exact distance between two oriented rectangles, including diagonal gaps.

    Input pose [x_mm,y_mm,yaw_clockwise_rad]. Separation via vertex-edge
    distances; overlapping rectangles yield the signed SAT penetration.
    """
    a=np.asarray(a,float).reshape(-1,3)
    b=np.asarray(b,float).reshape(-1,3)
    sa,sb=np.asarray(sa,float)/2,np.asarray(sb,float)/2
    def edges(pose,size):
        cs=np.cos(pose[:,2]);sn=np.sin(pose[:,2])
        axes=np.stack((np.stack((cs,sn),1),np.stack((-sn,cs),1)),axis=1)
        vertices=pose[:,None,:2]+(np.array([[1,1],[1,-1],[-1,-1],[-1,1]])*size)@axes
        return axes,vertices
    A,P=edges(a,sa)
    B,Q=edges(b,sb)
    axes=np.concatenate([A,B],axis=1)
    p=P@axes.swapaxes(1,2)
    q=Q@axes.swapaxes(1,2)
    signed=np.maximum(p.min(1)-q.max(1),q.min(1)-p.max(1)).max(1)
    def nearest(points,pose,basis,size):
        r=(points-pose[:,None,:2])@basis.swapaxes(1,2)
        return np.linalg.norm(np.maximum(0.,np.abs(r)-size),axis=2).min(1)
    return np.where(signed<=0.,signed,np.minimum(nearest(P,b,B,sb),nearest(Q,a,A,sa)))


def drift(poses):
    """Maximum displacement from the median and maximum yaw deviation in degrees."""
    x=poses-np.median(poses,axis=0)
    return float(np.linalg.norm(x[:,:2],axis=1).max()),float(np.rad2deg(abs(x[:,2])).max())


class Reference:
    def __init__(self,header,streams,raw,config):
        check(raw["schema"]==1 and config["schema"]==1 and raw["source"]==config["source"] and
              config["run_id"]==header["run_id"],"wrong run or config")
        self.mode=config["mode"]
        self.with_dummy=self.mode!="open_brake"
        check(self.mode in ("hand_dummy","open_brake","fixed_brake"),"run mode")
        self.cfg=config
        self.quality=cfg=config["analysis"]
        for key in ("max_frame_gap_ms","max_sync_ms","stationary_radius_mm","stationary_yaw_deg",
                    "speed_window_s","rest_duration_s","max_tx_gap_ms","pre_duration_s",
                    "rest_speed_mm_s","max_prediction_age_ms","reference_error_mm","reference_yaw_error_deg"):
            check(math.isfinite(cfg[key]) and cfg[key]>0,key)
        check(math.isfinite(cfg["reserve_mm"]) and cfg["reserve_mm"]>=0,"reserve")
        self.sizes=[]
        for key in ("own","dummy"):
            size=np.asarray(config[key]["size_mm"],float)
            check(size.shape==(2,) and np.isfinite(size).all() and (size>0).all(),"footprint")
            self.sizes.append(size)
        segment=streams["segment"][0]
        self.start=stamp(segment["start_ns"])
        self.end=stamp(segment["end_ns"])
        self.length=self.seconds(self.end)
        fit=ClockMap(header,raw,streams["light"],config["sync"])
        ori=np.asarray(config["world_from_bench_mm_deg"],float)
        check(ori.shape==(3,) and np.isfinite(ori).all(),"world transform")
        yaw=math.radians(ori[2])
        R=rotation(yaw)
        converted=[]
        prev=-1
        seq=-1
        for frame in raw["events"]:
            sensor=stamp(frame["sensor_ns"])
            check(sensor>prev,"duplicate or reversed reference frame")
            prev=sensor
            if frame["seq"] is not None:
                check(stamp(frame["seq"])>seq,"invalid reference sequence")
                seq=frame["seq"]
            exposure=frame["exposure_us"]
            check(0<exposure<1.e6,"invalid shutter time")
            mid=sensor+round(exposure*500.)
            if fit.bounds and not fit.bounds[0]<=mid<=fit.bounds[1]: continue
            t,unc=fit.map(mid)
            converted.append((self.seconds(t),unc/1.e6+exposure*.0005,frame))
        check(len(converted)>4,"not enough synchronized references")
        times=np.array([r[0] for r in converted])
        check((np.diff(times)>0).all() and times[0]<=0 and times[-1]>=self.length,
               "reference does not span activity window")
        begin=int(np.searchsorted(times,0.,side="right"))-1
        end=int(np.searchsorted(times,self.length))+1
        rows=converted[begin:end]
        self.t=times[begin:end]
        self.max_error_ms=max(r[1] for r in rows)
        check(self.max_error_ms<=cfg["max_sync_ms"],"clock uncertainty too large")
        self.report=dict(clock=fit.report,uncertainty_ms=self.max_error_ms,raw_frames=len(rows))
        self.poses={}
        for key in ["own","dummy"] if self.with_dummy else ["own"]:
            kept=[(t,f[key]) for t,_,f in rows if f[key] is not None]
            check(len(kept)>=5,key+" target not observed")
            ts=np.array([r[0] for r in kept])
            check(ts[0]<=0 and ts[-1]>=self.length,key+" not bracketed")
            gap=float(max(np.diff(ts))*1000)
            check(gap<=cfg["max_frame_gap_ms"]+1.e-8,key+" reference gap")
            poses=np.asarray([r[1] for r in kept],float)
            check(poses.shape==(len(kept),3) and np.isfinite(poses).all(),"bad pose")
            poses[:,:2]=poses[:,:2]@R.T+ori[:2]
            poses[:,2]=np.unwrap(np.deg2rad(poses[:,2])+yaw)
            self.poses[key]=(ts,poses)
            self.report[key]=dict(usable=len(ts),missing=len(rows)-len(ts),max_gap_ms=gap)
        self.grid=np.r_[0.,self.t[(self.t>0)&(self.t<self.length)],self.length]
        self.own=self.at(self.grid)
        if self.with_dummy: self.dummy=self.at(self.grid,"dummy")

    def seconds(self,ns):
        return (stamp(ns)-self.start)/1e9

    def at(self,t,key="own"):
        x,y=self.poses[key]
        check(np.all(np.isfinite(t)) and np.min(t)>=x[0]-1.e-9 and np.max(t)<=x[-1]+1.e-9,
              "cannot extrapolate reference")
        return np.stack([np.interp(t,x,v) for v in y.T],axis=-1)

    def velocity(self,t,key="own"):
        """Local least-squares slope using real frames only, for offline measurement."""
        x,y=self.poses[key]
        use=np.abs(x-t)<=self.quality["speed_window_s"]*.5+1e-9
        tt=x[use]
        check(len(tt)>=3 and np.ptp(tt)>=.4*self.quality["speed_window_s"],"sparse velocity window")
        tt=tt-tt.mean()
        return (tt@y[use,:2])/(tt@tt)

    def gap_report(self):
        if not self.with_dummy: return None
        a,b=self.sizes
        values=gaps(self.own,self.dummy,a,b)
        j=int(values.argmin())
        r=self.quality
        # Each body contributes a center error and a vertex displacement.
        spatial=2*r["reference_error_mm"]+(np.linalg.norm(a)+np.linalg.norm(b))*math.sin(
             math.radians(min(180.,r["reference_yaw_error_deg"]))/2.)
        report=dict(min_sample_mm=float(values[j]),time_s=float(self.grid[j]),
            footprint_error_mm=float(spatial),reserve_mm=r["reserve_mm"],
            min_sample_minus_reserve_mm=float(values[j]-r["reserve_mm"]),
            possible_contact_at_samples=bool(values[j]<=spatial),conditional_margin_mm=None,
            conditional_contact_not_excluded=None)
        bound=r.get("relative_edge_speed_bound_mm_s")
        if bound is not None:
            check(math.isfinite(bound) and bound>0,"relative edge motion bound")
            # Refer to the nearest simultaneous pair of actually measured poses,
            # not interpolation across a lost frame.
            t=np.intersect1d(self.poses["own"][0],self.poses["dummy"][0])
            check(len(t)>=2 and t[0]<=0 and t[-1]>=self.length,"missing simultaneous pair")
            dt=float(np.diff(t).max())
            check(1000*dt<=r["max_frame_gap_ms"]+1e-8,"common camera gap")
            support=gaps(self.at(t),self.at(t,"dummy"),a,b)
            # A declared upper limit needs independent evidence. Reject even an
            # observed average closing rate above it after metrology allowances.
            check(np.all(np.abs(np.diff(support))<=bound*(np.diff(t)+.002*self.max_error_ms)+2*spatial),
                  "logged gap motion contradicts supplied speed bound")
            temporal=bound*(.5*dt+.001*self.max_error_ms)
            report.update(max_simultaneous_gap_ms=1000*dt,time_allowance_mm=temporal,
                    conditional_margin_mm=float(support.min()-spatial-temporal-r["reserve_mm"]),
                    conditional_contact_not_excluded=bool(support.min()-spatial-temporal<=0.))
        return report
