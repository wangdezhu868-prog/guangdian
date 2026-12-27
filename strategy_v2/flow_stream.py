"""Non-blocking sensor ingress. All timestamps use seconds on the same round clock."""
import copy
import math
from threading import Lock

from strategy_v2.portable_runtime import _field_pose, _finite_pair


def stamp(t):
    if not math.isfinite(t) or t<0.:
        raise ValueError("Use a nonnegative exposure time in match seconds")
    return float(t)


class SensorLoop:
    """Each callback publishes a complete measurement. The control thread never waits for inference.

    Call tick every 150 ms. The caller runs the detector separately and provides
    field-frame localization, not raw encoder ticks. Gaps require live recovery.
    """
    def __init__(self, policy):
        self.policy=policy
        self.lock=Lock()
        self.reset()

    def reset(self, *, golden=False):
        # Reset on the control thread. Stop producers or drain delayed old-round data first.
        with self.lock:
            self.data={}
            self.consumed={}
            self.clock=-1.
            self.golden=golden
            self.ended=False
            self.recover=False
        self.policy.reset(golden=golden)

    def _push(self,key,t,payload):
        t=stamp(t)
        with self.lock:
            if self.ended or (key in self.data and self.data[key][0]>=t):
                return False
            self.data[key]=(t,payload)
        return True

    def pose(self,t,xy):
        return self._push("pose",t,_field_pose("own_xy",xy))

    def camera(self,t,packet,opponent_xy=None):
        if packet.get("units")!="mm" or packet.get("frame")!="field":
            raise ValueError("Rectify camera detections to field mm at exposure time")
        frame=copy.deepcopy(packet)
        frame["time_s"]=stamp(t)
        other=None if opponent_xy is None else _field_pose("camera opponent",opponent_xy)
        return self._push("camera",t,(frame,other))

    def radar(self,t,xy,velocity=None):
        vel=None if velocity is None else _finite_pair("opponent velocity",velocity)
        return self._push("radar",t,(_field_pose("radar opponent",xy),vel))

    def _stop(self,reason):
        self.recover=True
        return dict(action="stop",decision_reason=reason,vx_m_s=0.,vy_m_s=0.,skill=None)

    def tick(self,now):
        now=stamp(now)
        with self.lock:
            data=self.data.copy()
            if self.ended or now>=(60. if self.golden else 120.):
                self.ended=True
                return self._stop("end")
            if now<=self.clock:
                raise ValueError("Call reset for a new round or use a strictly increasing clock")
            gap=now-self.clock if self.clock>=0. else 0.
            self.clock=now
        if gap>.45+1.e-8:
            return self._stop("control_timeout")
        required={"pose":.30,"camera":.60}
        if not self.golden:
            required["radar"]=.45
        for key,ttl in required.items():
            if key not in data or now-data[key][0]>=ttl-1.e-8:
                return self._stop(key+"_timeout")
            if data[key][0]>now+1.e-8:
                return self._stop("clock_mismatch")
        if self.recover:
            self.policy.reset(golden=self.golden)
            self.consumed.clear()
            self.recover=False
        cam,(packet,other)=data["camera"]
        kwargs=dict(own_xy=data["pose"][1],elapsed_s=now,new_cam=cam>self.consumed.get("camera",-1.))
        self.consumed["camera"]=cam
        if self.golden:
            kwargs.update(camera_opponent_xy=other)
        else:
            rt,(pos,vel)=data["radar"]
            if rt>self.consumed.get("radar",-1.):
                kwargs.update(tracker_opponent_xy=pos,tracker_opponent_vxy=vel)
                self.consumed["radar"]=rt
        result=self.policy.command(packet,**kwargs)
        result["sample_age_s"]={s:round(now-data[s][0],5) for s in required}
        return result
