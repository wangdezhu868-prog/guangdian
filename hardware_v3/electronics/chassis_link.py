"""Offline WHEELTEC D / default GMR, no serial device opened and no auto-arm.
Field coordinates are +x right and +y down. Body coordinates are forward/left.
Driver must supply time.monotonic() capture times even during a referee pause.
"""
from dataclasses import dataclass
from functools import reduce
import math
from operator import xor
import struct


def tx(forward, left, ccw):
    values = (forward, left, ccw)
    if not all(math.isfinite(x) and abs(x) <= 2.0 for x in values):
        raise ValueError("invalid speed")
    payload=struct.pack(">BBBhhh",0x7b,0,0,*(round(x*1000) for x in values))
    return payload+bytes([reduce(xor,payload),0x7d])


ZERO=tx(0,0,0)


@dataclass(frozen=True)
class State:
    disabled:bool
    forward:float
    left:float
    ccw:float
    accel_raw:tuple
    gyro_raw:tuple
    battery_v:float


def decode(b):
    if (len(b)!=24 or b[0]!=0x7b or b[1] not in (0,1) or b[-1]!=0x7d or
            b[22]!=reduce(xor,b[:22])):
        raise ValueError("invalid WHEELTEC feedback")
    vals=struct.unpack(">9hH",b[2:22])
    return State(bool(b[1]),*(x/1000 for x in vals[:3]),vals[3:6],vals[6:9],vals[-1]/1000)


class Stream:
    def __init__(self):
        self.buffer=bytearray()
        self.bad=0

    def feed(self,data):
        self.buffer.extend(data)
        result=[]
        while len(self.buffer)>=24:
            idx=self.buffer.find(0x7b)
            if idx<0:
                self.buffer.clear()
                break
            del self.buffer[:idx]
            if len(self.buffer)<24: break
            try:
                result.append(decode(self.buffer[:24]))
            except ValueError:
                self.bad+=1
                del self.buffer[0]
            else:
                del self.buffer[:24]
        return result


def body_velocity(vx,vy,yaw_cw,heading_cw,wheel_limit=.30):
    # Rotor budget and proportional heading trim are commissioning limits,
    # not a measured model. WHEELTEC D wheel spacing terms = .093 + .085 m.
    if not all(math.isfinite(v) for v in (vx,vy,yaw_cw,heading_cw,wheel_limit)):
        raise ValueError("nonfinite motion")
    if not .002<wheel_limit<=.65 or math.hypot(vx,vy)>.75:
        raise ValueError("unvalidated velocity")
    err=math.remainder(yaw_cw-heading_cw,2*math.pi)
    if abs(err)>math.radians(12):
        raise ValueError("heading lost")
    c,s=math.cos(yaw_cw),math.sin(yaw_cw)
    x,y=c*vx+s*vy,s*vx-c*vy
    z=max(-.25,min(.25,2.*err))
    factor=min(1.,(wheel_limit-.002)/(abs(x)+abs(y)+.178*abs(z)+1.e-8))
    return x*factor,y*factor,z*factor


def command_frame(cmd,*,now,cmd_time,feedback_time,pose_time,yaw_cw,heading_cw,
                  feedback,permit=False,stopped=True,wheel_limit=.30):
    """An outer physical gate grants permit. Only send while above inputs stay current.
    cmd_time is the ORIGINAL decision timestamp, never the serial heartbeat time.
    """
    if permit is not True or stopped is not False or not isinstance(feedback,State) or feedback.disabled:
        return ZERO,"inhibit"
    try:
        if not all(math.isfinite(t) and t>=0 for t in (now,cmd_time,feedback_time,pose_time)):
            return ZERO,"bad_time"
        if not (0<=now-cmd_time<.22 and 0<=now-feedback_time<.12 and 0<=now-pose_time<.10):
            return ZERO,"stale"
        if not isinstance(cmd,dict) or not cmd.get("action") or cmd.get("action") in ("stop","hold_goal"):
            return ZERO,"stationary"
        x,y=cmd["vx_m_s"],cmd["vy_m_s"]
        if x==0 and y==0: return ZERO,"stationary"
        return tx(*body_velocity(x,y,yaw_cw,heading_cw,wheel_limit)),"ok"
    except (TypeError,ValueError,KeyError,OverflowError):
        return ZERO,"invalid"


def wall_fix(prior,yaw,now,samples):
    """Adapt delayed displaced URM09 reflections to localization.estimate_pose.
    Each sample=(face,t_capture_s,cm,odom_x_then_mm,odom_y_then_mm,yaw_then_cw).
    The odometry positions must be in the same continuous frame as prior.
    Angles use clockwise positive. Face 0,1,2,3 = front,left,rear,right.
    """
    from localization import estimate_pose
    if not math.isfinite(now) or now<0: raise ValueError("time")
    newest={}
    for face,t,cm,ox,oy,q in samples:
        if (face not in range(4) or not all(math.isfinite(v) for v in (t,cm,ox,oy,q))
                or t<0 or not 0<=now-t<=.24 or not 2<=cm<=500): continue
        if face in newest and newest[face][0]>=t: continue
        a=q-face*math.pi/2
        # Every rotated holder is 80 mm to the left of its outward axis.
        dx=(145+10*cm)*math.cos(a)+80*math.sin(a)+ox-prior[0]
        dy=(145+10*cm)*math.sin(a)-80*math.cos(a)+oy-prior[1]
        newest[face]=(t,math.atan2(dy,dx)-yaw,math.hypot(dx,dy))
    bearing=[v[1] for v in newest.values()]
    ranges=[v[2] for v in newest.values()]
    return estimate_pose(prior,yaw,bearing,ranges,echo_sigma_mm=25.)


def from_vision(loop,t,packet,own_xy,opponent_xy=None):
    """Inject only a CONFIRMED visual target. This emulates the measured XY
    interface in regular time, no ranging beam is treated as a vehicle.
    Pose must be interpolated to exposure and newer pose published separately.
    """
    loop.pose(t,own_xy)
    accepted=loop.camera(t,packet,opponent_xy)
    if accepted and opponent_xy is not None and not loop.golden:
        loop.radar(t,opponent_xy)
    return accepted
