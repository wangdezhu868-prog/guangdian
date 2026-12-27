"""Image-only side and motion evidence. No calibration, odometry or publication."""
from collections import deque
from math import isfinite
from statistics import median

from .edge_flow import Flow

SPAN = 200
DEADBAND = 16.       # one output stride on the 320px grid
THRESHOLD = DEADBAND*1000./SPAN


class Trend:
    """Theil-Sen slope (as in scipy.stats.theilslopes) on a short causal window."""
    def __init__(self):
        self.points = deque()
        self.last = -1

    def step(self,ms,x,*,side_at=None):
        if type(ms) is not int or ms<0 or ms<=self.last:
            raise ValueError("non-monotonic exposure")
        u = x if side_at is None else side_at
        if x is not None and (not isfinite(x) or not 0.<=u<=320.):
            raise ValueError("invalid image point")
        if ms-self.last>100:
            self.points.clear()
        self.last = ms
        while self.points and self.points[0][0]<ms-SPAN:
            self.points.popleft()
        if x is None:
            return None
        if self.points and ms-self.points[-1][0]>100:
            self.points.clear()
        self.points.append((ms,x))
        if len(self.points)<3 or ms-self.points[0][0]<100:
            return None
        speed = median((b-a)*1000./(v-u) for u,a in self.points for v,b in self.points if v>u)
        side = 1 if u>=160.+DEADBAND else -1 if u<=160.-DEADBAND else 0
        directed = side*speed
        phase = "in" if directed<=-THRESHOLD else "out" if directed>=THRESHOLD else "unclear"
        return dict(phase=phase,side=side,u=round(u,3),du_px_s=round(speed,3),n=len(self.points))


class Monitor:
    """Use on a single stream of rectified 320x192 front exposures in milliseconds.

    The old detector anchors the flow baseline. The visible-box network operates
    independently. Neither measurement is a metric opponent pose.
    """
    def __init__(self,detector):
        self.detector = detector
        self.reset()

    def reset(self):
        self.flow = Flow()
        self.anchor = None
        self.motion,self.visible = Trend(),Trend()
        self.path = 0.

    def step(self,im,ms,center_box=None):
        if type(ms) is not int or ms<0 or ms<=self.visible.last:
            raise ValueError("exposure order")
        found = self.detector.detect(im)
        box = None if found is None else found["box"]
        u = (box[0]+box[2])*.5 if box else None
        estimate = self.visible.step(ms,u)
        flow = self.flow.step(im,ms,center_box)
        if center_box is not None:
            self.anchor = (center_box[0]+center_box[2])*.5
        elif flow is not None and self.anchor is not None:
            self.anchor += flow["dx_px"]
        else:
            self.anchor = None
        if flow is None:
            self.motion = Trend()
            self.path = 0.
        else:
            self.path += flow["dx_px"]
        # Use only the integrated LK increments for velocity. Re-seeding a
        # bounding box must not turn a detector jump into a velocity estimate.
        if self.anchor is None or not 0<=self.anchor<=320.:
            result = None
            self.motion = Trend()
        else:
            result = self.motion.step(ms,self.path,side_at=self.anchor)
        return dict(ms=ms,proposal=found,edge=estimate,lk=result,flow=flow)
