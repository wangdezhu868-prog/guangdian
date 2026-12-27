"""Select a lateral return cue from anonymous, timestamped field observations.

No identity, velocity annotation, scene timing, camera driver or motor output.
Field in mm. Facing own west goal, positive Y is the vehicle's left.
"""
from dataclasses import dataclass
from math import hypot, isfinite

from scipy.optimize import linear_sum_assignment

WIDTH = 294.
RADIUS = 33.5
LINE = 400.
CROSS = LINE - RADIUS
Y = 1000.
CLEAR = WIDTH/2+RADIUS
NET = 300.-RADIUS
AGE = 150
SPEED = 3.  # mm/ms, matching gate for these simulated incoming trajectories
METHODS = ("near","rear","track","hybrid")


def check(condition,why):
    if not condition:
        raise ValueError(why)


def xy(point):
    x,y = point
    check(all(type(v) in (int,float) and isfinite(v) for v in (x,y)) and
          0.<=x<=3000. and 0.<=y<=2000.,"invalid field point")
    return float(x),float(y)


@dataclass(frozen=True)
class Frame:
    ms: int
    ready: int
    car: tuple
    points: tuple

    @classmethod
    def from_centres(cls,ms,ready,car,points):
        check(type(ms) is int and type(ready) is int and 0<=ms<=ready,"invalid exposure")
        values = tuple(sorted(xy(p) for p in points))
        check(len(values)<=32,"too many disks")
        return cls(ms,ready,xy(car),values)


def assign(previous,current,error):
    """Spatial version of push_follow.paired with a cadence-scaled miss column.

    Match after sorting anonymous coordinates. A strip crossing may take more
    than one disk diameter per frame, so use a speed limit in mm/ms.
    """
    if not previous or not current.points or not previous.points:
        return {}
    dt = current.ms-previous.ms
    if not (0<dt<=AGE and previous.ready<=current.ready):
        return {}
    cap = dt*SPEED+2.*hypot(error,error)
    costs = [[hypot(x-u,y-v) for u,v in current.points]+[cap]*len(previous.points)
             for x,y in previous.points]
    src,dest = linear_sum_assignment(costs)
    return {int(j):int(i) for i,j in zip(src,dest,strict=True)
            if j<len(current.points) and costs[i][j]<cap}


def approach(a,b,dt,error):
    """Straight-line intersection with the whole-piece goal, no future drag or labels."""
    dx,dy = a[0]-b[0],b[1]-a[1]
    if dx<=2.*error:
        return None
    factor = (b[0]-CROSS)/dx
    projected = b[1]-Y+factor*dy
    if abs(projected)>NET:
        return None
    return factor*dt


class Selector:
    """Causal per-frame proposal. Only delivered suggestions may be consumed."""
    def __init__(self,method,error_mm=0.,*,max_x_mm=1100.):
        check(method in METHODS and isfinite(error_mm) and 0<=error_mm<=RADIUS,"bad configuration")
        check(type(max_x_mm) in (float,int) and isfinite(max_x_mm)
              and LINE+RADIUS<max_x_mm<=3000.,"invalid field limit")
        self.max_x = max_x_mm
        self.method,self.error = method,error_mm
        self.previous = None

    def step(self,frame):
        old = self.previous
        check(not old or (old.ms<frame.ms and old.ready<=frame.ready),"out of order")
        self.previous = frame
        if frame.ready-frame.ms>AGE:
            return None
        # Front of the goal is the same cutoff as incoming_choice.select.
        # Rear-only alternatives do not need to know which disk was just sent.
        bound = LINE+RADIUS
        if self.method!="near":
            bound = max(bound,frame.car[0]+CLEAR)
        candidates = [i for i,(x,y) in enumerate(frame.points)
                      if bound+self.error<x<=self.max_x and abs(y-Y)>self.error]
        if not candidates:
            return None
        pairs = {}
        if self.method=="track" or self.method=="hybrid" and len(candidates)>1:
            pairs = assign(old,frame,self.error)
            ranked = []
            for i in candidates:
                if i not in pairs:
                    continue
                eta = approach(old.points[pairs[i]],frame.points[i],frame.ms-old.ms,self.error)
                if eta is not None:
                    ranked.append((eta,i))
            if not ranked:
                return None
        else:
            ranked = [(frame.points[i][0],i) for i in candidates]
        ranked.sort()
        # Opposite sides with indistinguishable priority cannot justify a direction.
        cost,i = ranked[0]
        point = frame.points[i]
        side = 1 if point[1]>Y else -1
        if any(abs(q-cost)<1.e-6 and (frame.points[j][1]-Y)*side<0 for q,j in ranked[1:]):
            return None
        return dict(ms=frame.ready,side=side,xy=list(point),candidates=len(candidates),
                    previous_xy=list(old.points[pairs[i]]) if i in pairs else None)


def dispatch(events,resume_ms,end_ms=3000):
    """First update of the 40 ms return loop with a delivered, age-valid proposal."""
    check(type(resume_ms) is int and type(end_ms) is int and 0<=resume_ms<=end_ms,"return clock")
    result = None
    previous = -1
    for capture,event in events:
        check(type(capture) is int and capture>previous,"capture order")
        previous = capture
        if event is None:
            continue
        ready = event["ms"]
        check(type(ready) is int and ready>=capture and event["side"] in (-1,1),"bad delivery")
        slot = resume_ms+40*max(0,(ready-resume_ms+39)//40)
        if slot>=end_ms or slot-capture>AGE:
            continue
        if result is None or slot<=result["ms"]:
            result = dict(ms=slot,capture_ms=capture,ready_ms=ready,side=event["side"],proposal=event)
    return result
