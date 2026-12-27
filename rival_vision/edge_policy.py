"""Experiment only. No camera-to-motor path.

The rear condition is an explicit fixture assumption, never inferred from no
boxes. The real observer cannot set it. All issued commands are simulation
requests in the paired-camera harness.
"""
from contextlib import contextmanager
import math

from hardware_v3.stop.log import check
from .edge_play import p,q,turn,EXTRA_MS
from .edge_signal import Monitor

MODES = ("watch","brake","room")
ZERO = dict(action="stop",vx_m_s=0.,vy_m_s=0.)
RETREAT = dict(action="active_recon_raid",vx_m_s=-.298,vy_m_s=0.)
# 328 mm protection plus two 150 ms decisions at the rival speed cap.
RANGE = 328.+.300*650.


def latest(events,now):
    # Intermediate frames may update trends but cannot stand in for a main pair.
    return next((e for e in events if e["ms"]==now-100 and e["ready"]<=now),None)


def rear_check(surveyed,xy,near_rear,obs,event):
    if surveyed is not True:
        return "unknown"
    if near_rear or event is None or event.get("views")!=["front","rear"]:
        return "rear_view"
    if not obs or len(event["pieces"])!=obs["pieces"]:
        return "unverified_pieces"
    x,y = xy
    # Simulated test strip behind the rear face, expanded for a 67 mm
    # disk, 34 mm buffer and up to 180 mm of reverse travel with braking.
    if not (340.<=x<=2853. and 215.<=y<=1785.):
        return "boundary"
    for a,b in event["pieces"]:
        if not (0<=a<=3000. and 0<=b<=2000.):
            return "invalid"
        if x-147.-180.-68.<=a<=x+68. and abs(b-y)<=147.+68.:
            return "piece"
    return "open"


def trigger(fix,xy,signal):
    if not fix or tuple(fix["cameras"])!=("front",) or signal is None or signal["phase"]!="out":
        return False
    dx,dy = [a-b for a,b in zip(fix["xy"],xy,strict=True)]
    return (0.<dx<=RANGE and abs(dy)<328. and signal["side"]*dy>0.
            and all(math.isfinite(v) for v in (*fix["xy"],*xy)))


class Response(p.Brake):
    """One short window per rollout. Never override no-fix, old or stopped control."""
    def __init__(self,style,events,mode,surveyed=False):
        super().__init__(style)
        check(style=="stale" and mode in MODES,"paired watch experiment only")
        self.events,self.mode,self.surveyed = events,mode,surveyed
        self.started = None
        self.closed = False

    def decide(self,now,row,cmd,state,rear):
        normal,ev = super().decide(now,row,cmd,state,rear)
        if self.mode=="watch" or self.closed:
            return normal,ev
        if ev["action"]!="native":
            self.closed |= self.started is not None
            return normal,ev
        ex,obs = row["policy_execution"],row["observation"]
        if self.started is not None and now-self.started>=450:
            self.closed = True
            return ZERO.copy(),dict(ev,action="clear")
        if (not ex or not obs or ex["execute"]["active_skill"]!=8 or cmd["action"] in ("stop","hold_goal")
                or not ex["route_input"]["remaining_mm"] or ex["route_input"]["remaining_mm"][0]!=[750.,1000.]):
            if self.started is not None:
                self.closed = True
                return ZERO.copy(),dict(ev,action="clear")
            return normal,ev
        xy = ex["route_input"]["car_v2"][:2]
        packet = latest(self.events,now)
        trend = packet["edge"] if packet else None
        if self.started is None:
            fresh = (row["policy_use"] or {}).get("fix")
            if not fresh or ev["age_ms"]!=100 or not trigger(obs["fix"],xy,trend):
                return normal,ev
            self.started = now
        clear = rear_check(self.surveyed,xy,rear,obs,packet)
        ok = packet is not None and trend is not None and trend["phase"]=="out"
        action = "room" if self.mode=="room" and ok and clear=="open" else "brake"
        if self.mode=="room" and action!="room":
            self.closed = True
        return (RETREAT if action=="room" else ZERO).copy(),dict(ev,action=action,
                    evidence_ms=None if packet is None else packet["ms"],rear=clear)


@contextmanager
def vehicle(events,mode,surveyed=False):
    class Trial(p.Vehicle):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.brake = Response(self.brake.style,events,mode,surveyed)
    with p.m.override(p,"Vehicle",Trial):
        yield


@contextmanager
def capture(net,events):
    """Tap the real detector input and the merged chess packet in a single offline worker."""
    monitor = Monitor(net)
    factory = p.c.closed_loop.GroundDetector
    infer = q.pipeline.CameraStack.infer

    def detector(*args,**kwargs):
        instance = factory(*args,**kwargs)
        actual = instance.detect
        def listen(im,camera,t):
            rows = actual(im,camera,t)
            if camera=="front":
                ms = round(t*1000)
                delay = {50:85+EXTRA_MS,100:55+EXTRA_MS,0:25+2*EXTRA_MS}[ms%150]
                item = monitor.step(im,ms,rows[0]["bbox_xyxy"] if rows else None)
                events.append(dict(item,ready=ms+delay))
            return rows
        instance.detect = listen
        return instance

    def chess(stack,*args,**kwargs):
        batch = infer(stack,*args,**kwargs)
        check(batch and events and events[-1]["ms"]==round(1000*batch[1]["time_s"]),"wrong image pair")
        events[-1].update(views=sorted(batch[1]["views"]),
                          pieces=[[float(v["x"]),float(v["y"])] for v in batch[1]["pieces"]])
        return batch

    with (p.m.override(p.c.closed_loop,"GroundDetector",detector),
          p.m.override(q.pipeline.CameraStack,"infer",chess)):
        yield
