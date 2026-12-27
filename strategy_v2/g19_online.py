"""Three-decision CPU shadow session. Event times belong to the camera/pose stream, not received-wall time.
Run from an extracted kit: python -B -m strategy_v2.g19_online --example 0
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from strategy_v2.g18_live import Adviser
from strategy_v2.g19_live import Planner,NAMES,OUT
def vector(t,shape,name):
    a=np.asarray(t,dtype="f")
    if a.shape!=shape or not np.isfinite(a).all():raise ValueError("invalid "+name)
    return a.copy()
class Session:
    def __init__(self):
        self.gold=Adviser()
        self.plan=Planner()
        self.reset()
    def reset(self):
        self.gold.reset()
        self.next=20
        self.last=None
        self.first=None
        self.action=None
        self.skill=None
        self.closed=False
    def feed(self,frame):
        if self.closed:raise ValueError("closed session")
        try:return self._step(frame)
        except Exception:
            self.closed=True
            raise
    def _step(self,f):
        tick=f["tick"];side=f["side"];clock=f["clock"]
        if type(tick)!=int or tick!=self.next or type(side)!=int or side not in (0,1):raise ValueError("order/side")
        stamp=f["match"]
        if not isinstance(stamp,str) or not stamp or not isinstance(clock,str) or not clock:raise ValueError("identity")
        if type(f["active"])!=bool:raise ValueError("active")
        if self.last and self.last["key"]!=(stamp,clock,side):raise ValueError("changed stream")
        if not f["active"]:
            self.closed=True
            return dict(status="ended",next=None,executed=False)
        timestamps=np.asarray(f["ticks"])
        if timestamps.dtype.kind not in ("i","u") or not np.array_equal(timestamps,np.arange(tick-5,tick+1)):raise ValueError("missing camera sample")
        if type(f["asof"])!=int or f["asof"]!=tick:raise ValueError("late packet")
        x=vector(f["local"],(6,28),"local")
        u=vector(f["own"],(5,2),"own requests")
        if not np.isin(x[:,11],[0.,1.]).all() or np.any(x[:,23]<0):raise ValueError("tracking age")
        if not np.isfinite(u).all() or (np.abs(u)>1.0001).any():raise ValueError("velocity units m/s")
        if self.last and tick==24:
            if not np.array_equal(self.last["x"][4:],x[:2]) or not np.array_equal(self.last["u"][-1],u[0]):raise ValueError("history overlap")
        result=dict(tick=tick,time_s=tick*.15,match=stamp,side=side,executed=False)
        self.next=None
        if self.first is None:
            if tick not in (20,24):raise ValueError("wrong opportunity")
            tr=vector(f["tracks"],(6,32,6),"tracks")
            state=vector(f["state"],(6,),"own planner state")
            if self.last and not np.array_equal(tr[:2],self.last["tr"][-2:]):raise ValueError("track discontinuity")
            g=self.gold.query(tick,x,tr,u,side,state)
            self.skill=g["skill"]
            self.next=24 if tick==20 and (self.skill is not None or not g["opportunity"]) else None
            result.update(stage="route",status="ok",route=g)
            record=dict(tr=tr)
            if tick==20 and self.skill is not None:self.first=(x,u)
        else:
            if tick==24:
                if type(f.get("confirmed_skill"))!=int or f["confirmed_skill"]!=self.skill:raise ValueError("unconfirmed t20 route")
            elif tick==32:
                if type(f.get("confirmed_action"))!=int or f["confirmed_action"]!=self.action:raise ValueError("unconfirmed t24 request")
            r=self.plan.observe(tick,x,u,side,active=True,early_request=20,
                initial=self.first[0],initial_cmd=self.first[1],previous=self.action)
            # The recheck is conditioned on the intervention window at 3.6 s.
            if tick==24:self.first=(x,u)
            self.action=r["recommend"]
            self.next=32 if tick==24 else None
            result.update(stage="plan" if tick==24 else "recheck",status=r["status"],advice=r)
            record={}
        self.last=dict(key=(stamp,clock,side),x=x,u=u,**record)
        self.closed=self.next is None
        result["next"]=self.next
        return result

def examples():
    return json.loads((OUT/"examples.json").read_text("utf8"))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--input",type=Path)
    g.add_argument("--example",type=int)
    args=p.parse_args()
    if args.input:frames=[json.loads(r) for r in args.input.read_text("utf-8-sig").splitlines() if r.strip()]
    else:frames=examples()[args.example]["frames"]
    s=Session()
    for f in frames:print(json.dumps(s.feed(f),allow_nan=False),flush=True)
    if not s.closed:raise ValueError("incomplete match")
if __name__=="__main__":main()
