"""A single regulation push opportunity. Inputs are our own current observation and request."""
from functools import lru_cache
from math import hypot, sqrt

import numpy as np

from strategy_v2 import mini_corridor as geo

ROLES=("ppo","br2","br3","raid")
ARMS=("whole","center","signed","own","strip","repeat")
PRIMARY=("own","whole")
START={"fixed":92164000,"noise":92264000}
SIZE=20
BLOCKS=3
END=160
TIMEOUT=44
LOOK=54
# Values only identify a scoring class. The portable query does not distinguish e.g. horse/cannon.
KIND={1:"pawn",2:"advisor",3:"horse",5:"rook",10:"king"}
LANES=(0,-2,2,-4,4,-6,6,-8,8)
# Absolute lateral endpoints, rounded from the archived center *predictions*
# (not the measured outcomes). Symmetric offsets avoid a left/right bias.
OFFSETS={0:0,2:59,4:153,6:242,8:331}


def lane_y(lane):
    return 1000.+float(np.sign(lane))*OFFSETS[abs(lane)]


def batches():
    for domain,first in START.items():
        for i in range(BLOCKS):
            yield domain,first+SIZE*i


def keys(seed,size=SIZE):
    return [(s,r,t) for r in ROLES for s in range(seed,seed+size) for t in (0,1)]


def fresh(t):
    return t==0 or (3*t)//4!=(3*(t-1))//4


def eligible(cars,commands,detections,sides):
    """Limit to a new, visible cluster towards home while the native policy is already returning."""
    sign=1-2*sides
    x,y,ox,oy=cars[:,:4].T
    u,v,color,value=detections.transpose(2,0,1)
    depth=(x[:,None]-u)*sign[:,None]
    dy=np.abs(v-y[:,None])
    # Rear/front camera wedge rather than the union of the four simulated views.
    group=(u>=0)&(depth>=175)&(depth<580)&(dy<270)&(dy<=(depth-147)*.90040404)
    home=1500.+(x-1500.)*sign
    available=((home>=950)&(home<=2330)&(np.abs(y-1000.)<360)&(commands[:,0]*sign<-.01)
               &(cars[:,6]>.5)&(np.maximum(np.abs(ox-x),np.abs(oy-y))>470)
               &(group.sum(1)>=3)&(group&(color==sides[:,None])&(value>0)).any(1))
    return available,group


@lru_cache(maxsize=1)
def bank():
    from rival_vision import plate_lookup
    return plate_lookup.library()


def normalized(x,side,items):
    hits=[]
    for u,y,color,value in items:
        team="unknown" if color<0 else "red" if color==side else "white"
        # Mirror X and team for white. Field Y remains absolute as the goal does.
        hits.append(dict(view="rear",x=1500.+(float(u)-x)*(1-2*side),y=float(y),
                         team=team,kind=KIND.get(int(value),"unknown")))
    return hits


def recommend(x,side,items):
    from rival_vision import plate_lookup
    hits=normalized(float(x),int(side),items)
    signed=plate_lookup.query(bank(),hits)
    weights=[h if h["team"]=="red" else dict(h,kind="unknown") for h in hits]
    own=plate_lookup.query(bank(),weights)
    if own["matched"]!=signed["matched"] or own["layout"]!=signed["layout"]:
        raise RuntimeError("label changed alignment")
    # Same plate edge weight as skills._eval_skill_candidates. No unknown credit.
    y,color,value=items[:,1:].T
    worth=np.where((color==side)&(value>0)&(y>733.5)&(y<1266.5),value,0.)
    strip=[]
    for k in LANES:
        lat=np.abs(y-lane_y(k))
        strip.append(float((np.where(lat>180.,0.,np.clip((183.-lat)/36.,.2,1.))*worth).sum()))
    lane=str(LANES[int(np.argmax(strip))]) if max(strip)>0 else "pass"
    return dict(whole="pass",center="0",signed=signed["lane"],own=own["lane"],
                strip=lane,repeat=own["lane"]),own["matched"]


def steer(car,side,target,carrying,last,now):
    """One existing portable speed law and a local relative-motion veto. Never chase a rival."""
    x,y=map(float,car[:2])
    forward=1-2*side
    delta=forward*(x-1500.)+1500.-510.
    if delta<=34.:
        return None,"done",carrying
    if now-last[0]>2:
        return None,"blind",carrying
    # Once aligned, a cardinal transfer does not change which face pushes.
    carrying=carrying or abs(target-y)<34.
    dx,dy=(-forward*delta,0.) if carrying else (0.,target-y)
    distance=hypot(dx,dy)
    speed=min(650.,distance/.15,sqrt(3600.*max(1.,distance-10.)))
    request=dx*speed/distance,dy*speed/distance
    anchor=geo.add(last[1:3],last[3:5],(now-last[0])*.15)
    if (geo.static((x,y),anchor,request,min(.28,distance/speed)) or
            geo.moving((x,y),anchor,request,min(.28,distance/speed),last[3:5])):
        return None,"rival",carrying
    return (request[0]*.001,request[1]*.001),"active",carrying


class Push:
    """One common opportunity per world. A pass hands the original request through unchanged."""
    def __init__(self,arms,sides):
        self.arms=list(arms)
        self.sides=np.asarray(sides,dtype=int)
        if not set(self.arms)<=set(ARMS) or len(self.arms)!=len(sides) or not np.isin(sides,(0,1)).all():
            raise ValueError("invalid experiment")
        self.log=[dict(start=-1,n=0,matched=0,lane="pass",end="none",changed=-1,controls=0,carry=0)
                  for _ in arms]
        self.sample={}
        self.active={}
        self.waiting=np.ones(len(arms),bool)
        self.last_tick=-1

    def step(self,t,cars,commands,items):
        if t!=self.last_tick+1 or t>=END+TIMEOUT or cars.shape!=(len(self.log),7):
            raise ValueError("lane clock")
        self.last_tick=t
        result=commands.copy()
        if fresh(t) and t<END:
            ok,mask=eligible(cars,commands,items,self.sides)
            for i in np.flatnonzero(ok & self.waiting):
                sample=items[i,mask[i]]
                choice,matches=recommend(cars[i,0],self.sides[i],sample)
                # A one-disk match cannot establish the shape of a cluster.
                if matches<2 or choice["own"]=="pass":
                    continue
                self.waiting[i]=False
                self.sample[i]=dict(tick=t,car=cars[i].tolist(),cmd=commands[i].tolist(),
                                    frame=items[i].tolist())
                lane=choice[self.arms[i]]
                self.log[i].update(start=t,n=len(sample),matched=matches,lane=lane,end="pass")
                if lane!="pass":
                    self.active[i]=(False,None)
        for i,(carry,last) in tuple(self.active.items()):
            r=self.log[i]
            car=cars[i]
            if car[6]>.5:
                last=(t,*map(float,car[2:6]))
            if t-r["start"]>=TIMEOUT:
                r["end"]="timeout"
                del self.active[i]
                continue
            req,reason,carry=steer(car,int(self.sides[i]),lane_y(int(r["lane"])),carry,last,t)
            r["end"]=reason
            if req is None:
                del self.active[i]
                continue
            self.active[i]=carry,last
            r["controls"]+=1
            r["carry"]+=int(carry)
            result[i]=req
            if r["changed"]<0 and (result[i]!=commands[i]).any():
                r["changed"]=t
        return result
