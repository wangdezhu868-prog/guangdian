"""Masked options above the existing recurrent Whole / PPO actors.

Option selection never reads a world index, seat indicator, opponent label,
referee event, future track, or training reward. Geometry uses the home frame.
"""
import json
from pathlib import Path
import numpy as np
from strategy_v2 import mini_lane as lane
from ..planner import PLATE,CENTER,STATION,NATIVE,Planner
from . import ACTIONS, BASE

WEIGHTS=BASE/"actor.json"
FEATURES=16
GOLD=(10,15)


def features(car,side,native,batch,now):
    s=1-2*side
    x,y,u,v,vx,vy,seen=map(float,car)
    # Fold the vertical field around the centre. Symmetric Y inputs give identical logits.
    dy=1 if y>=1000 else -1
    # Home direction always negative, both goals centered on Y=1000.
    return np.clip(np.asarray([1., (x-1500)*s/1100, abs(y-1000)/350,
        (x-u)*s/1200 if seen else 0., (v-y)*dy/1000 if seen else 0.,
        vx*s/650 if seen else 0.,vy*dy/650 if seen else 0., seen,
        native[0]*s/.65,native[1]*dy/.65,batch.matched/10,
        batch.aff[PLATE,1]/10,batch.aff[CENTER,1]/10,
        abs(batch.routes[PLATE,0,1]-y)/350 if batch.mask[PLATE] else 0.,
        (now-12)/12,float(x*s+3000*side<640)],dtype=np.float32),-2,2)


class Actor:
    def __init__(self,path=WEIGHTS,*,params=None):
        z=json.loads(Path(path).read_bytes()) if params is None else params
        if z["schema"]!=1 or tuple(z["actions"])!=ACTIONS:
            raise ValueError("actor schema")
        self.w=np.array(z["weights"],np.float32)
        self.family=np.asarray(z.get("family",[0.,0.]),np.float32)
        if self.family.shape!=(2,) or not np.isfinite(self.family).all():
            raise ValueError("invalid controller policy")
        self.gold=np.array(z["gold"],np.float32)
        if self.w.shape!=(FEATURES,len(ACTIONS)) or self.gold.shape!=(2,) or not (
                np.isfinite(self.w).all() and np.isfinite(self.gold).all()):
            raise ValueError("invalid actor")

    def controller(self,rng=None):
        """Period option: whole294 (0) or its BR2 skill head without the forecast filter (1)."""
        if rng is None:
            return int(self.family.argmax())
        p=np.exp(self.family-self.family.max(),dtype=np.float64)
        return int(rng.choice(2,p=p/p.sum()))

    def select(self,features,mask,rng=None,golden=False):
        logits=self.gold if golden else features@self.w
        logits=np.where(mask,logits,-np.inf)
        if not np.isfinite(logits).any():
            raise ValueError("no legal action")
        if rng is None:
            return int(logits.argmax())
        p=np.exp(logits-logits.max(),dtype=np.float64)
        return int(rng.choice(len(p),p=p/p.sum()))


class Options:
    """Offer staging, response and first return independently. The actor may decline each."""
    def __init__(self,side,actor,*,rng=None):
        self.side,self.actor,self.rng=side,actor,rng
        self.planner=Planner(side)
        self.chosen=None
        self.start=-1
        self.changed=self.protected=0
        self.used=set()
        self.transitions=[]
        self.matches=0

    @property
    def continuing(self):
        return self.planner.active_skill!=NATIVE

    def step(self,t,car,kin,native,frame,fresh,pushing):
        p=self.planner
        opening=t==0 and (car[0] if not self.side else 3000-car[0])<640
        window="opening" if opening else "guard"
        guard=window not in self.used and (opening or station_window(car,self.side))
        offer=t<lane.END and fresh and not self.continuing
        if not self.continuing and (not offer or (not guard and "plate" in self.used)):
            return native
        b=p.special(car,kin,t*.15,frame=frame if offer and "plate" not in self.used else None,
                    fresh=fresh,native=native,native_push=pushing,approach=True)
        self.matches=max(self.matches,b.matched)
        if offer:
            mask=b.mask[list(ACTIONS)]
            mask[2]&=guard
            if not mask[:-1].any() or p.pushing:
                self.protected+=int(p.pushing and mask[:-1].any())
                p.execute(NATIVE)
                return native
            feat=features(car,self.side,native,b,t*.15)
            i=self.actor.select(feat,mask,self.rng)
            self.transitions.append((feat,mask,i))
            if mask[2]:
                self.used.add(window)
            if mask[:2].any():
                self.used.add("plate")
            self.chosen=ACTIONS[i]
            self.start=t
        action=self.chosen
        if action==STATION and (t-self.start>=lane.TIMEOUT or
                np.hypot(car[0]-p.station,car[1]-1000.)<34.):
            action=NATIVE
        cmd=p.execute(action if b.mask[action] else NATIVE)
        self.changed+=int(self.continuing)
        return cmd.vx_m_s,cmd.vy_m_s


def station_window(car,side):
    """Rival observed in the home half. Merely opens a choice, never selects it."""
    return bool(car[6]>.5 and (car[2]-1500)*(1-2*side)<0)
