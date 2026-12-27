"""G18 read-only two-stage gold decision. NumPy only. One session per game or aligned batch."""
from pathlib import Path
import hashlib
import json
import numpy as np
from strategy_v2.g15_live import Camera,WEIGHTS
from strategy_v2.g8_live import read_model,predict
from strategy_v2.g10_inputs import vision,encode,DIRECTION

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/g18"
HORIZONS=(4,8,16)
# Per horizon = 6 original directions, 6 after request, co-active probability, co-active and changed.
WIDTH=14


def check(ok,why):
    if not ok:
        raise ValueError(why)


def sha(file):
    h=hashlib.sha256()
    with Path(file).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text("utf8"))


def features(camera,t,local,tracks,cmd,side,state,active):
    """t-5..t camera and local snapshots, own t-5..t-1 commands. No other controller information."""
    side=np.asarray(side)
    local,tracks,cmd,state=(np.asarray(v,np.float32) for v in (local,tracks,cmd,state))
    n=len(side)
    check(t in (20,24) and local.shape==(n,6,28) and tracks.shape==(n,6,32,6)
          and cmd.shape==(n,5,2) and state.shape==(n,6) and np.shape(active)==(n,),"History shape")
    check(all(np.isfinite(v).all() for v in (local,tracks,cmd,state)) and np.isin(side,[0,1]).all(),"Nonfinite or side")
    raw=[vision(local[:,j],tracks[:,j],side) for j in range(6)]
    y=np.stack([encode(t-5+j,raw[j-1],raw[j],tracks[:,j],side,cmd[:,j-1]) for j in range(1,6)],1)
    current,offer,fast=camera.features(t,y,tracks[:,-1],state,side,np.asarray(active,bool))
    # Opponent displacement, observed velocity, age and relative geometry under the fixed field frame.
    seen=local[:,:,11]>.5
    px=local[:,:,0]-local[:,:,12]
    py=local[:,:,20]+local[:,:,21]
    other=np.stack([px,py,local[:,:,12],local[:,:,21],local[:,:,14],local[:,:,22],local[:,:,15]],2)
    other=np.where(seen[:,:,None],other,0.)
    kinematics=np.column_stack([other[:,[0,2,4,5]].reshape(n,-1),seen,local[:,:,23],
        (other[:,5]-other[:,0]),(other[:,5]-other[:,3]),(other[:,5]-other[:,4]),
        y[:,[0,2,4],40:44].reshape(n,-1),local[:,-1,[0,20,2,3]],state[:,3:],
        np.minimum(12.,state[:,:3]),fast,current[:,-1]]).astype(np.float32)
    return current,kinematics,offer,fast


def score(y,params):
    # Outcomes are paired intervention-minus-PPO, followed by flag difference.
    return y[:,0]-params["penalty"]*np.maximum(0.,y[:,1])


def decode(pred):
    y=np.asarray(pred).reshape(len(HORIZONS),WIDTH)
    return [dict(seconds=round(t*.15,2),ppo=q[:6].tolist(),after=q[6:12].tolist(),
            both_active=float(q[12]),changed_while_active=float(q[13]),
            change_given_active=float(q[13]/q[12]) if q[12]>0 else None)
            for t,q in zip(HORIZONS,y)]


class Adviser:
    def __init__(self,n=1,folder=OUT):
        f=Path(folder)
        m=read(f/"fit.json")
        for key in WEIGHTS:
            check(m["weights"][key]==sha(f.parent/key),key)
        for name in ("mind","effect"):
            check(m["models"][name]==sha(f/(name+".npz")),name)
        self.camera=Camera(f.parent)
        self.mind=read_model(f/"mind.npz")
        self.effect=read_model(f/"effect.npz")
        self.params=m["rule"]
        self.n=n
        self.reset()

    def reset(self):
        self.next=20
        self.side=None
        self.offered=np.zeros(self.n,np.int8)
        self.taken=np.zeros(self.n,np.int8)
        self.response=np.zeros((self.n,len(HORIZONS)*WIDTH),np.float32)
        self.expected=np.zeros((self.n,6),np.float32)
        self.fast=np.full(self.n,-1,np.int16)

    def advise(self,t,local,tr,cmd,side,st,active,prior):
        check(self.next==t and t in (20,24) and len(side)==self.n,"Wrong query stage")
        check(np.array_equal(self.taken>0,prior),"Wrong prior request")
        if self.side is not None:
            check(np.array_equal(self.side,side),"Color changed")
        self.side=np.asarray(side).copy()
        self.next=24 if t==20 else None
        current,motion,request,skill=features(self.camera,t,local,tr,cmd,side,st,active)
        request&=self.offered==0
        if request.any():
            self.offered[request]=t
            self.fast[request]=skill[request]
            response=predict(motion[request],self.mind)
            x=np.column_stack((current[request],motion[request],response)).astype(np.float32)
            expected=predict(x,self.effect)
            self.response[request]=response
            self.expected[request]=expected
            yes=score(expected,self.params)>self.params["cut"]
            self.taken[np.flatnonzero(request)[yes]]=t
        return self.taken==t,skill,current[:,-1]

    def query(self,t,local6,tracks6,cmd5,side,state):
        check(self.n==1 and not self.offered[0],"Call only before first opportunity")
        inp=[np.asarray(w)[None] for w in (local6,tracks6,cmd5,side,state)]
        on,skill,adv=self.advise(t,*inp,np.ones(1,bool),np.zeros(1,bool))
        seen=bool(self.offered[0])
        e=self.expected[0]
        return dict(skill=int(skill[0]) if on[0] else None,next_tick=24 if not seen and t==20 else None,
                    opportunity=seen,g11_score=float(adv[0]),win_change=float(e[0]) if seen else None,
                    flag_change=float(e[1]) if seen else None,order=list(DIRECTION),
                    opponent=decode(self.response[0]) if seen else None)
