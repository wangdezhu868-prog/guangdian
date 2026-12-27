"""Lightweight PyTorch GRU parity implementation with a NumPy-only runtime."""
from pathlib import Path
import json
import numpy as np
from strategy_v2.g10_inputs import SIZES,WIDTH,PAD,TIMES,BINARY,EVENT,DRIFT,DIRECTION,RESPONSE,pads

OUT=Path(__file__).resolve().parent/"results"/"g10"


def sigmoid(x):
    return 1./(1.+np.exp(-np.clip(x,-40.,40.)))


def decode(z):
    groups=np.split(z,np.cumsum(SIZES)[:-1],-1)
    out=[]
    for i,f in enumerate(groups):
        if i in (0,4):
            out.append(sigmoid(f))
        else:
            p=np.exp(f-f.max(-1,keepdims=True))
            out.append(p/p.sum(-1,keepdims=True))
    return np.concatenate(out,-1)


def read_model(path):
    with np.load(path,allow_pickle=False) as f:
        p=dict(f)
    if not all(np.isfinite(x).all() for x in p.values()):
        raise ValueError("Invalid model")
    return p


def update(x,p,h=None):
    x=np.asarray(x,np.float32)
    if x.ndim!=2 or x.shape[1]!=p["mean"].shape[1] or not np.isfinite(x).all():
        raise ValueError("Wrong observation")
    z=np.clip((x[None]-p["mean"][:,None])/p["scale"][:,None],-5.,5.)
    a,b,c=np.split(z@p["w_i"]+p["b_i"][:,None],3,axis=-1)
    if h is None:
        h=np.zeros_like(a)
    d,e,f=np.split(h@p["w_h"]+p["b_h"][:,None],3,axis=-1)
    reset=sigmoid(a+d)
    gate=sigmoid(b+e)
    h=gate*h+(1.-gate)*np.tanh(c+reset*f)
    z=h@p["w_out"]+p["b_out"][:,None]
    return decode(z).mean(0),h


def predict(x,p):
    x=np.asarray(x,np.float32)
    if x.ndim!=3 or not x.shape[1]:
        raise ValueError("Need [batch,time,features]")
    seq=[]
    h=None
    for j in range(x.shape[1]):
        q,h=update(x[:,j],p,h)
        seq.append(q)
    return np.stack(seq,1)


def output(t,q,cut,mode):
    b,e,d,c,r=np.split(q,np.cumsum(SIZES)[:-1])
    scores=dict(zip(BINARY,b.tolist()))
    alarms={k:bool(scores[k]>=v) for k,v in cut.items()}
    forecast=dict(tick=t,seconds=round(t*.15,2),mode=mode,estimates=scores,alerts=alarms,
       rival_new_contact_600ms=dict(zip(EVENT,e.tolist())),rival_drift_600ms=dict(zip(DRIFT,d.tolist())),
       rival_direction_600ms=dict(zip(DIRECTION,c.tolist())))
    if t in (20,24):
        forecast["response_if_eligible"]={RESPONSE[j]:float(r[j]) for j in ((0,) if t==20 else (1,2))}
    return forecast


class Streaming:
    """Feed one camera vector and one synchronized reading each tick. No motor commands."""
    def __init__(self,root=OUT):
        self.p={k:read_model(Path(root)/(k+".npz")) for k in ("vision","fused")}
        self.cut=json.loads((Path(root)/"limits.json").read_text("utf8"))
        self.reset()

    def reset(self):
        self.t=TIMES[0]-1
        self.h={k:None for k in self.p}
        self.complete=True
        self.side=None

    def step(self,t,visual,side,field_bits=None):
        if t not in TIMES or t!=self.t+1 or side not in (0,1) or self.side not in (None,side):
            raise ValueError("Missing history, wrong side or unsynchronized tick")
        visual=np.asarray(visual,np.float32)
        if visual.shape!=(WIDTH,) or not np.isfinite(visual).all():
            raise ValueError("Bad camera vector")
        complete=self.complete and field_bits is not None
        if complete:
            p=pads(np.asarray(field_bits)[None,None],np.array([side]))[0,0]
        q,self.h["vision"]=update(visual[None],self.p["vision"],self.h["vision"])
        self.complete=complete
        mode="vision"
        if complete:
            mode="fused"
            q,self.h[mode]=update(np.r_[visual,p][None],self.p[mode],self.h[mode])
        self.t=t
        self.side=side
        return output(t,q[0],self.cut[mode],mode) if t>=20 else None
