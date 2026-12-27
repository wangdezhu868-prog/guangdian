"""Early-game counterfactual policies. CPU runtime requires NumPy and ORT.
Roles, opponent commands, simulator scores and alternate trajectories are not observations.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from strategy_v2.pulse_data import ROOT,digest,read
from strategy_v2.lanes_live import session
OUT=ROOT/"results/anticipate294"
OPTIONS=("continue","raid","draw","recall","recall_cross")
OUTPUTS=("origin","counter","gate","credit","warning","change")
TIMES=(36.,60.,90.)
@lru_cache(maxsize=1)
def model():
    info=read(OUT/"model.json")
    if info["protocol"]!=digest(OUT/"plan.json"):raise ValueError("model and plan differ")
    return session(OUT,"model.onnx",info,"onnx")

def check(z):
    n=len(z["origin"])
    for k,shape in zip(OUTPUTS,((3,5),(4,3,25),(4,3,4),(4,4),(5,),(4,3))):
        u=z[k]
        if u.shape!=(n,3,*shape) or not np.isfinite(u).all():raise ValueError(k)
        if k!="credit" and (u.min() < -1.e-5 or u.max()>1.00001):raise ValueError(k)
        if k in ("origin","counter","gate") and not np.allclose(u.sum(-1),1.,atol=5.e-5):raise ValueError(k)
    joint=z["counter"].reshape(n,3,4,3,5,5)
    if not np.allclose(joint.sum(-1),z["origin"][:,:,None],atol=4.e-5):raise ValueError("shared intention")
    if not np.allclose(1.-z["counter"][...,::6].sum(-1),z["change"],atol=4.e-5):raise ValueError("turn")
    old=z["gate"][...,2:].sum(-1)
    if not np.allclose(old,old[:,:,:1],atol=4.e-5):raise ValueError("shared occupancy")

def choose(z,fresh):
    # Pessimism over three independently initialized models. No additional reward for inducing a response.
    def robust(score):return score.min(1)
    edge=robust(z["credit"][:,:,:,-1])
    risk=(z["warning"][:,:,1:]-z["warning"][:,:,:1]).mean(1)
    value=np.column_stack([np.zeros(len(edge)),np.where(risk<=0.,edge,-np.inf)])
    return np.where(fresh,value.argmax(1),0).astype("int64")

def forecast(x,plan):
    n=len(x)
    if not n or x.shape!=(n,11,58) or plan.shape!=(n,16):raise ValueError("history")
    if any(v.dtype!=np.float32 or not np.isfinite(v).all() for v in (x,plan)):raise ValueError("float32")
    parts=[model().run(list(OUTPUTS),{"x":x[a],"plan":plan[a]}) for a in
           np.array_split(np.arange(n),1+n//256)]
    z={k:np.concatenate(v) for k,v in zip(OUTPUTS,zip(*parts))}
    check(z)
    return z

def predict(x,plan):
    return choose(forecast(x,plan),x[:,-1,6]>.5)

def report(x,plan):
    if len(x)!=1:raise ValueError("one car at a time")
    now=120.*float(x[0,-1,20])
    if min(abs(now-t) for t in TIMES)>.001:raise ValueError("use only at 36,60,90 s")
    raw=forecast(x,plan)
    fresh=x[:,-1,6]>.5
    a=int(choose(raw,fresh)[0])
    if not fresh[0]:return dict(t=round(now),recommended=0,reason="stale")
    z={k:v.mean(1)[0] for k,v in raw.items()}
    out=dict(t=round(now),recommended=a,option=OPTIONS[a],headings=("stop","home","attack","up","down"),
       seconds=[1.2,3.,6.],base_direction=z["origin"].tolist(),base_alarm=float(z["warning"][0]),predictions={})
    for j,arm in enumerate(OPTIONS[1:]):
        p=z["gate"][j]
        out["predictions"][arm]=dict(direction=z["counter"][j].reshape(3,5,5).sum(-2).tolist(),
            p_changed=z["change"][j].tolist(),p_return_only_after=p[:,1].tolist(),p_exit_only_after=p[:,2].tolist(),
            p_guard_before=p[:,2:].sum(-1).tolist(),p_guard_after=(p[:,1]+p[:,3]).tolist(),
            delta_points_1_2_3_6_9_6=z["credit"][j].tolist(),
            lower_9_6=float(raw["credit"][0,:,j,-1].min()),alarm=float(z["warning"][j+1]))
    return out
