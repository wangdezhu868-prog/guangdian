"""CPU-only G8 shadow advice and physical contact estimates, no simulator inputs."""
from pathlib import Path
import numpy as np
from strategy_v2.g8_inputs import decision,history3,STEPS

BASE=Path(__file__).resolve().parent/"results"/"g8"
LABELS=("plate_touch","own_touch","same_own_two_samples","advanced_same_own")
DIRECTIONS=("stop","to_our_end","to_their_end","minus_y","plus_y","own_first","rival_first","unresolved")


def read_model(path):
    with np.load(path,allow_pickle=False) as z:
        p=dict(z)
    if not all(np.isfinite(v).all() for k,v in p.items() if k!="kind"):
        raise ValueError("Invalid G8 weights")
    return p


def predict(x,p):
    x=np.asarray(x,np.float32)
    if x.ndim!=2 or not np.isfinite(x).all() or x.shape[1]!=int(p["columns"]):
        raise ValueError("Bad G8 feature matrix")
    if str(p["kind"])=="ridge":
        return ((x-p["mean"])/p["scale"])@p["coef"].T+p["bias"]
    if str(p["kind"])!="forest":
        raise ValueError("Unknown G8 model")
    tree=np.arange(len(p["feature"]))[None,:]
    rows=np.arange(len(x))[:,None]
    node=np.zeros((len(x),tree.size),int)
    for _ in range(int(p["depth"])):
        feature=p["feature"][tree,node]
        left=x[rows,np.maximum(feature,0)]<=p["threshold"][tree,node]
        node=np.where(feature<0,node,np.where(left,p["left"][tree,node],p["right"][tree,node]))
    return p["value"][tree,node].mean(1,dtype=np.float64)


def with_time(frames,t):
    if t not in STEPS:
        raise ValueError("Unexpected control period")
    x=history3(frames)
    return np.column_stack([x,np.full(len(x),t,np.float32)])


class GoldReadout:
    def __init__(self,root=BASE):
        self.gate=read_model(Path(root)/"gate.npz")
        self.touch=read_model(Path(root)/"touch.npz")
        self.rival=read_model(Path(root)/"rival.npz")

    def predict(self,t,history,state=None):
        f=np.asarray(history)[None]
        q=predict(with_time(f,t),self.touch)[0]
        out=dict(seconds=round(.15*t,2),contact=dict(zip(LABELS,q[:4].tolist())),ppo_terminal_win=float(q[4]))
        if t==20:
            x,ok,skill=decision(f,np.asarray(state)[None])
            delta=float(predict(x,self.gate)[0,0])
            out["estimated_win_difference"]=delta
            out["advice"]="race" if ok[0,0] and delta>float(self.gate["gate"]) else "ppo"
            out["fastest_legal_skill"]=int(skill[0]) if np.min(state[:3])<1.e4 else None
            model=predict(x,self.rival)[0]
            cmd=model[:64].reshape(2,4,8)
            change=model[64:].reshape(4,3)
            out["opponent"]={f"{3.30+.3*i:.2f}":dict(original=dict(zip(DIRECTIONS,cmd[0,i].tolist())),
               replan=dict(zip(DIRECTIONS,cmd[1,i].tolist())),response=dict(zip(("same","different","ended_in_either"),change[i].tolist())))
               for i in range(4)}
        return out
