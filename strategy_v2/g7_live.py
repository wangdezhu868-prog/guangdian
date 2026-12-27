"""Pure NumPy diagnostics, no actuator changes. Original PPO before the 5.10 s fork only."""
from pathlib import Path
import numpy as np
from strategy_v2.g7_options import NAMES,FEATURES,allowed,decision_input

BASE=Path(__file__).resolve().parent/"results"/"g7"
CMDS=("stop","to_our_end","to_their_end","minus_y","plus_y","own_first","rival_first","unresolved")
CHANGED=("same","different","ended_in_either")
TIMES=(5.4,5.7,6.,6.3)


def load_params(name,root=BASE):
    with np.load(root/(name+".npz"),allow_pickle=False) as f:
        out=dict(f)
    if not all(np.isfinite(z).all() for k,z in out.items() if k!="kind"):
        raise ValueError("Non-finite G7 parameter")
    return out


def predict(x,p):
    x=np.asarray(x,np.float32)
    if x.ndim!=2 or x.shape[1]!=3*len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("G7 local inputs only")
    if str(p["kind"])=="ridge":
        return ((x-p["mean"])/p["scale"])@p["coef"].T+p["bias"]
    if str(p["kind"])!="forest":
        raise ValueError("Unknown G7 model")
    tree=np.arange(len(p["feature"]))[None,:]
    rows=np.arange(len(x))[:,None]
    node=np.zeros((len(x),tree.size),int)
    for _ in range(int(p["depth"])):
        feature=p["feature"][tree,node]
        left=x[rows,np.maximum(feature,0)]<=p["threshold"][tree,node]
        node=np.where(feature<0,node,np.where(left,p["left"][tree,node],p["right"][tree,node]))
    return p["value"][tree,node].mean(1,dtype=np.float64)


def choose(gain,x,threshold):
    best=gain.argmax(1)
    return np.where(allowed(x[:,-len(FEATURES):])&(gain.max(1)>threshold),2+best,0)


def split_response(y):
    return y[:,:128].reshape(-1,4,4,8),y[:,128:].reshape(-1,3,4,3)


class G7Diagnostic:
    """Request a single prediction for three pre-fork G7 frames. No default policy installation."""
    def __init__(self,root=BASE):
        self.values=load_params("policy",root)
        self.response=load_params("response",root)

    def predict(self,history):
        x=decision_input(np.asarray(history)[None])
        gain=predict(x,self.values)
        action=int(choose(gain,x,float(self.values["gate"]))[0])
        applicable=bool(allowed(x[:,-len(FEATURES):])[0])
        direction,change=split_response(predict(x,self.response))
        result=dict(eligible=applicable,research_choice=NAMES[action],by_action={})
        if not applicable:
            return result
        for i,name in enumerate(NAMES):
            out=result["by_action"][name]={}
            if i>1:
                out["estimated_win_difference"]=float(gain[0,i-2])
            for j,time in enumerate(TIMES):
                q=out[f"{time:.2f}"]=dict(command=dict(zip(CMDS,direction[0,i,j].tolist())))
                if i>0:
                    q["vs_ppo"]=dict(zip(CHANGED,change[0,i-1,j].tolist()))
        return result
