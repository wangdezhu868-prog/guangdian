"""G9 live advice using estimates, observation history, and four delayed binary switches."""
from pathlib import Path
import numpy as np
from strategy_v2.g8_live import read_model,predict
from strategy_v2.g9_inputs import FACES,STEPS,features,MAX_AGE

BASE=Path(__file__).resolve().parent/"results"/"g9"
ACTIONS=("ppo","repeat","race","late","follow")
OUTCOMES=("disc_now","own_now","own_same","own_advanced","same_but_slow","advance_next","slow_next",
          "lost_or_no_own_next","own_first_by_next","rival_first_by_next","undecided_end","terminal_win")
CHANGE=("same","different","ended")


def packet_bits(state,now_ns=None,yaw_quarters=0):
    """CLOCK_BOOTTIME ns. Convert physical front,left,back,right to fixed field axes."""
    if not isinstance(state,dict) or state.get("valid") is not True:
        raise ValueError("Invalid touch frame")
    faces=state.get("faces")
    if not isinstance(faces,(list,tuple)) or len(faces)!=4 or yaw_quarters not in (0,1,2,3):
        raise ValueError("Expected F,L,B,R")
    values=[]
    for a in faces:
        if not isinstance(a,dict) or a.get("valid") is not True or type(a.get("pressed")) is not bool:
            raise ValueError("Invalid face")
        age=float(a["age_ms"]) if a.get("age_ms") is not None else np.inf
        quality=float(a["quality"]) if a.get("quality") is not None else 0.
        if not 0.<=age<=MAX_AGE or not 0.<quality<=1.:
            raise ValueError("Expired, invalid or failed sensor")
        if now_ns is not None:
            ts=a.get("sample_ns")
            if not isinstance(ts,int) or not 0<=int(now_ns)-ts<=int(MAX_AGE*1.e6):
                raise ValueError("Bad sample clock")
        values.append(a["pressed"])
    return np.roll(np.asarray(values,bool),yaw_quarters)


def choose(gains,mask,gate):
    """First intervention wins. Later values can never revise the earlier choice."""
    a,b,c=gains.T
    early=mask[:,0]&(a>gate)
    later=np.where(mask[:,1:],np.column_stack([b,c]),-np.inf)
    postponed=np.where(later.max(1)>gate,later.argmax(1)+3,0)
    return np.where(early,2,postponed)


def diag_input(x,t):
    return np.column_stack([x,np.full(len(x),t,np.float32)])


class FourFace:
    def __init__(self,root=BASE):
        self.models={k:read_model(Path(root)/(k+".npz")) for k in ("early","late","diagnostic","response_0","response_1")}

    def estimate(self,t,frames,state,side,commands,pads):
        if t not in STEPS[:6]:
            raise ValueError("Unsupported sample time")
        x,mask,fast=features(np.asarray(frames)[None],np.asarray(state)[None],np.asarray([side]),
                             np.asarray(commands)[None],np.asarray(pads)[None],True)
        y=predict(diag_input(x,t),self.models["diagnostic"])[0]
        out=dict(seconds=round(.15*t,2),estimates=dict(zip(OUTCOMES,y.tolist())))
        if t<28:
            model=self.models["early" if t==20 else "late"]
            z=predict(x,model)[0]
            legal=mask[0,:len(z)]
            selected=np.where(legal,z,-np.inf)
            i=selected.argmax()
            action=(2 if t==20 else 3)+i if selected[i]>float(model["gate"]) else 0
            r=predict(x,self.models["response_0" if t==20 else "response_1"])[0].reshape(-1,3)
            names=("race",) if t==20 else ("late","follow")
            out.update(advice=ACTIONS[action],fastest=int(fast[0]) if np.min(np.asarray(state)[:3])<1.e4 else None,
                 actions={name:dict(gain=float(v),available=bool(legal[j]),opponent_600ms=dict(zip(CHANGE,r[j].tolist())))
                     for j,(name,v) in enumerate(zip(names,z))})
        return out
