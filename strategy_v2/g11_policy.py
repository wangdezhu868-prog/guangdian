"""Two-stage fitted continuation. NumPy; no simulator state, outcomes or opponent IDs."""
from pathlib import Path
import json
import numpy as np
from strategy_v2.g8_live import read_model,predict
from strategy_v2.g10_window import windows
from strategy_v2.g10_inputs import pads
from strategy_v2.g10_lane import lane
from strategy_v2.g8_inputs import decision

OUT=Path(__file__).resolve().parent/"results"/"g11"
G10=OUT.parent/"g10"
MODES=("fused","vision","no_forecast")
GATE=.08
RISK=.10


class Sensors:
    def __init__(self,root=G10):
        self.tables={name:read_model(Path(root)/(name+".npz")) for name in ("window_fused","window_vision","lane","event")}
        self.limits=json.loads((Path(root)/"window.json").read_text("utf8"))["limits"]

    def describe(self,hist,tr,st,side,field_bits,mode):
        if mode not in MODES:
            raise ValueError("Unknown sensor mode")
        x=np.asarray(hist,np.float32)
        if x.ndim!=3 or x.shape[1:]!=(5,53) or not np.isfinite(x).all():
            raise ValueError("Five causally available camera frames required")
        obs=x
        kind="vision" if mode=="vision" else "fused"
        if kind=="fused":
            s=pads(field_bits,side)
            obs=np.concatenate([x,s],2)
        physical=predict(windows(obs)[:,0],self.tables["window_"+kind])
        route,valid,fast=decision(x[:,[0,2,4],:40],st)
        # Time, route metadata, present local features and short motion history.
        fields=[x[:,-1],route[:,120:],x[:,:,40:44].reshape(len(x),-1),physical]
        if kind=="fused":
            fields.extend([s[:,-1],s.sum(1)])
        if mode!="no_forecast":
            z=lane(x,tr,side)
            event=predict(z,self.tables["event"])
            lower=predict(z,self.tables["lane"])[:,1]
            fields.extend([event,lower])
        legal=valid[:,0]
        held=physical[:,0]>=self.limits[kind]["own_now"]
        return np.column_stack(fields).astype(np.float32),legal,held,fast,physical


def pick(adv,legal,held):
    return (np.asarray(adv)>GATE)&legal&~held


def route(adv,legal,held):
    early,late=pick(adv,legal,held).T
    return np.where(early,2,np.where(late,3,0))


class Driver:
    """Read-only suggestions for tick 20 and 24. First intervention is absorbing."""
    def __init__(self,root=OUT):
        root=Path(root)
        self.sensors=Sensors(root.parent/"g10")
        self.models={t:read_model(root/("fused_"+str(t)+".npz")) for t in (20,24)}
        self.reset()

    def reset(self):
        self.stage=20
        self.last=None

    def observe(self,t,hist,tr,st,side,field_bits):
        if t!=self.stage or t not in (20,24):
            raise ValueError("Wrong decision time or an earlier request was already made")
        if field_bits is None:
            self.stage=24 if t==20 else None
            self.last=dict(tick=t,advice="ppo",reason="touch_unavailable")
            return self.last
        x,legal,held,fast,contact=self.sensors.describe(np.asarray(hist)[None],np.asarray(tr)[None],np.asarray(st)[None],
                      np.asarray([side]),np.asarray(field_bits)[None],"fused")
        gain=float(predict(x,self.models[t])[0,0])
        active=bool(pick(gain,legal,held)[0])
        self.stage=None if active or t==24 else 24
        self.last=dict(tick=t,advice=("early" if t==20 else "late") if active else "ppo",legal=bool(legal[0]),
            estimate=gain,likely_own=bool(held[0]),own=float(contact[0,0]),fastest=int(fast[0]) if legal[0] else None,
            event=x[0,-6:-1].tolist(),p_y_ge_1000_given_single_half=float(x[0,-1]))
        return self.last
