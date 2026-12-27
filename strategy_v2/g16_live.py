"""G16 first-decision-only advisory policy. NumPy, no simulator imports."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from strategy_v2.g15_live import Camera,window,predict,read_model
from strategy_v2.g10_lane import lane

OUT=Path(__file__).resolve().parent/"results"/"g16"
MARGIN=.02


def observables(cam,hist,tr,state,side,active):
    """G11 pre-action features plus visible opponent motion and lane geometry."""
    base,proposal,fast=cam.features(20,hist,tr,state,side,active)
    _,legal,held,_,_=cam.describe(hist,tr,state,side,None,"vision")
    live=legal&~held&active
    # omit the current 53 G10 fields already present in base
    path=lane(hist,tr,side)[:,53:]
    return np.column_stack([base,path]).astype(np.float32),base,live,proposal,fast


def choose(y,legal,mode="robust"):
    # Heads: lower/mean win change, worst/mean flag change, both individual contrasts.
    y=np.asarray(y)
    if y.shape!=(len(legal),8) or not np.isfinite(y).all():
        raise ValueError("Expected eight paired estimates")
    if mode=="robust":
        ok=(y[:,0]>MARGIN)&(y[:,2]<=0.)
    elif mode=="mean":
        ok=(y[:,1]>MARGIN)&(y[:,3]<=0.)
    elif mode=="no_risk_gate":
        ok=y[:,0]>MARGIN
    else:
        raise ValueError("Unknown policy")
    return np.where(np.asarray(legal,bool)&ok,2,0)


class Driver:
    """Query once at t=20 before the next own command, only while live."""
    def __init__(self,folder=OUT):
        root=Path(folder)
        info=json.loads((root/"fit.json").read_text("utf8"))
        for file,h in info["weights"].items():
            path=(root/"path.npz") if file=="g16/path.npz" else root.parent/file
            if sha256(path.read_bytes()).hexdigest()!=h:
                raise ValueError("Changed weights "+file)
        self.cam=Camera(root.parent)
        self.model=read_model(root/"path.npz")
        self.reset()

    def reset(self):
        self.used=False

    def advise(self,t,local,tracks,own_cmd,side,state):
        if self.used or t!=20:
            raise ValueError("Call once per match at tick 20")
        hist=window(t,local,tracks,own_cmd,side)
        x,_,legal,_,fast=observables(self.cam,hist[None],np.asarray(tracks,np.float32)[-1:],
                     np.asarray(state,np.float32)[None],np.array([side]),np.ones(1,bool))
        y=predict(x,self.model)
        take=choose(y,legal)[0]==2
        self.used=True
        return dict(skill=int(fast[0]) if take else None,eligible=bool(legal[0]),
                    lower_gain=float(y[0,0]),upper_risk=float(y[0,2]),mean_gain=float(y[0,1]))
