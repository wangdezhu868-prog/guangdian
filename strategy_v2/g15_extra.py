"""Secondary G15 exploration. Extend coverage to every legal unheld early route."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
from strategy_v2.g15_live import OUT,Driver,window,predict,read_model


def expanded_value(x,p):
    val=predict(x,p)[:,0]
    return val + x[:,-1] if int(p["residual"]) else val


def expanded_action(legal,late,value,cutoff):
    return np.where(legal & (value > cutoff),2,np.where(late,3,0))


class Expanded(Driver):
    """Secondary comparison only, not the main G15 gate."""
    def __init__(self,folder=OUT):
        super().__init__(folder)
        root=Path(folder)
        info=json.loads((root/"extra.json").read_text("utf8"))
        file=root/"extra.npz"
        if sha256(file.read_bytes()).hexdigest()!=info["weights"]:
            raise ValueError("Expanded model hash mismatch")
        self.extra=read_model(file)
        self.limit=float(info["selected"]["cutoff"])

    def advise(self,t,local,tracks,own_cmd,side,state):
        if t!=20:
            return super().advise(t,local,tracks,own_cmd,side,state)
        if self.stage!=20:
            raise ValueError("Reset before another match")
        hist=window(t,local,tracks,own_cmd,side)[None]
        s=np.array([side])
        tr=np.asarray(tracks,np.float32)[-1:]
        st=np.asarray(state,np.float32)[None]
        x,on,fast=self.cam.features(t,hist,tr,st,s,np.ones(1,bool))
        _,legal,held,_,_=self.cam.describe(hist,tr,st,s,None,"vision")
        value=float(expanded_value(x,self.extra)[0]) if legal[0] and not held[0] else None
        take=value is not None and value>self.limit
        self.stage=None if take else 24
        self.side=side
        return dict(tick=t,vision=bool(on[0]),estimated_gain=value,deferred=bool(on[0] and not take),
                    skill=int(fast[0]) if take else None,again_at_24=self.stage==24)
