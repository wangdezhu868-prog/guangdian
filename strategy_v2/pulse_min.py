"""One-shot 102 s local observer, for logging. NumPy only. Missing data always disables release."""
from pathlib import Path
import numpy as np
from strategy_v2.pulse_forest import predict
from strategy_v2.pulse_data import digest,read
LABELS=("keep","probe","direct")
class TreeObserver:
    def __init__(self,model):
        path=Path(model)/"extra.npz"
        info=read(path.with_name("trees.json"))
        if digest(path)!=info["weights"]:raise ValueError("unexpected forest weights")
        with np.load(path,allow_pickle=False) as z:self.forest=dict(z)
        self.reset()
    def reset(self):
        self.history=np.empty((1,171,58),np.float32)
        self.filled=0
        self.closed=False
    def miss(self,reason):
        self.closed=True
        return dict(code=0,action=LABELS[0],status=reason,gain=None)
    def decide(self,x,stage,age_s,*,elapsed_s,golden=False):
        """Stateless, one complete prefix ending at 102 s. Used by recorded input checks."""
        if golden:return dict(code=0,action=LABELS[0],status="gold",gain=None)
        if not 102.-1.e-7<=elapsed_s<102.15-1.e-7:reason="wrong_time"
        elif stage!=8:reason="not_guarding"
        elif not 0<=age_s<np.float32(.45):reason="stale"
        elif (not isinstance(x,np.ndarray) or x.shape!=(1,171,58) or x.dtype!=np.float32 or not np.isfinite(x).all()):
            reason="invalid_input"
        elif x[0,-1,6]<=.5:reason="missing_track"
        else:
            v=predict(x,self.forest)[0,:2]
            k=int(v.argmax())+1 if v.max()>0 else 0
            return dict(code=k,action=LABELS[k],status="evaluated",gain=v.tolist())
        return dict(code=0,action=LABELS[0],status=reason,gain=None)
    def push(self,elapsed_s,frame,stage,age_s,*,golden=False):
        """Send the one 58-vector from each 0.6 s slot. Suppress the rest of a broken match."""
        if self.closed:return None
        if golden:return self.miss("gold")
        if not -1.e-7<=elapsed_s-.6*self.filled<.15-1.e-7:return self.miss("missing_or_reordered")
        if (not isinstance(frame,np.ndarray) or frame.dtype!=np.float32 or frame.shape!=(58,) or
            not np.isfinite(frame).all()):return self.miss("invalid_input")
        self.history[0,self.filled]=frame
        self.filled+=1
        if self.filled<171:return None
        self.closed=True
        return self.decide(self.history,stage,age_s,elapsed_s=elapsed_s)
