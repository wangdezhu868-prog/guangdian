"""NumPy inference for trained two-decision Ridge. No controller or hardware calls.

The host supplies raw x from strategy_v2.end_actions.vector at ticks 680 and 740.
For the second tick, encode the preceding selected *action* including action zero.
The caller must still apply end_actions.intervene and its measurement guards.
"""
from pathlib import Path
import numpy as np

DEFAULT=Path(__file__).resolve().parent/"results"/"endplan"/"alt"/"ridge.npz"


class RidgePolicy:
    def __init__(self,path=DEFAULT):
        with np.load(path,allow_pickle=False) as z:
            self.weights=z["W"].astype(np.float64)
            self.bias=z["b"].astype(np.float64)
            self.cut=float(z["cut"].item())
            valid=z["version"].item()==1 and z["ticks"].tolist()==[680,740]
        if (not valid or self.weights.shape!=(2,269,2) or self.bias.shape!=(2,2)
                or not np.isfinite(self.weights).all() or not np.isfinite(self.bias).all()
                or self.cut!=.015):
            raise ValueError("bad RidgePolicy bundle")
        self._cache={}

    @staticmethod
    def _check(j,x):
        if j not in (0,1) or x.ndim<1 or x.shape[-1]!=429:
            raise ValueError("require stage 0 or 1 and raw input (...,429)")

    def advantage(self,j,x):
        """Paired win contrasts for actions 1 and 2, relative to 0. Not probabilities."""
        x=np.asarray(x,dtype=np.float32)
        self._check(j,x)
        prev=x[...,418:421]
        valid=np.isfinite(x).all(-1)&((prev==0)|(prev==1)).all(-1)&(prev.sum(-1)==j)
        x=np.where(valid[...,None],x,np.float32(0))
        h=x[...,:256].reshape(*x.shape[:-1],8,32)
        f=np.concatenate((h[...,-1,:],h[...,-1,:]-h[...,0,:],
                          h[...,:4,:].mean(-2),x[...,256:]),axis=-1)
        a=f.astype(np.float64)@self.weights[j]+self.bias[j]
        return np.where((valid&np.isfinite(a).all(-1))[...,None],a,0.)

    def __call__(self,j,x):
        """Return int64 action IDs with shape x.shape[:-1]. Invalid rows keep 0."""
        q=self.advantage(j,x)
        return np.where(q.max(-1)>self.cut,q.argmax(-1)+1,0).astype(np.int64)

    def tensor(self,j,x):
        """Optional PyTorch path. Cache weights on the input device. No CPU round-trip."""
        import torch
        self._check(j,x)
        x=x.float()
        if x.device not in self._cache:
            self._cache[x.device]=(torch.as_tensor(self.weights,device=x.device),
                                   torch.as_tensor(self.bias,device=x.device))
        W,b=self._cache[x.device]
        p=x[...,418:421]
        valid=torch.isfinite(x).all(-1)&((p==0)|(p==1)).all(-1)&(p.sum(-1)==j)
        h=x[...,:256].reshape(*x.shape[:-1],8,32)
        f=torch.cat((h[...,-1,:],h[...,-1,:]-h[...,0,:],
                     h[...,:4,:].mean(-2),x[...,256:]),dim=-1)
        q=f.double()@W[j]+b[j]
        return torch.where(valid&torch.isfinite(q).all(-1)&(q.amax(-1)>self.cut),q.argmax(-1)+1,0)
