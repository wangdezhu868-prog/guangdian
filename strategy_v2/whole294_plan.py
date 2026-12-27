"""Local decision rule for the observation-only bench and for scoring the held forks."""
from pathlib import Path
import numpy as np
from strategy_v2.lanes_live import session
from strategy_v2.reserve_tree import design,predict
from strategy_v2.reserve_backward import select,infer
from strategy_v2.pulse_data import read,digest

KEYS=["original","joint","shift","event","distance","gain","direct","warning"]
def gains(y):
    return y[...,4]-y[...,0]+.5*(y[...,3]-y[...,1])
def scores(y,trees):
    cost=.15*(y["warning"][:,1:]-y["warning"][:,:1])
    net=gains(y["gain"])-cost
    direct=gains(y["direct"])-cost
    tree=trees[:,:2]
    return dict(response=net,independent=direct,forest=tree,blend=.5*(tree+net))
def pick(q,valid):
    if q.shape!=(len(valid),2) or not np.isfinite(q).all():raise ValueError("invalid action scores")
    return select(np.column_stack((np.zeros(len(q)),q)),valid)
class Forecast:
    def __init__(self,folder):
        p=Path(folder)
        self.net=session(p,"forecast.onnx",read(p/"forecast.json"),"onnx")
        self.trees=[]
        for k in ("mid","late"):
            path=p/("response_"+k+".npz")
            if digest(path)!=read(p/"trees.json")["models"][k]["sha"]:raise ValueError("model data changed")
            with np.load(path,allow_pickle=False) as z:self.trees.append(dict(z))
    def run(self,x,p,h,late):
        n=len(x)
        for a,shape in ((x,(n,11,66)),(p,(n,32,14)),(h,(n,17))):
            if n<=0 or a.shape!=shape or a.dtype!=np.float32 or not np.isfinite(a).all():raise ValueError("invalid observations")
        if not (h[:,-1]==int(late)).all():raise ValueError("mismatched decision time")
        rows=dict(x=x,p=p,h=h)
        raw=self.net.run(KEYS,rows)
        y=dict(zip(KEYS,raw))
        for k,tail in zip(KEYS,[(3,5),(2,3,25),(2,3),(2,4),(2,),(2,5),(2,5),(3,)]):
            z=y[k]
            if z.shape!=(n,*tail) or not np.isfinite(z).all() or z.min()<-1.e-6:raise ValueError(k)
            if k!="distance" and z.max()>1.000001:raise ValueError(k)
            if k not in ("shift","distance","warning") and not np.allclose(z.sum(-1),1.,atol=2.e-5):raise ValueError(k)
        if not np.allclose(y["joint"].reshape(n,2,3,5,5).sum(-1),y["original"][:,None],atol=2.e-5):raise ValueError("inconsistent counterfactual")
        if not np.allclose(y["event"][:,:,2:].sum(-1),y["shift"][:,:,1],atol=2.e-5):raise ValueError("inconsistent intervention")
        tree=infer(design(rows),self.trees[int(late)])
        return y,tree,scores(y,tree)
    def predict(self,b,late):
        chunks=[]
        for s in np.array_split(np.arange(len(b["x"])),1+len(b["x"])//160):
            y,v,q=self.run(*(b[k][s] for k in ("x","p","h")),late)
            chunks.append(dict(**y,tree=v,**q))
        return {k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
