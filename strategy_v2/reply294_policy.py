"""All deployment decisions depend on this prefix and previous actions only. No simulator dependencies."""
from pathlib import Path
import numpy as np
from strategy_v2.lanes_live import session
from strategy_v2.reserve_backward import infer,select,restore
from strategy_v2.reserve_tree import design
from strategy_v2.pulse_data import digest,read
IN=["x","p","h","past"]
OUTPUT=["previous","prior","original","joint","turn","movement","effect","displaced","gain","direct","risk"]
SHAPES=[(5,),(4,),(3,5),(2,3,25),(2,3),(3,2,2),(2,2,3),(2,2),(3,3,5),(3,3,5),(3,3)]
METHODS=("whole","reply","commit","late_reply","mid_reply","network","direct","blind","trees","greedy_net","pooled")
def inputs(a):
    n=len(a["x"])
    if n<=0:raise ValueError("empty input")
    for k,tail in zip(IN,[(11,66),(32,14),(17,),(11,58)]):
        y=a[k]
        if y.shape!=(n,*tail) or y.dtype!=np.float32 or not np.isfinite(y).all():raise ValueError(k)
    if not np.isin(a["h"],[0.,1.]).all() or not np.isin(a["p"][:,:,13],[0.,1.]).all():raise ValueError("indicators")
    if any((a["h"][:,k:j].sum(1)!=1.).any() for k,j in ((0,10),(10,13),(13,16))):raise ValueError("mode encoding")
    if ((a["h"][:,16]==0.)&(a["h"][:,13]!=1.)).any():raise ValueError("unexecuted second action")
    return {k:a[k] for k in IN}
def diagnose(z):
    for name,tail in zip(OUTPUT,SHAPES):
        y=z[name]
        if y.shape!=(len(z["prior"]),*tail) or not np.isfinite(y).all():raise ValueError(name)
        if name not in ("movement","prior"):
            if (y<-.00001).any() or (y>1.00001).any():raise ValueError("probability")
            if name not in ("turn","risk","displaced") and not np.allclose(y.sum(-1),1.,atol=.00003):raise ValueError(name)
    if not np.allclose(z["joint"].reshape(-1,2,3,5,5).sum(-1),z["original"][:,None],atol=.00003):raise ValueError("joint")
    if not np.allclose(1.-z["joint"][:,:,:,::6].sum(3),z["turn"],atol=.00003):raise ValueError("turn")
def utility(out,head):
    r=out[head]
    return r[...,4]-r[...,0]+.5*(r[...,3]-r[...,1])-.15*out["risk"]
def matrix(a,late):
    if late:
        # 111 s has a single action with three redundant readouts per option.
        a=np.broadcast_to(a.mean(2,keepdims=True),a.shape)
    return a-a[:,:1,:1]
def alternatives(q,late):
    if late:return q[:,:,0]
    best=q.max(2)
    return best-best[:,:1]
def recommendations(q,fresh,late):
    if q.shape!=(len(fresh),3,3) or not np.isfinite(q).all():raise ValueError("nonfinite candidates")
    delta=alternatives(q,late)
    a=select(delta,fresh)
    if late:return a,np.zeros_like(a),delta
    now=q[np.arange(len(a)),a]
    deferred=select(now-now[:,:1],fresh)
    return a,deferred,delta
def design_tree(d):
    past=d["past"]
    return np.column_stack((design(d),past[:,0],past[:,-1],past.mean(1),past.std(1))).astype("f")
def load_tree(folder,name):
    path=folder/(name+".npz")
    if digest(path)!=read(folder/"trees.json")[name]["sha"]:raise ValueError("tree checksum")
    with np.load(path,allow_pickle=False) as v:return dict(v)
class Planner:
    def __init__(self,folder,old,all_models=True):
        folder=Path(folder)
        self.frozen=[restore(k,old) for k in ("greedy","late")]
        self.full=session(folder,"full.onnx",read(folder/"full.json"),"onnx")
        self.all_models=all_models
        if all_models:
            self.blind=session(folder,"blind.onnx",read(folder/"blind.json"),"onnx")
            self.trees=[load_tree(folder,k) for k in ("mid","late")]
    def run(self,arg,late):
        d=inputs(arg)
        n=len(d["x"])
        if (d["h"][:,16]!=float(late)).any():raise ValueError("wrong time")
        z=dict(zip(OUTPUT,self.full.run(OUTPUT,d)))
        diagnose(z)
        f=infer(design(d),self.frozen[int(late)])
        if np.any(f[:,0]!=0.):raise ValueError("frozen control")
        old=np.broadcast_to(f[:,:,None],(n,3,3))
        raw=matrix(utility(z,"gain"),late)
        # The current tree has no prediction for a future switch. Preserve its advantage per row.
        Q=dict(whole=old,reply=(old+raw)*.5)
        if self.all_models:
            other=dict(zip(OUTPUT,self.blind.run(OUTPUT,d)))
            diagnose(other)
            tree=infer(design_tree(d),self.trees[int(late)])
            learned=matrix(tree[:,:9].reshape(n,3,3),late)
            Q.update(network=raw,direct=matrix(utility(z,"direct"),late),
               blind=matrix(utility(other,"direct"),late),trees=learned,
               greedy_net=np.broadcast_to(raw[:,:,:1],raw.shape),pooled=(old+learned+raw)/3)
            z.update(tree=tree)
        return z,Q
    def batch(self,arg,late):
        groups=[]
        for ix in np.array_split(np.arange(len(arg["x"])),len(arg["x"])//192+1):
            groups.append(self.run({k:arg[k][ix] for k in IN},late))
        return tuple({k:np.concatenate([a[k] for a in v]) for k in v[0]} for v in zip(*groups))
