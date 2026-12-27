"""Deployable paired residual scorer. NumPy and ONNX Runtime only, no actuator access."""
from pathlib import Path
import numpy as np
from strategy_v2.fuse294_fields import NAMES,FOLDER,digest,read
from strategy_v2.lanes_live import session
from strategy_v2.stable294_policy import goodness,accept,LIMIT
from strategy_v2.reply294_policy import recommendations

def validate(y):
    n=len(y["turn"])
    for k,d in zip(("reward","warning","turn","gate"),((5,),(),(),(4,))):
        t=y[k]
        if t.shape!=(n,3,3,3,*d) or not np.isfinite(t).all() or t.min() < -1.e-5 or t.max() > 1.00001:
            raise ValueError(k)
        if d and not np.allclose(t.sum(-1),1.,atol=2.e-5):raise ValueError("probability "+k)
    joint=y["gate"]
    if y["turn"][:,:,0].any() or joint[:,:,0,:,[1,2]].any():raise ValueError("identity changed")
    stay=joint[...,2:].sum(-1)
    if not np.allclose(stay,stay[:,:,:1],atol=2.e-5):raise ValueError("inconsistent baseline")

class Residual:
    def __init__(self,name="fused",folder=FOLDER):
        if name not in NAMES:raise ValueError(name)
        d=Path(folder)
        self.s=session(d,name+".onnx",read(d/(name+".json")),"onnx")
    def predict(self,fields):
        n=len(fields["local"])
        if not n:raise ValueError("empty")
        for k,tail in zip(("local","arm","base","extra"),((91,),(3,3,49),(3,3,6),(67,))):
            x=fields[k]
            if x.shape!=(n,*tail) or not np.isfinite(x).all() or x.dtype!=np.float32:raise ValueError(k)
        blocks=[self.s.run(None,{k:v[ii] for k,v in fields.items()})
                for ii in np.array_split(np.arange(n),1+n//256)]
        y={k:np.concatenate(t) for k,t in zip(("reward","warning","turn","gate"),zip(*blocks))}
        validate(y)
        return y

def plan(old,new,incumbent,ready,late):
    # Replace estimated paired outcomes and alerts, leave the old flow and conditional risk terms frozen.
    def relative(m):
        if late:m=np.broadcast_to(m.mean(-1,keepdims=True),m.shape)
        return m-m[:,:,:1,:1]
    v=new["reward"]
    pair=relative(v[...,4]-v[...,0]+.5*(v[...,3]-v[...,1]))
    alarm=relative(new["warning"])
    costs,prior,fee=goodness(old,late)
    fixed=(costs["free_net"]-prior+.15*fee).mean(1)
    q=(pair-.15*alarm).mean(1)+fixed
    proposal,_,_=recommendations(q,ready,late)
    take=accept(pair,alarm,incumbent,proposal,ready,strict=False)
    r=np.arange(len(take))
    follow=q[r,take]
    next_move=np.where((follow.max(1)-follow[:,0]>LIMIT)&ready&(~np.full(len(r),late)),follow.argmax(1),0)
    def difference(u):
        return (u[r,:,proposal,0]-u[r,:,incumbent,0]).mean(1)
    return dict(now=take,next=next_move,table=q,proposal=proposal,
                edge=difference(pair),risk=difference(alarm))

def check():
    errors={}
    for k in NAMES:
        p=FOLDER/(k+"_ref.npz")
        assert digest(p)==read(FOLDER/(k+".json"))["sample"]
        with np.load(p) as z:y=dict(z)
        inputs={k:y[k] for k in ("local","arm","base","extra")}
        m=Residual(k)
        out=m.predict(inputs)
        err=max(float(abs(out[j]-y[j]).max()) for j in out)
        assert err<.0003
        errors[k]=err
        if k=="local":
            out2=m.predict(dict(inputs,extra=inputs["extra"]*0+3.))
            assert all(np.array_equal(a,out2[j]) for j,a in out.items())
    return errors
if __name__=="__main__":print(check())
