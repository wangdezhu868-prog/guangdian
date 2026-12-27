"""Portable, read-only G20. Every input is a local observation available before this action."""
from pathlib import Path
import numpy as np
from strategy_v2.g20_run import OUT,ROOT,TIMES,TEST,PLAN,read,put,sha,check
from strategy_v2.g8_live import predict,read_model
from strategy_v2.g7_options import allowed
CHOICE=OUT/"choice.json"
STUDY=OUT/"study.json"
METHODS=("pointer","plain","forest")
ACT=("continue","slow","yield")
XKEY=("x","early","meta","pieces","valid")
def tape(obs,cmd):
    a,b=np.asarray(obs,"f"),np.asarray(cmd,"f")
    if a.ndim!=3 or a.shape[1:]!=(6,28) or b.shape!=(len(a),5,2):raise ValueError("invalid local history")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (np.abs(b)>1.0001).any():raise ValueError("invalid sample")
    if not np.isin(a[:,:,11],[0,1]).all() or (a[:,:,23]<0).any():raise ValueError("invalid age or visibility")
    return np.concatenate((a,np.pad(b,((0,0),(0,1),(0,0)))),2)
def encode(x,tr,side):
    """Encode every track with the same transform, without its index or simulated identity."""
    if tr.shape!=(len(x),32,6) or not np.isfinite(tr).all():raise ValueError("requires 32 local six-field tracks")
    a=x[:,-1,:]
    px=np.where(side[:,None]==0,tr[:,:,0],3000.-tr[:,:,0])/1000.
    py=(tr[:,:,1]-1000.)/1000.
    own=a[:,0:1]/1000.
    oy=a[:,20:21]/1000.
    dx=px-own
    dy=py-oy
    rx=dx+a[:,12:13]/1000.
    ry=dy-a[:,21:22]/1000.
    ok=(tr[:,:,4]>=0)&(tr[:,:,5]>=.14)
    z=np.stack((px,py,abs(py),tr[:,:,2]==side[:,None],tr[:,:,2]==1-side[:,None],
        tr[:,:,3]/10.,tr[:,:,4]/4.,tr[:,:,5],dx,dy,rx,ry,np.hypot(rx,ry),
        np.hypot(px-2.8,py),np.hypot(dx,dy),rx*a[:,14:15]/1000.+ry*a[:,22:23]/1000.),2)
    return np.where(ok[:,:,None],z,0.).astype("f"),ok.astype("f")
def args(j,x,initial,side,parent,tracks):
    side=np.asarray(side);parent=np.asarray(parent)
    n=len(x)
    if (j not in (0,1) or n==0 or x.shape!=(n,6,30) or x.shape!=initial.shape or side.shape!=(n,) or parent.shape!=(n,)
        or not np.isin(side,[0,1]).all() or not np.isin(parent,[0,1,2]).all()):raise ValueError("context")
    meta=np.column_stack((side,np.eye(4,dtype="f")[parent.astype(int)+1 if j else np.zeros(n,int)])).astype("f")
    z,v=encode(x,np.asarray(tracks,"f"),side)
    return dict(x=x.astype("f"),early=(initial if j else x).astype("f"),meta=meta,pieces=z,valid=v)
def matrix(x):
    a,b=x["pieces"],x["valid"]
    return np.column_stack([x[k].reshape(len(a),-1) for k in ("x","early","meta")]+[a.sum(1)/b.sum(1,keepdims=True).clip(min=1),a.max(1),a.min(1)])
def select(j,q,x,live,threshold):
    n=len(x)
    if q.shape!=(n,9,2) or not np.isfinite(q).all():raise ValueError("bad estimate")
    # Paired win advantage less positive extra match risk, as in G19.
    u=q[...,0]-.75*np.maximum(0,q[...,1])
    u=u[:,:3 if j else 9].copy()
    u[:,0]=threshold
    can=np.asarray(live,bool)&(x[:,-1,11]>.5)&(x[:,-1,23]<.45)
    opt=np.arange(u.shape[1])//(1 if j else 3)
    u[:,opt==2]=np.where(allowed(x[:,-1])[:,None],u[:,opt==2],-np.inf)
    ix=np.where(can,u.argmax(1),0)
    return (ix if j else ix//3),ix
def ort(name):
    import onnxruntime as rt
    s=rt.SessionOptions();s.inter_op_num_threads=1;s.intra_op_num_threads=1
    return rt.InferenceSession(str(OUT/(name+".onnx")),s,providers=["CPUExecutionProvider"])
def run(engine,j,inputs):
    if isinstance(engine,list):
        y=predict(matrix(inputs),engine[j]).reshape(-1,9,2)
        return dict(value=y)
    return dict(zip((k.name for k in engine.get_outputs()),engine.run(None,{k:inputs[k] for k in XKEY})))
def seal():
    record=read(TEST)
    check(sha(PLAN)==record["schedule"] and sha(CHOICE)==record["choice"],"G20 holdout lock")
    for k,h in record["code"].items():check(sha(ROOT/k)==h,k)
    return sha(TEST)
class Player:
    def __init__(self,method="pointer"):
        self.method=method
        if method not in METHODS:raise ValueError("unknown policy")
        r=read(CHOICE)
        check(r["study"]==sha(STUDY),"source drift")
        self.threshold=r["methods"][method]["threshold"]
        files=[method+".onnx"] if method!="forest" else ["forest0.npz","forest1.npz"]
        for f in files:check(r["weights"][f]==sha(OUT/f),"bad model "+f)
        self.engine=ort(method) if method!="forest" else [read_model(OUT/f) for f in files]
    def batch(self,j,current,initial,side,parent,live):
        x=tape(*current[:2]);a=args(j,x,tape(*initial[:2]),side,parent,current[2])
        if np.asarray(live).shape!=(len(x),):raise ValueError("live shape")
        out=run(self.engine,j,a)
        decision,route=select(j,out["value"],x,live,self.threshold)
        return decision,route,out
    def choose(self,*inputs):return self.batch(*inputs)[0]
