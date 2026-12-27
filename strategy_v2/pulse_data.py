"""Read only completed, older paired forks. All training targets are labels."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"pulse"
MODEL=OUT/"model"
GROUPS=("watch/train","watch/random","watch/verify","watch/dr","lanes/fast","lanes/var")

def read(p):return json.loads(p.read_text("utf8"))
def digest(p):return sha256(p.read_bytes()).hexdigest()
def save(p,v):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False),"utf8")
    tmp.replace(p)
def join(ds):
    return {k:np.concatenate([a[k] for a in ds]) for k in ds[0]}
def load(name):
    path=ROOT/"results"/name
    meta=read(path/"manifest.json")
    assert meta["arms"][:3]==["read","probe","direct"]
    assert meta["sha"]==digest(path/"data.npz")
    with np.load(path/"data.npz",allow_pickle=False) as f:
        watch=name.startswith("watch/")
        n=len(f["board"])
        sel=np.argsort(f["allocation"],axis=0).T
        def get(k):
            v=f[k]
            return v[sel,np.arange(n)[:,None]][:,:3] if watch else v[:,:3]
        p=get("points")
        mask=(p>=0).all(1)&(f["role"]<8)
        assert np.array_equal(f['role'],np.arange(n)//(2*meta['layouts']))
        assert np.all(get("action")==np.arange(3))
        x=f["x"]
        score=get("score")
        truth=f["truth"] if watch else np.zeros((n,171,2),np.float32)
        truth[:,-1]=f["base"][:,2:4]
        known=np.full((n,171),watch,dtype=bool)
        known[:,-1]=True
        s=np.sign(truth[:,:,0]-truth[:,:,1]).astype(np.int64)+1
        cmd=get("command" if watch else "cmd")
        re=get("trajectory")[:,:,:3,:2]
        assert np.array_equal((1+np.sign(score[:,:,0]-score[:,:,1]))[mask],p[mask]*2)
        assert (cmd[:,0:1,0]==cmd[:,:,0]).all()
        early_alert=get("risk")>f["base"][:,None,4:7]
        d=dict(x=x,board=f["board"],role=f["role"],guard=f["stage"]==8,
            old=f["eligible"],outcome=(p*2).astype(np.int64),status=s,known=known,flags=early_alert.any(2),
            position=f["base"][:,:2],motion=cmd,path=re)
    return {k:v[mask] for k,v in d.items()}

def training():
    d=join([load(a) for a in GROUPS])
    tr=d["board"]%5!=0
    assert not set(d["board"][tr])&set(d["board"][~tr])
    assert np.isfinite(d["x"]).all()
    assert np.array_equal(d["old"],d["guard"]&(d["x"][:,-1,6]>.5)&((d["x"][:,-1,12]-d["x"][:,-1,13])<-.14))
    return d,tr
def directions(cmd):
    k=np.stack([cmd[:,:,t-6:t].mean(2) for t in (8,20,40)],2)
    x,y=k[...,0],k[...,1]
    return np.where(x*x+y*y<.01,0,np.where(abs(x)>abs(y),np.where(x>0,1,2),np.where(y<0,3,4)))

def events(base,path):
    ox,oy=base[:,0,None,None],base[:,1,None,None]
    x,y=path[...,0],path[...,1]
    back=(x>1.36)&(x>ox+.37)
    leave=((x<2.18)|(abs(y)>.38))&((x<ox-.26)|(abs(y-oy)>.25))
    each=np.stack((back,leave),-1)
    return each[:,:1].astype(np.int64)*2+each[:,1:].astype(np.int64)
