"""Independent reconstruction of paired alternatives. All axes here are [match, arm, ...]."""
from pathlib import Path
import numpy as np
from strategy_v2.watch_collect import ROOT,OUT,SETS,RIVALS,order,setup,digest,read

def direct3(cmd):
    # Intent proxy for the last six requested rival velocities at 1.2 / 3 / 6 s.
    v=np.stack([cmd[:,:,t-6:t].mean(2) for t in (8,20,40)],2)
    x,y=v[...,0],v[...,1]
    return np.where(x*x+y*y<.01,0,np.where(abs(x)>abs(y),np.where(x>0,1,2),np.where(y<0,3,4)))

def scores(pair):
    return np.sign(pair[...,0]-pair[...,1]).astype(np.int64)+1

def load(tag):
    folder=OUT/tag
    meta=read(folder/"manifest.json")
    header=read(folder/"design.json")
    assert all(meta[k]==v for k,v in header.items())
    assert all(meta[k]==v for k,v in setup().items())
    seed,dr,n=SETS[tag]
    assert (meta["first_seed"],meta["layouts"],meta["dr"])==(seed,n,dr)
    assert meta["sha"]==digest(folder/"data.npz")
    for k,v in meta["sha256"].items():
        assert digest(ROOT.parent/k)==v,k
    with np.load(folder/"data.npz",allow_pickle=False) as f:d=dict(f)
    m=n*2*(len(RIVALS)+2)
    idx=np.arange(m)
    assert np.array_equal(d["board"],seed+idx//2%n)
    assert np.array_equal(d["role"],idx//(2*n))
    assert np.array_equal(d["side"],idx%2)
    assert np.array_equal(d["allocation"],order(seed,m,len(meta["arms"])))
    rev=np.argsort(d.pop("allocation"),0)
    for k in ("action","option","points","regular","score","health","risk","command","trajectory","sequence"):
        d[k]=d[k][rev,idx].swapaxes(0,1)
    assert np.array_equal(d["x"][:,-1,:32],d["raw"][:,224:256])
    assert np.array_equal(d["stage"],d["raw"][:,408:418].argmax(-1))
    assert np.array_equal(d["fresh"],d["x"][:,-1,6]>.5)
    d["old"]=d["x"][:,-1,12]-d["x"][:,-1,13]
    assert np.array_equal(d["eligible"],(d["old"]<-.14)&(d["stage"]==8)&d["fresh"])
    assert np.array_equal(d["base"][:,2:4],d["truth"][:,-1])
    assert (d["truth"]>=0).all() and (d["truth"]<=45).all()
    # Counterfactual alternatives must include read, probe, direct and read again.
    assert meta["arms"][:4]==["read","probe","direct","repeat"]
    assert (d["action"][:,:4]==[0,1,2,0]).all()
    ok=d["points"]>=0
    outcome=scores(d["score"])
    side=d["side"][:,None]
    winner=np.where(outcome==1,-1,np.where(outcome==2,side,1-side))
    assert (d["regular"][ok]==winner[ok]).all()
    assert (d["health"][ok]==0).all() and np.isin(d["points"],[-1.,0.,.5,1.]).all()
    assert np.array_equal(d["points"][ok],(outcome/2)[ok])
    assert (d["option"][:,[0,3]]==-1).all()
    assert (d["option"][d["fresh"],2]==1).all()
    assert (d["command"][:,:4,0,:]==d["command"][:,0:1,0,:]).all()
    future_risk=d["risk"].astype(float)-d["base"][:,None,4:7]
    assert (future_risk[ok]>=0).all()
    return dict(**d,status=scores(d["truth"]),direction=direct3(d["command"]),outcome=outcome,
               ok=ok,alerts=(future_risk>0).any(-1))

def join(*ds):
    return {k:np.concatenate([z[k] for z in ds],axis=0) for k in ds[0]}

def load_train():
    d=join(load("train"),load("random"))
    valid=d["ok"].all(1)
    return d,valid&(d["board"]%5!=0),valid&(d["board"]%5==0)
