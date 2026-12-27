"""Read and verify watch_data-compatible arrays without installing simulation kernels."""
from pathlib import Path
import json
from hashlib import sha256
import numpy as np
from strategy_v2.watch_alt import gate

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"watch"
ALT=OUT/"alt"
SETS={"train":(18100000,False,64),"random":(18110000,True,64),
      "verify":(18200000,False,96),"dr":(18210000,True,96)}
ROLES="buzzer br3 ppo raid br2 shadow mirror defender read press".split()
ARMS=["read","probe","direct","repeat"]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p,v):
    with p.open("x",encoding="utf8") as f:
        json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def verify_files(source,base):
    for k,v in source.items():
        assert digest(base/k)==v,k


def status(truth):
    return np.sign(truth[...,0]-truth[...,1]).astype(int)+1


def load(tag):
    if not __debug__: raise RuntimeError("run without -O to retain checks")
    seed,dr,n=SETS[tag]
    folder=OUT/tag
    parent=read(OUT/"fit_plan.json")
    sim=parent["sim"]
    m=read(folder/"manifest.json")
    assert all(m[k]==v for k,v in read(folder/"design.json").items())
    assert all(m[k]==v for k,v in sim.items())
    assert (m["first_seed"],m["layouts"],m["dr"])==(seed,n,dr)
    assert m["sha"]==digest(folder/"data.npz")
    assert sim["source"]==digest(ROOT/"watch_collect.py") and sim["trigger"]==digest(ROOT/"end_trigger.py")
    assert sim["rivals"]==m["role_order"]==ROLES and m["shared_localization"]
    verify_files(sim["geometry"]["sources"],ROOT.parent)
    verify_files(sim["logic"],ROOT)
    verify_files(parent["source"],ROOT)
    verify_files(m["sha256"],ROOT.parent)
    eval_set=tag in ("verify","dr")
    assert m["arms"]==(ARMS+["swing_then_replan"] if eval_set else ARMS)
    if eval_set:
        plan=read(OUT/"verify_plan.json")
        assert m["extra"]==digest(OUT/"verify_plan.json")
        assert plan["original"]==parent and plan["domains"][tag]==[seed,dr,n]
        assert plan["train"]==digest(OUT/"fit_plan.json")
        assert plan["fit"]==digest(OUT/"model"/"fit.json")
        verify_files(plan["sources"],ROOT)
    with np.load(folder/"data.npz",allow_pickle=False) as z:
        d={k:z[k] for k in z.files if k not in ("trajectory","sequence","second_prior","second_inputs")}
    length=n*2*len(ROLES)
    ix=np.arange(length)
    assert np.array_equal(d["board"],seed+ix//2%n)
    assert np.array_equal(d["role"],ix//(2*n))
    assert np.array_equal(d["side"],ix%2)
    order=np.argsort(np.random.default_rng(seed+342).random((len(m["arms"]),length)),axis=0)
    assert np.array_equal(d.pop("allocation"),order)
    rev=np.argsort(order,axis=0)
    for key in ("points","regular","action","option","health","risk","score","command"):
        d[key]=d[key][rev,ix].swapaxes(0,1)
    x=d["x"]
    assert x.shape==(length,171,58) and x.dtype==np.float32 and np.isfinite(x).all()
    assert np.array_equal(x[:,-1,:32],d["raw"][:,224:256])
    assert np.array_equal(d["stage"],d["raw"][:,408:418].argmax(1))
    assert np.array_equal(d["fresh"],x[:,-1,6]>.5)
    assert np.array_equal(d["eligible"],gate(x,d["stage"]))
    assert np.array_equal(d["base"][:,2:4],d["truth"][:,-1])
    assert d["truth"].shape==(length,171,2) and ((d["truth"]>=0)&(d["truth"]<=45)).all()
    assert (d["action"][:,:4]==[0,1,2,0]).all()
    ok=d["points"]>=0
    outcome=status(d["score"])
    side=d["side"][:,None]
    winner=np.where(outcome==1,-1,np.where(outcome==2,side,1-side))
    assert (d["regular"][ok]==winner[ok]).all()
    assert (d["health"][ok]==0).all() and np.isin(d["points"],[-1.,0.,.5,1.]).all()
    assert np.array_equal(d["points"][ok],(outcome/2)[ok])
    assert (d["option"][:,[0,3]]==-1).all() and (d["option"][d["fresh"],2]==1).all()
    assert (d["command"][:,:4,0]==d["command"][:,0:1,0]).all()
    risk=d["risk"].astype(float)-d["base"][:,None,4:7]
    assert (risk[ok]>=0).all()
    fields=["x","board","role","side","stage","eligible","fresh","option","action"]
    if eval_set: fields+=["p_status","veto"]
    return dict(**{k:d[k] for k in fields},ok=ok,alerts=(risk>0).any(-1),
                status=status(d["truth"]),outcome=outcome)


def join(*ds):
    return {k:np.concatenate([d[k] for d in ds]) for k in ds[0]}


def split(d):
    good=d["ok"].all(1)
    train=good&(d["board"]%5!=0)
    val=good&(d["board"]%5==0)
    assert not np.intersect1d(d["board"][train],d["board"][val]).size
    return train,val


def linked(d,alive,who):
    """Gold only for tied external regular games. Global winner IDs, player-relative WDL."""
    ext=d["role"]<8
    assert ext.sum()==len(alive)==len(who)
    valid=d["ok"].copy()
    win=d["outcome"]==2
    draw=d["outcome"][ext]==1
    valid[ext]&=~draw|alive[:,None]
    win[ext]|=draw&(who[:,None]==d["side"][ext,None])
    return valid,win


def with_gold(tag,d):
    seed,dr,n=SETS[tag]
    if tag not in ("verify","dr"): raise ValueError("held-out domains only")
    src=OUT/(tag+"_gold.json")
    g=read(src)
    assert g["info"]==read(OUT/"fit_plan.json")["sim"] and g["policies"]==ROLES[:8]
    assert g["seed"]==seed+800000 and g["dr"]==dr and g["n"]==n
    assert g["source"]==digest(ROOT/"watch_gold.py") and g["trial"]==digest(ROOT/"strategy_trials.py")
    verify_files(g["sha"],ROOT.parent)
    result=g["result"]
    alive=np.array(result["valid"],bool)
    who=np.array(result["winner"])
    assert len(alive)==2*n*8
    assert (np.array(result["health"])[alive]==0).all() and np.isin(who[alive],[-1,0,1]).all()
    valid,win=linked(d,alive,who)
    return dict(d,valid=valid,win=win),dict(gold=digest(src),data=digest(OUT/tag/"manifest.json"),
            valid_gold=int(alive.sum()),unresolved_gold=int(((who<0)&alive).sum()))
