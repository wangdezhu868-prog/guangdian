"""Verify the prospectively frozen, single-policy confirmation. No model fitting or tuning."""
from strategy_v2.pulse_confirm import (HOME,N,COUNT,LOCK,SEED,ARMS,design,base)
from strategy_v2.pulse_data import ROOT,MODEL,OUT,read,save,digest
from strategy_v2.pulse_live import Pulse,steer
from strategy_v2.watch_metric import estimate
from strategy_v2.watch_alt import gate
import numpy as np
import sys

def audit():
    assert read(LOCK)==design()
    manifest=read(HOME/"manifest.json")
    raw=HOME/"data.npz"
    assert manifest["sha"]==digest(raw)
    assert all(manifest[k]==v for k,v in read(HOME/"design.json").items())
    gold=read(HOME/"confirm_gold.json")
    assert manifest["plan"]==gold["plan"]==digest(LOCK)
    assert gold["info"]==base.setup() and gold["dr"] and gold["n"]==N and gold["seed"]==SEED+800000
    assert list(base.RIVALS)==gold["rivals"]
    for k,v in [*manifest["sha256"].items(),*gold["sha"].items()]:assert digest(ROOT.parent/k)==v
    with np.load(raw,allow_pickle=False) as f:d=dict(f)
    assert COUNT==len(d["board"])
    r=np.arange(COUNT)
    assert np.array_equal(d["allocation"],base.order(SEED,COUNT,4))
    assert (d["policy"]==np.arange(4)).all()
    assert np.array_equal(d["board"],SEED+r//2%N)
    assert np.array_equal(d["side"],r%2) and np.array_equal(d["role"],r//(2*N))
    assert np.isfinite(d["x"]).all() and d["x"].shape==(COUNT,171,58)
    for k in ("base","stage","fresh"):assert (d[k]==d[k][:,:1]).all()
    assert (d["cmd"][:,:,0]==d["cmd"][:,:1,0]).all()
    assert np.array_equal(d["act"][:,1],gate(d["x"],d["stage"][:,0]))
    assert (d["act"][:,0]==0).all()
    assert (d["act"]==d["arm"]).all()
    assert ((d["act"]>0)==(d["option"]>0)).all()
    assert (d["act"][:,2]==d["act"][:,3]).all()
    assert (d["option"][:,2]==d["option"][:,3]).all()
    # Replay full portable ONNX + forest per guard record in isolation.
    m=Pulse(MODEL)
    replay=np.flatnonzero((d["stage"][:,0]==8)&d["fresh"][:,0])
    for i in replay:
        u=m.decision(d["x"][i:i+1],8,True)
        assert np.array_equal(d["values"][i],u["tree_delta"])
        assert d["act"][i,2]==u["proposals"]["tree"] and d["act"][i,1]==u["proposals"]["old"]
    assert not np.delete(d["act"],replay,axis=0).any()
    active=d["act"]>0
    v=d["local"][active].reshape(-1,11)
    mismatches=0
    max_error=0.
    for j in range(0,len(v),24000):
        part=v[j:j+24000]
        applied,ix=steer(np,part[:,:2],part[:,2:7],part[:,7:9])
        mismatches+=int((ix!=d["turns"][active].reshape(-1)[j:j+len(ix)]).sum())
        max_error=max(max_error,float(np.abs(applied-part[:,9:]).max()))
    assert not d["turns"][~active].any()
    ok=d["points"]>=0
    assert (d["health"][ok]==0).all()
    side=d["side"][:,None]
    lead=d["score"][...,0]-d["score"][...,1]
    assert (d["regular"][ok]==np.where(lead==0,-1,np.where(lead>0,side,1-side))[ok]).all()
    assert (d["points"][ok]==(.5+.5*np.sign(lead))[ok]).all()
    g=gold["result"]
    go=np.asarray(g["winner"])[:,None]
    ga=np.asarray(g["valid"],bool)
    assert len(ga)==len(go)==COUNT and np.isin(go[ga],[-1,0,1]).all()
    assert (np.asarray(g["health"])[ga]==0).all()
    valid=ok&((lead!=0)|ga[:,None])
    win=(lead>0)|((lead==0)&(side==go))
    late=d["risk"].astype(int)-d["base"][:,:,4:7]
    assert (late[ok]>=0).all()
    d.update(valid=valid,win=win,reg=lead>0,draw=lead==0,lead=lead,alert=(late>0).any(2),
           num=late.sum(2),full_alert=(d["risk"]>0).any(2),gold_unknown=(go<0)&(lead==0))
    proof=dict(sha=manifest["sha"],plan=digest(LOCK),evaluator=digest(ROOT/"pulse_validate.py"),
         gold=digest(HOME/"confirm_gold.json"),seconds=manifest["seconds"],valid_gold=int(ga.sum()),valid_regular=int(ok.sum()),
         portable=int(len(replay)),velocities=len(v),difference=mismatches,max_error=max_error)
    return d,proof

def summary(d,scope):
    use=d["valid"].all(1)&scope
    n=int(use.sum())
    out=dict(n=n,total=int(scope.sum()),records={},transitions={})
    fields=("win","points","lead","reg","draw","alert","num","full_alert","gold_unknown")
    for j,k in enumerate(ARMS):
        rec=out["records"][k]={v:float(d[v][use,j].sum()) for v in fields}
        rec["actions"]=np.bincount(d["act"][use,j],minlength=3).tolist()
    cols=dict(n=use,total=scope)
    for a,b in [(2,1),(3,1),(2,0),(3,2),(1,0)]:
        key=ARMS[a]+"_vs_"+ARMS[b]
        for k in ("win","alert","points","full_alert"):
            dif=d[k][:,a].astype(float)-d[k][:,b]
            cols[key+"_"+k]=dif*use
        delta=d["win"][use,a].astype(int)-d["win"][use,b]
        out["transitions"][key]=dict(changed=int((d["act"][use,a]!=d["act"][use,b]).sum()),
           plus=int((delta>0).sum()),minus=int((delta<0).sum()))
    for j in (0,1):
        def fill(ix,q):return np.where(d["valid"][:,ix],d["win"][:,ix],q).astype(float)
        cols["worst_"+str(j)]=(fill(2,j)-fill(1,1-j))*scope
    out["effect"]=estimate(d["board"],cols)
    return out

def main():
    d,proof=audit()
    all_=summary(d,np.ones(COUNT,bool))
    group={k:summary(d,d["role"]==j) for j,k in enumerate(base.RIVALS)}
    effect=all_["effect"]["tree_vs_old_win"]
    ok=effect["ci"][0]>0 and all_["effect"]["tree_vs_old_alert"]["net"]<=0
    mat=[]
    wins=d["win"].astype(int)
    for a in range(2):
        for b in range(3):
            ix=d["valid"].all(1)&(d["act"][:,1]==a)&(d["act"][:,2]==b)
            mat.append(dict(old=a,tree=b,n=int(ix.sum()),delta=int((wins[ix,2]-wins[ix,1]).sum())))
    answer=dict(proof=proof,primary=all_,pass_rule=bool(ok),changes=mat,groups=group)
    save(HOME/"outcome.json",answer)
    print(proof)
    print("complete",all_["n"],"primary",effect,"pass",ok)
if __name__=="__main__":main()
