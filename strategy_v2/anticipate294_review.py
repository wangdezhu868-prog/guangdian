"""Count paired consequences and held-out calibration. No fitting, control or simulator imports."""
from pathlib import Path
import sys
import numpy as np
from strategy_v2.anticipate294 import predict,forecast,choose,report,OUT,digest,read,ROOT
from strategy_v2.pulse_data import directions,save
from strategy_v2.watch_metric import auc
from strategy_v2.early294_trial import OUT as DATA
def load():
    m=read(OUT/"model.json")
    assert m["source"]==digest(DATA/"manifest.json")
    assert digest(DATA/"data.npz")==read(DATA/"manifest.json")["sha"]
    with np.load(DATA/"data.npz",allow_pickle=False) as f:return dict(f)
def metric(p,a,prior):
    return dict(auc=auc(p,a),brier=float(((p-a)**2).mean()),freq_brier=float(((prior-a)**2).mean()),
                predicted=float(p.mean()),actual=float(a.mean()),n=int(a.size),events=int(a.sum()))
def paired(board,delta):
    u,ix=np.unique(board,return_inverse=True)
    rng=np.random.default_rng(385)
    draws=rng.integers(len(u),size=(16384,len(u)))
    tot=np.bincount(ix,weights=delta)[draws].sum(1)
    den=np.bincount(ix)[draws].sum(1)
    return np.percentile(tot/den,[2.5,97.5]).tolist()

def review():
    d=load()
    protocol=read(OUT/"plan.json")
    valid=d["valid"].all(1)
    tr=valid&d["fresh"]&np.isin(d["board"],protocol["fit"])
    test=valid&np.isin(d["board"],protocol["held"])
    y=d["y"][:,:5]
    pos=y[:,:,[7,19,39]]
    at=(pos[...,0]>=2.08)&(np.abs(pos[...,1])<.58)
    gate=at[:,:1].astype(int)*2+at[:,1:]
    direction=directions(y[...,9:11])
    turn=direction[:,1:]!=direction[:,:1]
    z=forecast(d["x"],d["plan"])
    now=choose(z,d["fresh"])
    alt=np.column_stack((np.zeros(len(now)),z["credit"][:,:,:,-1].mean(1))).argmax(1)
    active=np.where(d["fresh"],alt,0)
    assert not now[~d["fresh"]].any()
    assert (now<5).all()
    ext=test&(d["role"]<8)
    b=ext&d["fresh"]
    exams={}
    guess=z["counter"].mean(1).reshape(len(b),4,3,5,5).sum(-2)
    ref=z["origin"].mean(1)
    for j,h in enumerate(("1.2","3","6")):
        p=z["gate"].mean(1)[:,:,j]
        def score(v,f):return metric(v[b],f[b],f[tr].mean(0))
        exams[h]=dict(original=float((ref[b,j].argmax(-1)==direction[b,0,j]).mean()),
               original_freq=float((direction[b,0,j]==np.bincount(direction[tr,0,j]).argmax()).mean()),
               reply=float((guess[b,:,j].argmax(-1)==direction[b,1:,j]).mean()),
               stay_guess=float((ref[b,j].argmax(-1)[:,None]==direction[b,1:,j]).mean()),
               turn=score(z["change"].mean(1)[:,:,j],turn[:,:,j]),
               induced_return=score(p[:,:,1],gate[:,:,j]==1),induced_exit=score(p[:,:,2],gate[:,:,j]==2))
    comparisons={}
    goal=y[:,:,-1,2]-y[:,:,-1,3]
    alarm=(y[:,:,-1,4:7]>d["base"][:,None,4:7]).any(-1)
    for k,g in [("overall",ext),("siblings",test&~ext)]+[(str(j),ext&(d["tick"]==t)) for j,t in ((36,240),(60,400),(90,600))]:
        idx=np.flatnonzero(g)
        hist={}
        for m,v in [("network",now),("mean_unrestricted",active)]:
            delta=goal[idx,v[idx]]-goal[idx,0]
            hit=alarm[idx,v[idx]]
            ref_hit=alarm[idx,0]
            hist[m]=dict(n=len(idx),choice=np.bincount(v[idx],minlength=5).tolist(),
               mean=float(delta.mean()),ci=paired(d["board"][g],delta),alarm=int(hit.sum()),
               plus=int((hit&~ref_hit).sum()),minus=int((~hit&ref_hit).sum()),original=int(ref_hit.sum()))
        comparisons[k]=hist
    out=dict(model=digest(OUT/"model.json"),code=digest(Path(__file__)),groups=comparisons,
         predictions=exams,healthy=int(valid.sum()),replay=int(d["replay"].sum()),fresh=int(b.sum()))
    p=OUT/"review.json"
    if p.exists():assert read(p)==out
    else:save(p,out)
    samples=[]
    for j in (240,400,600):
        for action in range(5):
            ix=np.flatnonzero(b&(d["tick"]==j)&(now==action))
            if not len(ix):continue
            i=int(ix[0])
            r=report(d["x"][i:i+1],d["plan"][i:i+1])
            assert r["recommended"]==action
            samples.append(dict(time=j,role=int(d["role"][i]),side=int(d["side"][i]),board=int(d["board"][i]),
                  forecast=r,effects=(goal[i]-goal[i,0]).tolist(),turns=turn[i].tolist(),occupied=at[i].tolist()))
    p=OUT/"predictions.json"
    if p.exists():assert len(read(p)["rows"])==len(samples)
    else:save(p,dict(rows=samples))
    print(comparisons["overall"],exams["3"])
if __name__=="__main__":review()
