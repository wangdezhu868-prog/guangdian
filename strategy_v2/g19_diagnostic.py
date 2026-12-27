"""Exploratory only. Never consulted by G19 selection. OOF calibration and paired branch effects."""
import numpy as np
from strategy_v2.g19_fit import arrays,folds,selected,summary
from strategy_v2.g19_live import OUT,sha,read,put,ROOT,best,CHOICE
from strategy_v2.watch_metric import auc,estimate

def pred(d,t):
    with np.load(OUT/"joint_cv.npz") as f:
        assert read(OUT/"joint_fit.json")["cv"]==sha(OUT/"joint_cv.npz")
        p=f["direction"].astype(float);h=f["change"].astype(float)
    y=t["dir"];baseline=y[:,:1]
    target=((baseline!=y)&(baseline<5)&(y<5)).astype(float)
    assert np.isfinite(p).all() and np.allclose(p.sum(-1),1.,atol=1.e-5)
    ref=np.full_like(h,np.nan);direction=np.zeros_like(y)
    for tr,va in list(folds(d))[:4]:
        for stage in (0,1):
            mask=t["live"]&(t["stage"]==stage)
            a=mask&tr[t["i"]];b=mask&va[t["i"]]
            ref[b]=target[a].mean(0)
            direction[b]=np.eye(6)[y[a]].sum(0).argmax(-1)
    rows={}
    for j in (0,1):
        live=t["live"]&(t["stage"]==j)
        for a in range(3):
            for k in range(2):
                ii=(live,a,k)
                truth=y[ii]; label=target[ii];prob=h[ii];base=ref[ii]
                assert np.isfinite(base).all()
                val=(truth==p[ii].argmax(-1)).astype(float)
                vanilla=(truth==direction[ii]).astype(float)
                brier=(prob-label)**2;prior=(base-label)**2
                b=d["board"][t["i"][live]]
                diff=estimate(b,dict(samples=np.ones(len(b)),dummy=np.zeros(len(b)),accuracy=val-vanilla,brier=brier-prior))
                def mean(v):return float(v.mean())
                rows[str(24+j*8)+"-"+str(a)+"-"+str(k)]=dict(n=len(b),boards=len(set(b)),acc=mean(val),majority=mean(vanilla),
                      switches=int(label.sum()),actual=mean(label),probability=mean(prob),brier=mean(brier),constant=mean(prior),
                      auc=float(auc(prob,label)) if 0<label.sum()<len(label) else None,
                      delta_ci={i:(np.array(u["ci"])/100).tolist() for i,u in diff.items()})
    return rows
def analysis():
    d,t=arrays();n=len(d["board"]);idx=np.arange(n)
    name=read(CHOICE)["choice"]
    path=OUT/(name+"_cv.npz")
    assert sha(path)==read(OUT/(name+"_fit.json"))["cv"]
    with np.load(path) as z:q=z["value"]
    proposal,feedback=selected(d,t,q)
    late=best(1,q[n:2*n],t["x"][n:2*n],t["live"][n:2*n])[0]
    def score(opt):
        z=summary(d,opt)
        z["actual"]=int(d["executed"][idx,opt].any(1).sum())
        return z
    outcomes={k:score(a) for k,a in dict(stay=idx*0,first_only=feedback//3*3,
                 last_only=late,commit=proposal,feedback=feedback).items()}
    assert {k:outcomes['feedback'][k] for k in summary(d,feedback)}==read(CHOICE)["cv"][name]["closed"]
    data=[]
    for tag in ("fixed","noise"):
        file=OUT/"test"/tag/"results.npz"
        assert sha(file)==read(OUT/"score.json")["evidence"][tag]
        with np.load(file) as z:data.append(dict(z))
    z={k:np.concatenate([item[k] for item in data]) for k in data[0]}
    opt=z["request"][:,0]*3+z["request"][:,1]
    events=[]
    for i in np.flatnonzero(opt):
        j=int(opt[i]<3)
        assert z["focus"][i,j]
        x,y=z["base"][i,j],z["path"][i,j]
        events.append(dict(board=int(z["board"][i]),side=int(z["side"][i]),role=int(z["role"][i]),
            plan=f"{opt[i]:02d}" if opt[i]<3 else str(opt[i]//3)+str(opt[i]%3),noise=int(z["noise"][i]),
            switched=((x!=y)&(x<5)&(y<5)).astype(int).tolist(),
            win=int(z["win"][i,2])-int(z["win"][i,1]),flag=int(z["risk"][i,2])-int(z["risk"][i,1])))
    groups={}
    for k in sorted(set(e["plan"] for e in events)):
        m=[e for e in events if e['plan']==k]
        groups[k]=dict(n=len(m),plus=sum(e["win"]>0 for e in m),minus=sum(e["win"]<0 for e in m),
             flags=sum(e["flag"] for e in m),switched=sum(any(e["switched"]) for e in m),
             wins_when_switch=sum(e["win"] for e in m if any(e["switched"])))
    return dict(inputs=sha(OUT/"score.json"),code=sha(ROOT/"g19_diagnostic.py"),
        oof=pred(d,t),stages=outcomes,description="Plan digits are action ids. Command changes relative to 00. Conditional subgroups are descriptive only.",
        plans=groups,events=events)
if __name__=="__main__":
    z=analysis()
    p=OUT/"diagnostic.json"
    if not p.exists():put(p,z)
    else:
        old=read(p)
        assert old["stages"]==z["stages"] and old["events"]==z["events"] and old["plans"]==z["plans"]
        for k,row in old["oof"].items():
            for field,v in row.items():
                if isinstance(v,dict):
                    for sub in v:np.testing.assert_allclose(v[sub],z["oof"][k][field][sub],atol=1.e-8)
                elif v is None:assert z["oof"][k][field] is None
                else:np.testing.assert_allclose(v,z["oof"][k][field],atol=1.e-8)
    print(z["plans"],len(z["events"]))
    print(z["stages"])
