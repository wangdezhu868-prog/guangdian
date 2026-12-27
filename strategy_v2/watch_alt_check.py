"""One-shot verification on new Mini boards. No training, calibration or threshold search."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
import argparse
from pathlib import Path
import numpy as np
from strategy_v2.watch_metric import estimate
from strategy_v2.watch_alt import Conservative,decide
from strategy_v2.watch_alt_fit import design
from strategy_v2.watch_alt_data import ALT,OUT,load,join,with_gold,save,digest,read,split
from strategy_v2.watch_alt_metric import diagnostics


def comparison(d,scope,act):
    """Matched row outcomes. Shared PPO tiebreak only for external roles."""
    valid=d["valid"]
    keep=scope&valid[:,:4].all(1)
    result=dict(total=int(scope.sum()),n=int(keep.sum()),layouts=len(np.unique(d["board"][keep])))
    if not keep.any(): return result
    row=np.arange(len(keep))
    probe=d["eligible"].astype(int)
    plans=dict(read=np.zeros_like(act),repeat=np.full_like(act,3),probe=probe,stat=act)
    if "veto" in d: plans["gru"]=d["veto"]
    result["policies"]={}
    metrics=dict(win=d["win"],reg=d["outcome"]==2,draw=d["outcome"]==1,
                 alert=d["alerts"])
    for name,choice in plans.items():
        stats={k:int(v[row,choice][keep].sum()) for k,v in metrics.items()}
        stats.update(win_pct=100.*stats["win"]/int(keep.sum()),
            sent=int((d["action"][row,choice][keep]>0).sum()),
            effective=int((d["option"][row,choice][keep]>0).sum()))
        result["policies"][name]=stats
    cols=dict(count=keep,total=scope)
    for l,r in [("stat","probe"),("stat","avg"),("probe","avg"),("repeat","read")]+(
                    [("stat","gru"),("gru","probe")] if "gru" in plans else []):
        for k,v in metrics.items():
            y=v.astype(float)
            left=y[row,plans[l]]
            right=(y[:,0]+y[:,3])*.5 if r=="avg" else y[row,plans[r]]
            diff=left-right
            cols[f"{l}_{r}_{k}"]=diff*keep
            if k=="win" and r!="avg":
                result[f"{l}_{r}_flips"]=[int(((diff>0)&keep).sum()),int(((diff<0)&keep).sum())]
    def bound(plan,missing):
        return np.where(valid[row,plan],d["win"][row,plan],missing).astype(float)
    for key,missing in (("lower",0),("upper",1)):
        cols["worst_"+key]=(bound(act,missing)-bound(probe,1-missing))*(act!=probe)*scope
    result["effects"]=estimate(d["board"],cols)
    result["status_at_trigger"]=[]
    for s in range(3):
        use=keep&(d["status"][:,-1]==s)
        info=dict(n=int(use.sum()))
        for name,p in plans.items():
            info[name]=dict(won=int(d["win"][row,p][use].sum()),sent=int((p[use]==1).sum()))
        result["status_at_trigger"].append(info)
    return result


def evaluate(d,observer):
    a,b=observer.predict(d["x"])
    act=decide(a,b,d["eligible"],observer.cut)
    assert not ((act>0)&~d["eligible"]).any()
    if "p_status" in d:
        p=d["p_status"]
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1.,atol=1.e-5)
        assert np.array_equal(d["veto"],d["eligible"]&(p[:,2]<.30)&(p[:,0]>p[:,2]))
    external=d["role"]<8
    valid=d["valid"][:,:4].all(1)
    trigger=external&d["eligible"]
    out=dict(primary=comparison(d,trigger,act),external=comparison(d,external,act),
             selfplay_regular_only=comparison(d,~external,act),
             status=diagnostics(d,external&valid,a,b,act),
             triggered_status=diagnostics(d,trigger&valid,a,b,act))
    return out


def verify(model=ALT,validation=False):
    assert design()==read(ALT/"plan.json")
    observer=Conservative(model)
    assert observer.info["plan"]==digest(ALT/"plan.json")
    result=dict(fit=digest(model/"fit.json"),cut=observer.cut,checker=digest(Path(__file__)))
    if validation:
        data=join(load("train"),load("random"))
        _,val=split(data)
        d={k:v[val] for k,v in data.items()}
        d.update(valid=d["ok"],win=d["outcome"]==2)
        result.update(scope="Calibration subset only. Regulation wins, no shared gold. Not holdout.",
                      validation=evaluate(d,observer))
    else:
        result.update(scope="Held out. Primary = external, original eligible, first 4 complete, shared gold. Self-play regulation only.")
        domains=[]
        for tag in ("verify","dr"):
            d,provenance=with_gold(tag,load(tag))
            result[tag]=dict(source=provenance,**evaluate(d,observer))
            domains.append(d)
        both=join(*domains)
        assert len(np.unique(both["board"]))==192
        result["both"]=evaluate(both,observer)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("validation","confirm"))
    cli.add_argument("--model",type=Path,default=ALT)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    val=args.action=="validation"
    output=args.out or ALT/("validation.json" if val else "confirm.json")
    if output.exists(): raise FileExistsError(output)
    report=verify(args.model,val)
    save(output,report)
    current=report["validation" if val else "both"]
    print(report["scope"])
    print("Primary",current["primary"]["n"],current["primary"].get("effects",{}).get("stat_probe_win"))
    print(current["triggered_status"].get("probes",{}))
