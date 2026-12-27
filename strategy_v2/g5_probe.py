"""Retrospective local forecast of which side will finish by 7.95 seconds.

Never called by the control policy. Only the default PPO slot is used to avoid
mixing different continuation policies. NumPy inference, sklearn training only.
"""
import argparse
from pathlib import Path

import numpy as np
from strategy_v2.g5_option import FEATURES
from strategy_v2.g5_fit import OUT,read,save,digest

SLOTS={"5.10":1,"6.00":2}
HORIZON=7.95
LOCS={"pose":[0,1],"motion":[0,1,2,3],"camera":list(range(16)),"full":list(range(20))}
DST=OUT/"probe.json"


def dataset(rows,which):
    samples=[]
    for block,d in enumerate(rows):
        valid=d["keep"][...,None]&d["live"][0,which]
        x=d["x"][0,which][valid]
        p=d["p"][0][valid]
        time=d["time"][0][valid]
        # Only events decided no later than the target time count as a decision.
        decided=(time>0)&(time<=HORIZON+.0005)&(p!=.5)
        labels=np.where(decided,(p==0).astype(int),2)
        samples.append((x,labels,d["boards"][valid],np.full(len(x),block)))
    return tuple(np.concatenate(vals) for vals in zip(*samples))


def forecast(x,params):
    values=np.asarray(x,dtype=np.float64)
    if values.ndim!=2 or values.shape[1]!=len(FEATURES) or not np.isfinite(values).all():
        raise ValueError("Expected local feature rows")
    inputs=(values[:,params["cols"]]-params["mean"])/params["scale"]
    logits=inputs@np.asarray(params["coef"]).T+params["bias"]
    logits-=logits.max(1,keepdims=True)
    e=np.exp(logits)
    return e/e.sum(1,keepdims=True)


def fit():
    import sklearn
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from strategy_v2.g5_report import stage
    data,_=stage("train")
    params=dict(classes=["own_first","rival_first","unresolved_at_7.95"],features=list(FEATURES),
        sklearn=sklearn.__version__,source=digest(Path(__file__)),training=digest(OUT/"train"/"summary.json"),
        primary="PPO only, full 5.10 s feature set, multiclass Brier vs train prevalence. Time and feature ablations secondary.",
        models={})
    for sec,i in SLOTS.items():
        x,y,*_=dataset(data,i)
        block=params["models"][sec]=dict(prior=(np.bincount(y)/len(y)).tolist(),n=len(y))
        for key,idx in LOCS.items():
            norm=StandardScaler().fit(x[:,idx])
            z=norm.transform(x[:,idx])
            clf=LogisticRegression(C=.25,max_iter=500,random_state=913).fit(z,y)
            cfg=block[key]=dict(cols=idx,mean=norm.mean_.tolist(),scale=norm.scale_.tolist(),
                                coef=clf.coef_.tolist(),bias=clf.intercept_.tolist())
            err=float(abs(forecast(x,cfg)-clf.predict_proba(z)).max())
            if err>1e-5:
                raise ValueError("Portable probability mismatch")
            cfg["export_max_error"]=err
    save(DST,params)
    print("Probe locked",[(s,m["n"]) for s,m in params["models"].items()])


def paired_error(diff,boards,blocks):
    rng=np.random.default_rng(94635)
    draws=np.zeros((8192,2))
    for b in np.unique(blocks):
        ids=boards[blocks==b]
        i=ids-ids.min()
        a=np.stack([np.bincount(i,weights=diff[blocks==b]),np.bincount(i)],1)
        draws+=a[rng.integers(0,len(a),(8192,len(a)))].sum(1)
    return np.percentile(draws[:,0]/draws[:,1],[2.5,97.5]).round(5).tolist()


def test(data):
    cfg=read(DST)
    if cfg["source"]!=digest(Path(__file__)) or cfg["training"]!=digest(OUT/"train"/"summary.json"):
        raise ValueError("Probe provenance")
    result={}
    for sec,i in SLOTS.items():
        x,y,boards,blocks=dataset(data,i)
        models=cfg["models"][sec]
        probs={"prior":np.tile(models["prior"],(len(y),1))}
        for key in LOCS:
            probs[key]=forecast(x,models[key])
        rows=result[sec]=dict(n=len(y),actual=np.bincount(y,minlength=3).tolist(),models={})
        errors={}
        for key,p in probs.items():
            errors[key]=((np.eye(3)[y]-p)**2).sum(1)
            rows["models"][key]=dict(accuracy=round(float((p.argmax(1)==y).mean()),5),
                         brier=round(float(errors[key].mean()),5),
                         nll=round(float(-np.log(p[np.arange(len(y)),y].clip(1e-12)).mean()),5))
        for key in ("prior","pose","motion","camera"):
            diff=errors["full"]-errors[key]
            rows["full_minus_"+key]=dict(brier=round(float(diff.mean()),5),
                                         ci=paired_error(diff,boards,blocks))
        groups=rows["groups"]={}
        def group(key,k):
            groups[key]=dict(n=int(k.sum()),counts=np.bincount(y[k],minlength=3).tolist(),
                predicted_own=round(float(probs["full"][k,0].mean()),4) if k.any() else None)
        own=probs["full"][:,0]
        group("predicted_below_20",own<.2)
        group("predicted_20_to_50",(own>=.2)&(own<.5))
        group("predicted_50_or_more",own>=.5)
        for strip in (False,True):
            for moving in (False,True):
                group(("fresh_strip" if strip else "no_fresh_strip")+("_advancing" if moving else "_slow"),
                      ((x[:,5]>0)==strip)&((x[:,2]>=80.)==moving))
    return result


def report():
    from strategy_v2.g5_report import stage,batch,verify
    from strategy_v2.g5_repeat import DEST,BLOCKS,null,verify_plan
    data,summary=stage("confirm")
    verify_plan()
    verify(DEST,read(DEST/"summary.json")["inputs"])
    repeat=[batch(DEST/("null_"+tag+".json"),seed,drseed,null) for tag,seed,drseed in BLOCKS]
    out=dict(source=digest(DST),confirm_hashes=summary["hashes"],repeat_summary=digest(DEST/"summary.json"),
             confirm=test(data),repeat=test(repeat))
    save(OUT/"probe_metrics.json",out)
    print("Local forecasts",out["confirm"]["5.10"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("fit","report"))
    fit() if p.parse_args().action=="fit" else report()
