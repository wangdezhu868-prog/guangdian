"""Fit only train/random. No held-out data paths used during fitting or model selection."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import argparse
from pathlib import Path
import sys
import numpy as np
from strategy_v2.watch_alt import features,predict_arrays,decide,Conservative,MARGINS
from strategy_v2.watch_alt_data import ROOT,OUT,ALT,digest,read,save,load,join,split
from strategy_v2.watch_alt_metric import diagnostics,actions

TRAIN=("train","random")
TIMES=(100,120,140,150,160,170)
FILES=("watch_alt.py","watch_alt_data.py","watch_alt_metric.py","watch_alt_fit.py","watch_metric.py","watch_alt_check.py")


def design():
    return dict(scripts={k:digest(ROOT/k) for k in FILES},
        parent=digest(OUT/"fit_plan.json"),inputs={k:digest(OUT/k/"design.json") for k in TRAIN},
        partition="Exactly watch_data. Four complete alternatives, board % 5 == 0 validation. No validation refit.",
        input="x only. Phase and eligibility serve the original guard exclusively.",
        prefix_indices=list(TIMES),sample_weights=[1,1,1,1,1,4],
        models="HistGradientBoostingClassifier 84 iterations + regularized multinomial logit. Mean probability for scores.",
        threshold="Both models require p(behind)-p(ahead)>cut. Among validation eligible histories keep >=75% of true behind, minimize requests when ahead, then maximize true-behind kept, minimize tied requests, then largest cut. Fallback cut=0 if infeasible.",
        cuts=list(MARGINS),primary="verify + dr, external 8, eligible at 102 s, complete first four including necessary shared PPO tiebreaks. Final win percentage point difference stat minus old probe. Paired 16384 board bootstrap by domain. Positive only if 95% lower bound > 0.",
        secondary="All external and each domain. Brier vs flow and GRU, held and attempted status mix, GRU comparisons, false releases when ahead, risk, repeat controls. No threshold selection from terminal wins.")


def choose(hist,linear,eligible,y):
    if not eligible.any(): raise ValueError("no validation triggers")
    rows=[]
    for cut in MARGINS:
        act=decide(hist,linear,eligible,cut)
        row=actions(act[eligible],y[eligible])
        behind=row["retained_behind_fraction"]
        rows.append(dict(cut=cut,feasible=behind is not None and behind>=.75,**row))
    good=[r for r in rows if r["feasible"]]
    if not good:return 0.,rows
    best=min(good,key=lambda r:(r["released_status"][2],-r["released_status"][0],
                                r["released_status"][1],-r["cut"]))
    return best["cut"],rows


def transform(model,lr,mu,scale):
    # Export numeric splits and leaf values, without serializing any executable object.
    trees=[p.nodes for stage in model._predictors for p in stage]
    size=max(len(t) for t in trees)
    fields={k:np.zeros((len(trees),size),dtype=np.int32 if k in ("feature","left","right") else float)
            for k in ("feature","threshold","left","right","leaf")}
    for j,t in enumerate(trees):
        assert not t["is_categorical"].any()
        end=t["is_leaf"].astype(bool)
        n=len(t)
        for key in ("left","right"):
            fields[key][j,:n]=np.where(end,np.arange(n),t[key])
        fields["feature"][j,:n]=np.where(end,0,t["feature_idx"])
        fields["threshold"][j,:n]=t["num_threshold"]
        fields["leaf"][j,:n]=t["value"]
    return dict(**fields,bias=model._baseline_prediction[0],
          depth=max(int(t["depth"].max()) for t in trees),
          mu=mu,scale=scale,coef=lr.coef_,intercept=lr.intercept_)


def train_model(traces,truth):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    f=np.concatenate([features(traces[:,:i+1]) for i in TIMES],axis=0)
    y=np.concatenate([truth[:,i] for i in TIMES])
    w=np.repeat([1.,1.,1.,1.,1.,4.],len(traces))
    h=HistGradientBoostingClassifier(max_iter=84,learning_rate=.065,max_leaf_nodes=12,
           max_depth=5,min_samples_leaf=44,l2_regularization=2.,early_stopping=False,random_state=14904)
    h.fit(f,y,sample_weight=w)
    mu=f.mean(0)
    scale=np.maximum(f.std(0),.035)
    lr=LogisticRegression(C=.009,solver="lbfgs",max_iter=500,tol=1e-6)
    lr.fit((f-mu)/scale,y,sample_weight=w)
    assert np.array_equal(h.classes_,np.arange(3)) and np.array_equal(lr.classes_,h.classes_)
    assert lr.n_iter_.max()<500
    return h,lr,transform(h,lr,mu,scale)


def train(dst):
    import sklearn
    assert design()==read(ALT/"plan.json")
    dataset=join(*[load(tag) for tag in TRAIN])
    fit,val=split(dataset)
    x=dataset["x"]
    y=dataset["status"]
    print("full train",fit.sum(),"validation",val.sum(),flush=True)
    hist,linear,arrays=train_model(x[fit],y[fit])
    f=features(x)
    a,b=predict_arrays(f,arrays)
    err=max(float(np.abs(hist.predict_proba(f)-a).max()),
            float(np.abs(linear.predict_proba((f-arrays["mu"])/arrays["scale"])-b).max()))
    assert err<1.e-10,err
    eligible=dataset["eligible"]
    cut,rows=choose(a[val],b[val],eligible[val],y[val,-1])
    action=decide(a,b,eligible,cut)
    assert not np.any((action>0)&~eligible)
    meta=dict(implementation=digest(ROOT/"watch_alt.py"),plan=digest(ALT/"plan.json"),
        domains={k:digest(OUT/k/"manifest.json") for k in TRAIN},
        versions=dict(python=sys.version.split()[0],numpy=np.__version__,sklearn=sklearn.__version__),
        export_max_abs_error=err,cut=cut,validation_grid=rows,train=int(fit.sum()),val=int(val.sum()),
        valid_boards=[int(len(np.unique(dataset["board"][k]))) for k in [fit,val]],
        n_incomplete=int((~(fit|val)).sum()),features=f.shape[1])
    for key,mask in dict(all=val,trigger=val&eligible,external_trigger=val&eligible&(dataset["role"]<8)).items():
        meta[key]=diagnostics(dataset,mask,a,b,action)
    dst.mkdir(exist_ok=True,parents=True)
    with (dst/"weights.npz").open("xb") as fp: np.savez_compressed(fp,**arrays)
    meta["weights"]=digest(dst/"weights.npz")
    save(dst/"fit.json",meta)
    verify=Conservative(dst).propose(x,dataset["stage"])
    assert np.array_equal(verify["eligible"],eligible)
    assert np.array_equal(verify["probe"],action)
    assert np.max(abs(verify["status"]-.5*(a+b)))<1.e-10
    print("cut",cut,meta["trigger"].get("probes"),"export error",err)
    print(meta["all"]["forecasts"])


if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("action",choices=("freeze","fit"))
    cmd.add_argument("--out",type=Path,default=ALT)
    args=cmd.parse_args()
    if args.action=="freeze":
        ALT.mkdir(exist_ok=True,parents=True)
        save(ALT/"plan.json",design())
    else: train(args.out)
