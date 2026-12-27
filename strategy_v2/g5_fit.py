"""CPU-only model selection for a single gold sprint decision.

Compare T-learner outcome differences to direct regression of paired
simulation differences. Held-out scores are not used in fitting.
The portable inference path depends only on NumPy and JSON.
"""
import json
import hashlib
from pathlib import Path
import numpy as np
from strategy_v2.g5_option import FEATURES

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"g5"
FAMILIES=("tree","extra","forest")
THRESHOLDS=(0.,.025,.05,.10)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p,obj):
    if p.exists():
        if read(p)!=obj:
            raise ValueError("Locked results differ: "+str(p))
        return
    p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n",encoding="utf8")


def load_policy(path=OUT/"model.json"):
    artifact=read(path)
    if artifact["features"]!=list(FEATURES):
        raise ValueError("Feature mismatch")
    return compile_policy(artifact)


def compile_policy(artifact):
    """Vectorize over all trees for the current frame. No sklearn or simulator."""
    trees=artifact["trees"]
    depth=max(t["depth"] for t in trees)
    offsets=np.cumsum([0]+[len(t["values"]) for t in trees[:-1]])
    feature=np.concatenate([t["feature"] for t in trees]).clip(0)
    threshold=np.concatenate([t["threshold"] for t in trees])
    def children(key):
        return np.concatenate([off+np.where(np.asarray(t[key])<0,
                   np.arange(len(t[key])),np.asarray(t[key])) for off,t in zip(offsets,trees)])
    left=children("left")
    right=children("right")
    values=np.concatenate([np.asarray(t["values"])*t["weight"] for t in trees])
    def predict(x):
        x=np.asarray(x,np.float32)
        if x.shape!=(len(x),len(FEATURES)) or not np.isfinite(x).all():
            raise ValueError("Invalid local input")
        idx=np.broadcast_to(offsets,(len(x),len(trees)))
        rows=np.arange(len(x))[:,None]
        for _ in range(depth):
            idx=np.where(x[rows,feature[idx]]<=threshold[idx],left[idx],right[idx])
        return values[idx].sum(1)-artifact["threshold"]
    return predict


def fit_estimators(family,mode,x,w):
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor
    def fit(values,y):
        if family=="tree":
            model=DecisionTreeRegressor(max_depth=3,min_samples_leaf=30,random_state=39)
        else:
            algo=ExtraTreesRegressor if family=="extra" else RandomForestRegressor
            model=algo(max_depth=6,min_samples_leaf=12,random_state=39,n_estimators=128,n_jobs=1)
        return model.fit(values,y)
    if mode=="paired":
        return [(1.,fit(np.concatenate(x),np.tile(w[1]-w[0],2)))]
    return [(1.,fit(x[1],w[1])),(-1.,fit(x[0],w[0]))]


def export(estimators):
    trees=[]
    for weight,model in estimators:
        forest=getattr(model,"estimators_",[model])
        for branch in forest:
            t=branch.tree_
            trees.append(dict(depth=t.max_depth,feature=t.feature.tolist(),
                threshold=t.threshold.tolist(),left=t.children_left.tolist(),right=t.children_right.tolist(),
                values=t.value[:,0,0].tolist(),weight=weight/len(forest)))
    return trees


def predict(estimators,x):
    return sum(weight*model.predict(x) for weight,model in estimators)


def select(x,w,r,groups):
    from sklearn.model_selection import GroupKFold
    tests=[]
    foldid=np.zeros(len(groups),int)
    folds=list(GroupKFold(n_splits=4).split(x[0],groups=groups))
    for f,(train,test) in enumerate(folds):
        if set(groups[train]) & set(groups[test]):
            raise ValueError("Layout crossed folds")
        foldid[test]=f
    for family in FAMILIES:
        for mode in ("paired","T"):
            preds=np.empty_like(w,float)
            for train,test in folds:
                fit=fit_estimators(family,mode,x[:,train],w[:,train])
                for i in (0,1):
                    preds[i,test]=predict(fit,x[i,test])
            for threshold in THRESHOLDS:
                # Symmetric proxy only. Confirmation runs the rule inside the simulator.
                selected=(preds>threshold).mean(0)
                wins=selected*(w[1]-w[0])
                risk=selected*(r[1]-r[0])
                tests.append(dict(family=family,mode=mode,threshold=threshold,
                    switches=float(selected.sum()),win_proxy=float(wins.sum()),
                    risk_proxy=float(risk.sum()),fold_net=[float(wins[foldid==f].sum()) for f in range(4)]))
    available=[d for d in tests if d["switches"]>=.05*len(groups)]
    if not available:
        raise ValueError("No candidate acts on 5% of eligible examples")
    winner=max(available,key=lambda d:(d["win_proxy"],-d["risk_proxy"],-d["switches"]))
    return winner,tests


def main():
    import sklearn
    from strategy_v2.g5_report import stage
    model=OUT/"model.json"
    if (OUT/"confirm"/"manifest.json").exists() and not model.exists():
        raise ValueError("Cannot select after confirmation")
    data,report=stage("train")
    save(OUT/"train"/"summary.json",report)
    x,w,r,groups=[],[],[],[]
    for d in data:
        # Both arms must have live, eligible observations before intervention.
        eligible=d["eligible"].all(0)&d["keep"][...,None]
        x.append(d["x"][:,0][:,eligible])
        w.append((d["p"][:,eligible]==1).astype(float))
        r.append(d["risk"][:,eligible].any(-1).astype(float))
        groups.append(d["boards"][eligible])
    x,w,r=[np.concatenate(t,axis=1) for t in (x,w,r)]
    groups=np.concatenate(groups)
    winner,cv=select(x,w,r,groups)
    fit=fit_estimators(winner["family"],winner["mode"],x,w)
    inputs={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__).resolve(),ROOT/"g5_report.py",
                ROOT/"g5_option.py",ROOT/"g3_report.py",*sorted((OUT/"train").glob("*.json"))]}
    artifact=dict(features=list(FEATURES),sklearn=sklearn.__version__,trees=export(fit),inputs=inputs,
        eligible_pairs=len(groups),layouts=int(len(np.unique(groups))),cv=cv,selected=winner,threshold=winner["threshold"],
        rule="4-fold by layout, >=5% switches among jointly eligible examples, maximize symmetric proxy win gain; fewer risk flags then fewer switches break ties.",
        objective="One fixed 3.90 s local decision. Confirm all six batches, pure wins vs PPO.")
    inference=compile_policy(artifact)
    all_x=np.concatenate(x)
    actual=inference(all_x)
    expected=predict(fit,all_x)-winner["threshold"]
    err=float(abs(actual-expected).max())
    if err>1e-8 or ((actual>0)!=(expected>0)).any():
        raise ValueError("Tree export discrepancy")
    artifact["export_max_error"]=err
    save(model,artifact)
    print("Frozen",winner,"eligible",len(groups),"layouts",artifact["layouts"],"error",err,flush=True)


if __name__=="__main__":
    main()
