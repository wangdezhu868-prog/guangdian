"""Cross-fitted policy routing with measured full-game outcomes on shift294 only."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from itertools import combinations
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from strategy_v2.finish294 import (
    OUT, ROOT, CONTROLLERS, METHODS, HEADS, read, sha, forecast, choose, features, walk)
from strategy_v2.finish294_data import FOLDS, TIMES, shift_data, folds, validate_folds
from strategy_v2.pulse_data import save

PARAM = dict(n_estimators=128,min_samples_leaf=20,max_features="sqrt",max_depth=8,
             random_state=29401,n_jobs=2)
CART = dict(max_depth=3,min_samples_leaf=48,random_state=29401)
MIN_LEAF = 64
ABLATIONS = ("snapshot","reg","short")
RUNS = METHODS[1:]+ABLATIONS


def design():
    old = ROOT/"results/shift294"
    source = ["finish294.py","finish294_data.py","finish294_fit.py","finish294_report.py",
              "finish294_transfer.py","finish294_check.py"]
    files = ["seal.json","summary.json"]+[k+"/"+j+".json"
                  for k in ("fixed","noise") for j in ("play","gold")]
    return dict(source={k:sha(ROOT/k) for k in source},study={k:sha(old/k) for k in files},
        sklearn=sklearn.__version__,numpy=np.__version__,controllers=list(CONTROLLERS),
        parameters=dict(forest=PARAM,cart=CART,stump_min=MIN_LEAF),
        folds=FOLDS,split="Domain-specific fixed seeded partitions of 24 whole boards into "
        "6 groups of 4. Each outer test has 8 boards, preserving roles, sides, repetitions "
        "and gold. Exclude both held folds from every inner fit. No role or domain feature.",
        primary="Full-match paired wins with shared gold. Select once at 36s from whole, "
        "early_tree or anticipate. Train on jointly valid external shift294 trajectories only. "
        "A learned route must have strictly positive predicted win delta and nonpositive "
        "alert delta. Inner held decisions choose the method by wins among methods with "
        "no net extra alert games, ties favor fewer alerts then fewer departures. Include "
        "always-whole fallback. Outer-fold estimate evaluates the entire routing procedure.",
        methods=list(METHODS),ablations=list(ABLATIONS),
        reaction="Joint ExtraTrees uses measured paired command changes and gate occupancy "
        "differences at +1.2/3/6s as additional training targets only, scaled by 1/sqrt(3). "
        "ExtraTrees removes the auxiliary labels. Same raw local observations for both.",
        time="Compare same ExtraTrees with regulation-only wins and alerts or 9.6s net "
        "margin and incremental warnings. Never train on a future score as an input.",
        transfer="Only after freezing all models, evaluate common actions on duel294. "
        "Recompute shift policies along recorded local histories. Match every action up to "
        "each horizon, report support and worst/best bounds for unmatched rows. No tuning.",
        inference="Cluster intervals descriptive only. Old results were previously examined. "
        "No independent confirmatory test and no promotion from existing data.")


def paired(score,alarm):
    s,a = score.astype(float),alarm.astype(float)
    return np.column_stack((s[:,1:]-s[:,:1],a[:,1:]-a[:,:1],s[:,0],a[:,0]))


def targets(d):
    full = paired(d["win"],d["alert"])
    res = {m:full for m in RUNS}
    res["reg"] = paired(d["reg_win"],d["reg_alert"])
    res["short"] = paired(d["margin"][:,:,3],d["short_alert"])
    res["joint"] = np.column_stack((full,d["response"].reshape(len(full),-1)/np.sqrt(3)))
    return res


def stump(x,y):
    """Depth-one exhaustive policy search, using observed rewards for all actions.

    Based on grf-labs/policytree. Here every action is observed on the same
    initial board. Add a predicted leaf safety veto. No propensity estimation.
    """
    n = len(x)
    total = y.sum(0)
    def welfare(s):
        return np.maximum(0.,np.where(s[...,2:4]<=0.,s[...,:2],-np.inf).max(-1))
    best = welfare(total)
    answer = dict(root=np.zeros(1,int),depth=np.array(0),column=np.zeros(1,int),
        threshold=np.zeros(1),left=np.zeros(1,int),right=np.zeros(1,int),value=y.mean(0,keepdims=True))
    if n<2*MIN_LEAF:
        return answer
    for k in range(x.shape[1]):
        ix = np.argsort(x[:,k],kind="stable")
        v = x[ix,k]
        splits = np.flatnonzero(v[1:]!=v[:-1])+1
        s = splits[(splits>=MIN_LEAF)&(splits<=n-MIN_LEAF)]
        if not len(s):
            continue
        before = np.cumsum(y[ix],axis=0)[s-1]
        gain = welfare(before)+welfare(total-before)
        j = np.argmax(gain)
        if gain[j]<=best:
            continue
        best = gain[j]
        t = s[j]
        cut = .5*(float(v[t-1])+float(v[t]))
        answer = dict(root=np.zeros(1,int),depth=np.array(1),column=np.array([k,0,0]),
            threshold=np.array([cut,0.,0.]),left=np.array([1,1,2]),right=np.array([2,1,2]),
            value=np.stack((total/n,before[j]/t,(total-before[j])/(n-t))))
    return answer


def pack(models):
    trees = [m.tree_ for m in models]
    root = np.cumsum([0]+[t.node_count for t in trees[:-1]],dtype=np.int32)
    w = dict(root=root,depth=np.array(max(t.max_depth for t in trees)))
    for k,attr in (("left","children_left"),("right","children_right")):
        w[k] = np.concatenate([offset+np.where(getattr(t,attr)<0,np.arange(t.node_count),
                    getattr(t,attr)) for t,offset in zip(trees,root)]).astype("i")
    w["column"] = np.concatenate([np.maximum(t.feature,0) for t in trees]).astype("i")
    w["threshold"] = np.concatenate([t.threshold for t in trees])
    w["value"] = np.concatenate([t.value[:,:,0] for t in trees])
    return w


def fit(name,x,y):
    if name=="stump":
        return stump(x,y)
    if name=="cart":
        model = DecisionTreeRegressor(**CART)
    elif name=="forest":
        model = RandomForestRegressor(**PARAM)
    else:
        model = ExtraTreesRegressor(**PARAM)
    model.fit(x,y)
    if name!="cart":
        model.n_jobs = 1
    w = pack([model] if name=="cart" else model.estimators_)
    err = float(abs(walk(x,w)-model.predict(x)).max())
    if err>1.e-10:
        raise RuntimeError("exported forest differs "+str(err))
    return w


def inputs(d):
    u = features(d["x"],d["plan"])
    return {k:u if k!="snapshot" else np.column_stack((d["x"][:,-1],d["plan"])) for k in RUNS}


def held_prediction(name,x,y,k,exclude):
    valid = np.isin(k,exclude)
    if not valid.any() or valid.all():
        raise ValueError("bad split")
    forest = fit(name,x[~valid],y[~valid])
    pred = np.full_like(y,np.nan)
    pred[valid] = walk(x[valid],forest)
    return pred


def best(d,choices,mask):
    """Uses outcomes on the supplied training folds only. No held labels."""
    ix = np.flatnonzero(mask)
    details = {}
    score = []
    for name in METHODS:
        a = choices[name][ix]
        positive = int(d["win"][ix,a].sum()-d["win"][ix,0].sum())
        alerts = int(d["alert"][ix,a].sum()-d["alert"][ix,0].sum())
        switched = int((a!=0).sum())
        details[name] = dict(extra_wins=positive,extra_alerts=alerts,switched=switched)
        if alerts<=0:
            score.append((positive,-alerts,-switched,-METHODS.index(name),name))
    return dict(method=max(score)[-1],n=len(ix),inner=details)


def crossfit(d,k,verbose=True):
    validate_folds(d,k)
    x,y = inputs(d),targets(d)
    fresh = d["x"][:,-1,6]>.5
    n = len(k)
    held = {}
    pairs = {}
    for name in RUNS:
        start = monotonic()
        o = np.zeros_like(y[name])
        for j in range(FOLDS):
            q = held_prediction(name,x[name],y[name],k,[j])
            o[k==j] = q[k==j]
        if not np.isfinite(o).all():
            raise RuntimeError("missing prediction")
        held[name] = o
        if name in METHODS:
            # One fit can serve the two orientations of (outer,inner). Neither
            # held fold enters the fit, even through feature normalization.
            pair = np.full((FOLDS,n),-1,int)
            for i,j in combinations(range(FOLDS),2):
                p = held_prediction(name,x[name],y[name],k,[i,j])
                for outer,inner in ((i,j),(j,i)):
                    m = k==inner
                    pair[outer,m] = choose(p[m],fresh[m])
            if not np.array_equal(pair<0,np.arange(FOLDS)[:,None]==k[None]):
                raise RuntimeError("inner coverage")
            pairs[name] = pair
        if verbose:
            print(name,"OOF seconds",round(monotonic()-start,2),flush=True)
    picks = {name:choose(q,fresh) for name,q in held.items()}
    picks["whole"] = np.zeros(n,int)
    picks["early_tree"] = np.ones(n,int)
    picks["anticipate"] = np.full(n,2,int)
    route = np.full(n,-1,int)
    selected = []
    for i in range(FOLDS):
        train = k!=i
        inner = {name:pair[i] for name,pair in pairs.items()}
        inner["whole"] = picks["whole"]
        result = best(d,inner,train)
        result.update(fold=i,held_boards=np.unique(d["board"][~train]).tolist())
        route[~train] = picks[result["method"]][~train]
        selected.append(result)
    if (route<0).any():
        raise RuntimeError("incomplete route")
    picks["nested"] = route
    return picks,held,pairs,selected,best(d,picks,np.ones(n,bool))


def export(d,selected,path):
    x,y = inputs(d),targets(d)
    hashes = {}
    errors = {}
    for name in METHODS[1:]:
        w = fit(name,x[name],y[name])
        file = path/(name+".npz")
        np.savez_compressed(file,**w)
        hashes[file.name] = sha(file)
        with np.load(file,allow_pickle=False) as f:
            unpacked = walk(x[name],dict(f))
        errors[name] = float(np.abs(unpacked-walk(x[name],w)).max())
    return dict(selected=selected["method"],weights=hashes,roundtrip_error=errors,
       controllers=list(CONTROLLERS),heads=list(HEADS),version=1,
       input="one time at t=36, local x[n,11,58], own plan[n,16]",
       fallback="insufficient confirmation: shadow only, do not replace whole")


def run():
    path = OUT
    path.mkdir(exist_ok=True,parents=True)
    if (path/"model.json").exists():
        raise FileExistsError("trained policy exists")
    plan = design()
    if not (path/"plan.json").exists():
        save(path/"plan.json",plan)
    if read(path/"plan.json")!=plan:
        raise ValueError("protocol mismatch")
    d = shift_data()
    k = folds(d)
    picks,held,pairs,selected,final = crossfit(d,k)
    files = {name:d[name] for name in ("board","gold_board","side","role","domain","win","alert",
             "reg_win","reg_tie","gold","margin","early","response","tie","reg_alert","short_alert")}
    np.savez_compressed(path/"oof.npz",fold=k,**files,**{"pick_"+name:v for name,v in picks.items()},
          **{"pred_"+name:v for name,v in held.items()},**{"inner_"+name:v for name,v in pairs.items()})
    info = export(d,final,path)
    info.update(plan=sha(path/"plan.json"),oof=sha(path/"oof.npz"),selection=final,
                outer=selected,training_boards=np.unique(d["board"]).tolist(),times=list(TIMES))
    save(path/"model.json",info)
    sample = forecast(d["x"],d["plan"])
    # Interface sanity check only. Never summarize in-sample actions as validation.
    k = int(np.argmax(sample["controller"]>0))
    np.savez_compressed(path/"one_car.npz",x=d["x"][k:k+1],plan=d["plan"][k:k+1],
        controller=sample["controller"][k:k+1],win_delta=sample["win_delta"][k:k+1])
    from strategy_v2.finish294_report import summarize
    summary = summarize(path)
    print("frozen",sha(path/"model.json"),info["selected"])
    print("nested",summary["policies"]["nested"])


if __name__=="__main__":
    if len(sys.argv)!=1:
        raise SystemExit("python -m strategy_v2.finish294_fit")
    with threadpool_limits(1):
        run()
