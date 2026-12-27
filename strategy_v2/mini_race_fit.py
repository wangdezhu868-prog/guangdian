"""Paired policy selection. Inspired by DFP and the existing early294 ExtraTrees fit.
Training only requires sklearn. The numeric export is evaluated without pickling.
"""
from pathlib import Path
import argparse
import csv
import json

import numpy as np

from strategy_v2.mini_race_gpu import batches, digest, read, CUT, HORIZON, PLAN

TASKS=("opening","history","gain")


def load_batch(file,domain,layout,arms):
    with file.open("r",encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    groups=[{} for _ in layout]
    for i,(r,(s,role,side)) in enumerate(zip(rows,layout*len(arms),strict=True)):
        name=arms[i//len(layout)]
        if (r.pop("domain"),int(r.pop("seed")),r.pop("role"),int(r.pop("side")),r.pop("arm"))!=(
                domain,s,role,side,name):
            raise ValueError("trial order")
        t=float(r.pop("seconds"))
        z={k:int(v) for k,v in r.items()}
        if (z["valid"]!=int(z["health"]==0) or z["winner"] not in (-1,0,1) or
                (not z["valid"] and z["winner"]!=-1) or z["alerts"]<0 or not np.isfinite(t)
                or any(z[k] not in (0,1) for k in ("confirmed","active"))
                or any(not -1<=z[k]<400 for k in ("push","opponent"))):
            raise ValueError("invalid outcome")
        groups[i%len(layout)][name]=dict(z,seconds=t,won=int(z["winner"]==side))
    for g in groups:
        if g.get("repeat",g["lag"])!=g["lag"]:
            raise ValueError("inconsistent replica")
        for k in ("active","confirmed","push","opponent"):
            a,b=g["lag"][k],g["late"][k]
            if k in ("push","opponent"):
                a,b=(x if 0<=x<=CUT else -1 for x in (a,b))
            if a!=b:
                raise ValueError("inconsistent prefix")
    return groups


def load_data(root,part):
    path=root/part
    meta=read(path/"metadata.json")
    check=read(root/"check/metadata.json")
    if (meta["part"]!=part or meta["protocol"]!=check["protocol"] or check["reproduced"]!=192 or
            meta["protocol"]["plans"]!=json.loads(json.dumps(PLAN)) or
            (meta["protocol"]["cut"],meta["protocol"]["horizon"])!=(CUT,HORIZON)):
        raise ValueError("protocol mismatch")
    keys,rows,history=[],[],[]
    for domain,seed,layout,arms in batches(part):
        for ext in ("csv","npz"):
            file=path/f"{domain}_{seed}.{ext}"
            if meta["files"][file.name]!=digest(file):
                raise ValueError("bad hash "+file.name)
        with np.load(file,allow_pickle=False) as pack:
            x=pack["obs"]
        if x.shape!=(len(layout),5,122) or not np.isfinite(x).all() or x.dtype!=np.float32:
            raise ValueError("invalid observations")
        keys.extend((domain,*k) for k in layout)
        rows.extend(load_batch(file.with_suffix(".csv"),domain,layout,arms))
        history.append(x)
    return keys,rows,np.concatenate(history,axis=0)


def label(g):
    base=g["lag"]
    a,b=base["push"],base["opponent"]
    return int(b>=0 and (a<0 or b<a)),g["late"]["won"]-base["won"]


def matrix(x,task):
    if x.ndim!=3 or x.shape[1:]!=(5,122) or not np.isfinite(x).all() or task not in TASKS:
        raise ValueError("expected finite 5x122 prefixes")
    return np.asarray(x[:,0] if task=="opening" else x.reshape(len(x),610),np.float32)


def infer(x,trees):
    if not trees:
        raise ValueError("missing model")
    out=np.zeros(len(x))
    idx=np.arange(len(x))
    for tree in trees:
        left,right,feature,threshold,value=map(np.asarray,tree)
        node=np.zeros(len(x),dtype=int)
        for _ in range(6):
            f=feature[node]
            child=np.where(x[idx,np.maximum(f,0)].astype(float)<=threshold[node],left[node],right[node])
            node=np.where(f<0,node,child)
        if (feature[node]>=0).any():
            raise ValueError("invalid depth")
        out+=value[node]
    return out/len(trees)


def fit(root):
    import sklearn
    from sklearn.ensemble import ExtraTreesRegressor
    keys,rows,x=load_data(root,"fit")
    valid=[i for i,g in enumerate(rows) if g["lag"]["active"] and all(z["valid"] for z in g.values())]
    y=np.asarray([label(rows[i]) for i in valid])
    out=dict(training=digest(root/"fit/metadata.json"),source=digest(Path(__file__)),
             sklearn=sklearn.__version__,n=len(y),starts=len(keys),rate=y[:,0].mean().item(),
             mean_gain=y[:,1].mean().item(),thresholds={"history":.5,"opening":.5,"gain":0.},models={})
    for task in TASKS:
        a=matrix(x[valid],task)
        model=ExtraTreesRegressor(n_estimators=96,max_depth=6,min_samples_leaf=12,max_features=.5,
                                  n_jobs=1,random_state=78121)
        model.fit(a,y[:,int(task=="gain")])
        trees=[]
        for estimator in model.estimators_:
            t=estimator.tree_
            trees.append([v.tolist() for v in (t.children_left,t.children_right,t.feature,t.threshold,
                                               t.value[:,0,0])])
        np.testing.assert_array_equal(infer(a,trees),model.predict(a))
        out["models"][task]=trees
    with (root/"decision.json").open("x",encoding="utf8",newline="\n") as f:
        json.dump(out,f,separators=(",",":"),allow_nan=False)
        f.write("\n")
    print({k:v for k,v in out.items() if k!="models"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    fit(p.parse_args().root)
