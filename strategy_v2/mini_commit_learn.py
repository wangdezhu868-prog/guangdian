"""Choose a protected interruption rule once, at the first actionable network call.

Training and evaluation have a matched outcome for every eligible action. Never
condition on a later trigger of an alternative strategy or an opponent label.
"""
from collections import Counter
import csv
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
from unittest.mock import patch
import numpy as np
from strategy_v2 import mini_commit as c,mini_commit_score as audit
from strategy_v2.mini_race_fit import infer


TRAIN=c.ROOT/"results/mini_commit"
SEEDS={"fixed":83100000,"noise":83200000}
ACTIONS=("lag","now","twice","third","save","lost")
INPUTS=("time_s","elapsed_s","to_expiry_s","returning","phase","push_phase","viable","seen",
        "old_l1_mm","new_l1_mm","saving_mm")


@contextmanager
def unseen():
    with patch.object(c,"SEEDS",SEEDS):
        yield


def features(e):
    if "now" not in e["allowed"] or e["pushing"]:
        raise ValueError("need first pre-push decision opportunity")
    return np.asarray([e["now"],e["now"]-e["birth"],e["expiry"]-e["now"],int(e["current"]==0),
            e["phase"],e["pp"],e["incumbent"],e["seen"],e["remaining"],e["replacement"],
            e["remaining"]-e["replacement"]],np.float32)


def samples(root):
    meta=audit.protocol(root)
    keys,groups,ticks,x=[],[],[],[]
    for d,b,layout in c.batches():
        file=audit.verify_file(root,meta,f"{d}_{b}.csv")
        stream={k:[] for k in layout}
        with audit.verify_file(root,meta,f"{d}_{b}_events.csv").open(encoding="utf8",newline="") as f:
            for row in csv.DictReader(f):
                stream[int(row["seed"]),row["role"],int(row["side"])].append(row)
        rows=audit.load_batch(file,d,layout,c.ARMS)
        for k,g,pr in zip(layout,rows,c.schedule(layout)[:len(layout)],strict=True):
            if not all(z["valid"] for z in g.values()):
                raise ValueError("incomplete potential outcomes")
            trace=audit.decode(stream[k],g["lag"])
            audit.validate(g,trace,pr)
            first=next((e for e in trace if "now" in e["allowed"]),None)
            t=first["tick"] if first else -1
            for a in ACTIONS:
                if g[a]["first"]>=0 and (t<0 or g[a]["first"]<t):
                    raise ValueError("prior action could affect features")
            keys.append((d,*k))
            groups.append(g)
            ticks.append(t)
            x.append(features(first) if first else np.zeros(len(INPUTS),np.float32))
    if len(set(keys))!=len(keys) or len(keys)!=960:
        raise ValueError("unexpected boards")
    return keys,groups,np.array(ticks),np.stack(x)


def estimate(models,x):
    if x.ndim!=2 or x.shape[1]!=len(INPUTS) or not np.isfinite(x).all():
        raise ValueError("invalid gate inputs")
    q=np.column_stack([np.zeros(len(x))]+[infer(x,models[a]) for a in ACTIONS[1:]])
    return np.argmax(q,axis=1),q


def build(x,y):
    from sklearn.ensemble import ExtraTreesRegressor
    models={}
    for i,a in enumerate(ACTIONS[1:],1):
        clf=ExtraTreesRegressor(n_estimators=96,max_depth=6,min_samples_leaf=12,
                                max_features=.5,n_jobs=1,random_state=78121)
        clf.fit(x,y[:,i])
        trees=[]
        for item in clf.estimators_:
            t=item.tree_
            trees.append([v.tolist() for v in (t.children_left,t.children_right,t.feature,
                                               t.threshold,t.value[:,0,0])])
        np.testing.assert_allclose(infer(x,trees),clf.predict(x),rtol=0,atol=1.e-14)
        models[a]=trees
    return models


def score(keys,rows,picks):
    games=[dict(lag=g["lag"],selector=g[ACTIONS[int(v)]]) for g,v in zip(rows,picks,strict=True)]
    def paired(fn):
        rc=[{k:dict(won=int(fn(z))) for k,z in r.items()} for r in games]
        return audit.compare(keys,rc,"selector","lag")
    summary=audit.summary(games,("lag","selector"))
    for a in ("lag","selector"):
        group=[g[a] for g in games]
        summary[a].update(interrupted=sum(z["forced"]>0 for z in group),
                 wire=sum(z["wire"]>=0 for z in group),turns=sum(z["turns"] for z in group),
                 clean=sum(z["won"] and not z["alerts"] for z in group),
                 risk=sum(z["risk_ticks"]>0 for z in group),press=sum(z["press_peak"]>=120 for z in group))
    splits={}
    for col in (0,2):
        for v in sorted({k[col] for k in keys}):
            part=[g for k,g in zip(keys,games) if k[col]==v]
            splits[v]=[len(part),sum(g["lag"]["won"] for g in part),sum(g["selector"]["won"] for g in part)]
    return dict(summary=summary,split=splits,paired=paired(lambda z:z["won"]),
                clean=paired(lambda z:z["won"] and not z["alerts"]),
                risk=paired(lambda z:z["risk_ticks"]>0),press=paired(lambda z:z["press_peak"]>=120))


def design():
    return dict(primary="selector_vs_lag",target="won",inputs=list(INPUTS),actions=list(ACTIONS),
                 training=c.digest(TRAIN/"finished.json"),training_score=c.digest(TRAIN/"score.json"),
                 seeds=SEEDS,source=c.digest(Path(__file__)),audit=c.digest(c.ROOT/"mini_commit_score.py"),
                 engine=c.digest(c.ROOT/"mini_commit.py"),inference=c.digest(c.ROOT/"mini_race_fit.py"))


def write(path,data):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,allow_nan=False,separators=(",",":"))
        f.write("\n")


def train(dest):
    import sklearn
    from sklearn.model_selection import GroupKFold
    if dest.exists():
        raise ValueError("choose unused experiment directory")
    keys,rows,ticks,x=samples(TRAIN)
    y=np.asarray([[g[a]["won"]-g["lag"]["won"] for a in ACTIONS] for g in rows])
    mask=ticks>=0
    boards=np.asarray([k[1] for k in keys])
    picks=np.full(len(x),-1,dtype=int)
    for train,test in GroupKFold(n_splits=5).split(x,groups=boards):
        if set(boards[train])&set(boards[test]):
            raise ValueError("leaking board")
        tr=train[mask[train]]
        picks[test]=estimate(build(x[tr],y[tr]),x[test])[0]
    if (picks<0).any():
        raise ValueError("incomplete grouped predictions")
    picks[~mask]=0
    model=build(x[mask],y[mask])
    cv=score(keys,rows,picks)
    dest.mkdir(parents=True)
    write(dest/"forest.json",model)
    write(dest/"design.json",dict(design=design(),sklearn=sklearn.__version__,n=int(mask.sum()),
          forest=c.digest(dest/"forest.json"),validation=cv))
    print("grouped CV",int(mask.sum()),cv["paired"])


def check(dest):
    lock=c.read(dest/"design.json")
    if (lock["design"]!=design() or lock["forest"]!=c.digest(dest/"forest.json")
            or any(c.digest(c.ROOT.parent/p)!=h for p,h in c.read(TRAIN/"protocol.json")["sha256"].items()
                   if p.startswith("strategy_v2/mini_commit"))):
        raise ValueError("model, protocol or source mismatch")
    return c.read(dest/"forest.json")


def evaluate(dest):
    model=check(dest)
    with unseen():
        root=dest/"matches"
        old=c.read(TRAIN/"protocol.json")
        new=audit.protocol(root)
        for k in ("engine","planes","reference","device","dr_seed","arms","sha256"):
            if old[k]!=new[k]:
                raise ValueError("changed environment")
        if audit.scores(root)!=c.read(root/"score.json"):
            raise ValueError("changed arm scores")
        keys,rows,ticks,x=samples(root)
    picks,q=estimate(model,x)
    picks[ticks<0]=0
    data=score(keys,rows,picks)
    data.update(opportunities=int((ticks>=0).sum()),choices=dict(Counter(ACTIONS[i] for i in picks[ticks>=0])),
                forest=c.digest(dest/"forest.json"),matches=c.digest(root/"finished.json"))
    log=[dict(key=list(key),tick=int(t),choice=ACTIONS[i],gains=values.tolist())
         for key,t,i,values in zip(keys,ticks,picks,q,strict=True) if t>=0]
    return dict(result=data,decisions=log)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("mode",choices=("train","run","resume","save","check"))
    args=p.parse_args()
    dest=args.directory
    if args.mode=="train":
        train(dest)
    elif args.mode in ("run","resume"):
        check(dest)
        with unseen():
            c.main(dest/"matches",args.mode=="resume",True)
    else:
        out=dest/"matches"/"score.json"
        if args.mode=="save":
            with unseen():
                write(out,audit.scores(out.parent))
        result=evaluate(dest)
        if args.mode=="save":
            write(dest/"selection.json",result)
        elif c.read(dest/"selection.json")!=result:
            raise ValueError("not reproduced")
        print(result["result"])
