"""Read-only suggestions on observed common opportunities. No sklearn or pickle at inference."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from strategy_v2 import mini_lane as p, mini_lane_learn as learn
from strategy_v2.mini_lane_score import check,digest,read,ROOT,DEST

HERE=DEST.parent


def sources():
    return {k:digest(ROOT/(k+".py")) for k in
            ("mini_lane","mini_lane_learn","mini_lane_advisor")}


def export(folder):
    import sklearn
    reg=learn.reg
    pairs=reg.load(folder/"matches")
    draws=learn.m.load(folder)
    pack=dict(learn.packets(folder/"matches"))
    excluded={tuple(k) for k in learn.m.combine(pairs,draws)["excluded"]}
    options={k:learn.options(pack[k],k[3]) for k in pairs if k not in excluded}
    fit={k:{a:[learn.m.resolve(r,z) for z in draws[k].values()] for a,r in g.items()}
         for k,g in pairs.items() if k not in excluded and not learn.held(k)}
    model,n=learn.train(fit,options)
    def nodes(est):
        tree=est.tree_
        return [[int(l),int(r),int(f),float(t),float(v)] for l,r,f,t,v in zip(
            tree.children_left,tree.children_right,tree.feature,tree.threshold,tree.value.ravel(),strict=True)]
    data=dict(schema=1,sklearn=sklearn.__version__,seed=learn.SEED,threshold=learn.GAP,
              features=int(model.n_features_in_),train_rows=n,code=sources(),held=digest(folder/"forest.json"),
              trees=[nodes(e) for e in model.estimators_])
    frozen=Forest(data)
    x=np.stack([v for z in options.values() for _,v in z.values()])
    check(np.array_equal(model.predict(x),frozen.predict(x)),"different tree traversal")
    return data


class Forest:
    def __init__(self,data):
        check(data["schema"]==1 and data["threshold"]==learn.GAP and data["seed"]==learn.SEED and
              data["code"]==sources() and len(data["trees"])==128,"unknown forest")
        self.features=data["features"]
        self.trees=data["trees"]
        for tree in self.trees:
            check(tree and len(tree)<=127,"invalid tree")
            for i,(l,r,f,t,v) in enumerate(tree):
                check(np.isfinite([t,v]).all() and -1<=v<=1 and
                      (l==r==-1 and f==-2 or 0<=f<self.features and i<l<r<len(tree)),
                      "invalid node")

    def predict(self,x):
        check(x.ndim==2 and x.shape[1]==self.features and np.isfinite(x).all(),"bad features")
        result=np.zeros(len(x))
        for j,row in enumerate(x.tolist()):
            for tree in self.trees:
                i=0
                while True:
                    left,right,f,t,v=tree[i]
                    if left<0:
                        result[j]+=v
                        break
                    i=left if row[f]<=t else right
        return result/len(self.trees)


def load(folder=HERE):
    data=read(folder/"advisor.json")
    check(data["held"]==digest(folder/"forest.json"),"different held-out archive")
    return Forest(data)


def suggest(model,obs,side):
    """A single snapshot. Caller owns the one-shot clock. No wheel commands or vehicle IO."""
    decline=dict(arm="whole",lane="pass",advantage=None)
    if obs is None:
        return decline
    check(side in (0,1) and type(obs["tick"])==int,"invalid side or time")
    if not 0<=obs["tick"]<p.END or not p.fresh(obs["tick"]):
        return decline
    a,b,c=[np.asarray([obs[k]],dtype=np.float32) for k in ("car","cmd","frame")]
    check((a.shape,b.shape,c.shape)==((1,7),(1,2),(1,32,4)) and
          all(np.isfinite(x).all() for x in (a,b,c)),"invalid packet")
    ok,mask=p.eligible(a,b,c,np.array([side]))
    if not ok[0]:
        return decline
    lanes,n=p.recommend(a[0,0],side,c[0,mask[0]])
    if n<2 or lanes["own"]=="pass":
        return decline
    arm,value=learn.decision(model,learn.options(obs,side))
    return dict(arm=arm,lane=lanes[arm],advantage=round(value,6) if value is not None else None)


def audit(folder=HERE):
    model=load(folder)
    pack=dict(learn.packets(folder/"matches"))
    expected=read(folder/"forest.json")
    used=0
    for d,s,r,seat,arm,value in expected["predictions"]:
        obs=pack[d,s,r,seat]
        pick=suggest(model,obs,seat)
        check((pick["arm"],pick["advantage"])==(arm,value),"held-out suggestion differs")
        used+=int(arm!="whole")
    check(len(expected["predictions"])==expected["test_starts"],"missing cases")
    return expected["test_starts"],used


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path,nargs="?",default=HERE)
    cli.add_argument("--save",action="store_true")
    args=cli.parse_args()
    if args.save:
        data=export(args.folder)
        with (args.folder/"advisor.json").open("x",encoding="utf8",newline="\n") as f:
            json.dump(data,f,separators=(",",":"),allow_nan=False)
            f.write("\n")
    print("held-out starts and suggested overrides",audit(args.folder))
