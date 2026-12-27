"""Learn when to override from all simulated outcomes. Third board block stays out of training."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np
from strategy_v2 import mini_lane as p, mini_lane_match as m, mini_lane_score as reg
from strategy_v2.mini_lane_score import check,read

CANDIDATES=("own","center","strip","signed")
GAP=.05
SEED=6931


def packets(folder):
    for d,s in p.batches():
        obs=read(folder/f"{d}_{s}.json")["observations"]
        for k,o in zip(p.keys(s),obs,strict=True):
            yield (d,*k),o


def held(k):
    return k[1]-p.START[k[0]]>=2*p.SIZE


def options(obs,side):
    """Features may depend only on the same packet that triggered the experiment."""
    if obs is None:
        return {}
    a,b,c=[np.array([obs[key]],np.float32) for key in ("car","cmd","frame")]
    ok,mask=p.eligible(a,b,c,np.array([side]))
    check(ok[0],"invalid training observation")
    hits=c[0,mask[0]]
    x,y,u,v,vx,vy,_=map(float,a[0])
    lanes,n=p.recommend(x,side,hits)
    sign=1-2*side
    base=[obs["tick"],1500+(x-1500)*sign,y-1000,(x-u)*sign,v-y,vx*sign,vy,
          -sign*b[0,0],b[0,1],len(hits),n]
    depth=(x-hits[:,0])*sign
    w=hits[:,1]
    own=hits[:,2]==side
    worth=np.maximum(0.,hits[:,3])
    result={}
    for name in CANDIDATES:
        s=lanes[name]
        if s=="pass" or s in {k for k,_ in result.values()}:
            continue
        line=p.lane_y(int(s))
        band=np.abs(w-line)<180.
        goal=(w>733.5)&(w<1266.5)
        features=base+[line-1000.,abs(line-y),abs(line-v),abs(line-1000.),abs(line-y)<34.,
                depth.min(),depth.mean(),np.sum(worth[own]),np.sum(band),np.sum(band&own),
                np.sum(worth[band&own]),np.sum(worth[band&own&goal]),np.sum(worth[band&~own]),
                np.sum([lanes[j]==s for j in CANDIDATES])]
        result[name]=(s,np.asarray(features,np.float32))
    return result


def decision(model,opts):
    if not opts:
        return "whole",None
    x=np.stack([vec for _,vec in opts.values()])
    scores=model.predict(x).reshape(-1)
    check(np.isfinite(scores).all() and len(scores)==len(x),"invalid model output")
    i=int(np.argmax(scores))
    return (list(opts)[i] if scores[i]>GAP else "whole"),float(scores[i])


def train(rows,features):
    x=[]
    y=[]
    for k,values in rows.items():
        check(not held(k),"training leakage")
        for arm,(_,vec) in features[k].items():
            x.append(vec)
            y.append(np.mean([r["win"]-s["win"] for r,s in zip(values[arm],values["whole"],strict=True)]))
    from sklearn.ensemble import RandomForestRegressor
    model=RandomForestRegressor(n_estimators=128,max_depth=6,min_samples_split=24,
                                max_features="sqrt",random_state=SEED,n_jobs=1)
    model.fit(np.stack(x),np.array(y,np.float32))
    return model,len(x)


def study(pairs,draws,pack):
    joined=m.combine(pairs,draws)
    excluded={tuple(k) for k in joined["excluded"]}
    def outcomes(k):
        return {arm:[m.resolve(pairs[k][arm],g) for g in draws[k].values()]
                for arm in ("whole",*CANDIDATES)}
    fit={k:outcomes(k) for k in pairs if k not in excluded and not held(k)}
    keys=[k for k in pairs if k not in excluded and held(k)]
    check(not {k[:2] for k in fit}&{k[:2] for k in keys},"shared training board")
    features={k:options(pack[k],k[3]) for k in pairs if k not in excluded}
    for k,z in features.items():
        check(all(pairs[k][arm]["lane"]==s for arm,(s,_) in z.items()),"unobserved action")
    model,n=train(fit,features)
    choices={k:decision(model,features[k]) for k in keys}
    test={k:outcomes(k) for k in keys}
    baseline=[v["whole"] for v in test.values()]
    learned=[test[k][choices[k][0]] for k in keys]
    summary={a:m.paired(keys,[test[k][a] for k in keys],baseline) for a in CANDIDATES}
    summary["forest"]=m.paired(keys,learned,baseline)
    return dict(seed=SEED,threshold=GAP,train_starts=len(fit),train_rows=n,test_starts=len(keys),
                test_boards=len({k[:2] for k in keys}),eligible=sum(bool(features[k]) for k in keys),
                choices=dict(Counter(c for c,_ in choices.values())),compare=summary,
                predictions=[[*k,c,round(v,6) if v is not None else None] for k,(c,v) in choices.items()])


def report(root):
    matches=root/"matches"
    return study(reg.load(matches),m.load(root),dict(packets(matches)))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,nargs="?",default=reg.DEST.parent)
    cli.add_argument("--save",action="store_true")
    args=cli.parse_args()
    result=report(args.root)
    file=args.root/"forest.json"
    if args.save:
        with file.open("x",encoding="utf8",newline="\n") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    check(read(file)==result,"forest replay differs")
    print(result["train_rows"],"training examples,",result["test_starts"],"held out,",result["choices"])
    print(result["compare"]["forest"])
