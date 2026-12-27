"""Pure NumPy recount of the frozen first-push experiment, by paired board."""
import argparse
from pathlib import Path
import json

import numpy as np

from strategy_v2 import mini_race_fit as ml
from strategy_v2.mini_race_fit import label, matrix, infer, load_data, TASKS, digest, read
from strategy_v2.mini_race_gpu import ROLES
from strategy_v2.mini_league_score import delta

ARMS=("original","pair","lag","late","alternate",*TASKS)
COMPARE=(("pair","original"),("lag","pair"),("alternate","lag"),
         ("late","lag"),("gain","lag"),("history","lag"),("opening","lag"))


def compare(keys,rows,a,b):
    # Independent layout seeds by domain. Keep all roles, sides and both arms together.
    rng=np.random.default_rng(844031)
    samples=np.zeros((16384,2),np.int32)
    for domain in ("fixed","noise"):
        board={}
        for (d,s,_,_),r in zip(keys,rows,strict=True):
            if d!=domain:
                continue
            z=board.setdefault(s,[0,0])
            z[0]+=r[a]["won"]-r[b]["won"]
            z[1]+=1
        if board:
            x=np.asarray(list(board.values()),np.int32)
            ids=rng.integers(0,len(x),(len(samples),len(x)))
            samples+=x[ids].sum(1,dtype=np.int32)
    lohi=np.quantile(100*samples[:,0]/samples[:,1],[.025,.975])
    return dict(**delta(rows,a,b),interval95_pp=lohi.round(3).tolist())


def perf(y,p):
    pos=p[y==1,None]
    neg=p[y==0][None,:]
    auc=None
    if pos.size and neg.size:
        auc=float(((pos>neg)+.5*(pos==neg)).mean())
    return dict(accuracy=round(float(((p>.5)==y).mean()),5),
                brier=round(float(((p-y)**2).mean()),5),
                auc=round(auc,5) if auc is not None else None)


def numbers(rows):
    stats={"n":len(rows)}
    for arm in ARMS:
        a=[r[arm] for r in rows]
        stats[arm]=dict(wins=sum(v["won"] for v in a),draws=sum(v["winner"]==-1 for v in a),
                        alerts=sum(v["alerts"]>0 for v in a),confirmed=sum(v["confirmed"] for v in a))
    return stats


def decide(g,p,threshold):
    # Inactive matches get the unchanged result. No post-cut game variable enters this choice.
    return "late" if g["lag"]["active"] and p>threshold else "lag"


def score(root):
    model=read(root/"decision.json")
    if (digest(root/"decision.json")!=read(root/"test/metadata.json")["model"] or
            model["training"]!=digest(root/"fit/metadata.json") or model["source"]!=digest(Path(ml.__file__))):
        raise ValueError("model/training mismatch")
    train,fit,_=load_data(root,"fit")
    keys,rows,x=load_data(root,"test")
    if set(k[1] for k in keys)&set(k[1] for k in train):
        raise ValueError("shared boards")
    predictions={task:infer(matrix(x,task),model["models"][task]) for task in TASKS}
    chosen={task:[] for task in TASKS}
    for i,g in enumerate(rows):
        for task in TASKS:
            arm=decide(g,predictions[task][i],model["thresholds"][task])
            chosen[task].append(arm=="late")
            g[task]=g[arm]
    idx=[i for i,g in enumerate(rows) if all(v["valid"] for v in g.values())]
    valid=[rows[i] for i in idx]
    live=[i for i in idx if rows[i]["lag"]["active"]]
    if not live:
        raise ValueError("empty evaluation")
    y,gain=np.asarray([label(rows[i]) for i in live]).T
    metrics={"constant":perf(y,np.full(len(y),model["rate"]))}
    for task in ("opening","history"):
        metrics[task]=perf(y,predictions[task][live])
    metrics["gain_mse"]=round(float(((predictions["gain"][live]-gain)**2).mean()),6)
    metrics["constant_gain_mse"]=round(float(((model["mean_gain"]-gain)**2).mean()),6)
    train_ok=[g for g in fit if g["lag"]["active"] and all(z["valid"] for z in g.values())]
    if len(train_ok)!=model["n"]:
        raise ValueError("fit count")
    result=dict(train_n=len(train_ok),train_confirmed=sum(g["lag"]["confirmed"] for g in train_ok),
                train_delta=delta(train_ok,"late","lag"),raw=len(rows),invalid=len(rows)-len(valid),
                active=len(live),rival_first=int(y.sum()),metrics=metrics,joint=numbers(valid),
                switched={a:sum(v[i] for i in idx) for a,v in chosen.items()},
                by_role={r:numbers([rows[i] for i in idx if keys[i][2]==r]) for r in ROLES},
                by_domain={d:numbers([rows[i] for i in idx if keys[i][0]==d]) for d in ("fixed","noise")},
                unseen=numbers([rows[i] for i in idx if keys[i][2] in ("br2","br3")]))
    result["paired"]={a+"_vs_"+b:compare([keys[i] for i in idx],valid,a,b) for a,b in COMPARE}
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    result=score(args.root)
    data=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.save:
        with (args.root/"score.json").open("x",encoding="utf8",newline="\n") as f:
            f.write(data)
    elif (args.root/"score.json").exists() and result!=read(args.root/"score.json"):
        raise ValueError("stored score changed")
    print(data)
