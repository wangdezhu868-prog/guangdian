"""CPU-only scikit-learn alternative to the two-decision neural endgame policy.

ExtraTrees https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html
Ridge https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.Ridge.html
No Warp imports. No motion, privileged labels, scores or opponent IDs in features.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"/"endplan"
ALT=OUT/"alt"
DOMAINS={"train":(17200000,False),"random":(17210000,True)}
RIVALS="buzzer br3 ppo raid br2 shadow mirror defender".split()
OPTIONS=[["read","probe","raid"],["continue","raid","deliver"]]
CUT=.015
METHODS=("extra","ridge")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def write(p,o):
    with p.open("x",encoding="utf8") as f:
        json.dump(o,f,indent=2,allow_nan=False)
        f.write("\n")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def plan():
    return dict(
        source=digest(Path(__file__)),end_net=digest(ROOT/"end_net.py"),
        end_report=digest(ROOT/"end_report.py"),parent=digest(OUT/"plan.json"),
        designs={k:digest(OUT/k/"design.json") for k in DOMAINS},
        primary="holdout final win rate, ExtraTrees vs training-selected fixed plan",
        secondary="vs read/read; Ridge and ablations descriptive only. No candidate selection on validation or holdout.",
        cohort="Both domains, 80 boards each, 8 opponents and both sides. All 9 leaves valid. Split board % 10: 0..6 train, 7 validation, 8..9 holdout.",
        features="Raw local x or reached child y only. Latest, latest-minus-oldest, mean of four earliest, then all other observable features. No GRU prior.",
        fixed="Joint highest train-only win count. Row-major ties.",
        training="Multioutput regression on action 1 and 2 paired final win differences to action 0. Full cross-fit by (board % 10000) % 3, same splits for both methods. Refit second on training cohort only.",
        extra="128 ExtraTrees, 30 random variables per split, leaf>=32, depth<=9, no bootstrap",
        ridge="Ridge, train-only scaling floor .035, alpha=0.3*training rows, cholesky",
        abstain="Keep action 0 unless predicted advantage strictly above 0.015",
        infer="Second action only at reached node. Final wins only, shared PPO tiebreak, unresolved draw counts as zero wins.",
        interval="Same end_report.strata bootstrap: paired board resampling within domain, 16384 draws with seed 810040. No multiplicity claim.")


def verify(tag):
    seed,dr=DOMAINS[tag]
    p=OUT/tag
    m=read(p/"manifest.json")
    assert all(m[k]==v for k,v in read(p/"design.json").items())
    assert m["sha"]==digest(p/"tree.pt")
    assert (m["first_seed"],m["layouts"],m["dr"])==(seed,80,dr)
    assert m["options"]==OPTIONS and m["pairs"]==[["read",r] for r in RIVALS]
    assert m["times"]==[680,740] and m["shared_localization"]
    for k,v in m["files"].items(): assert digest(ROOT/k)==v,k
    g=OUT/(tag+"_gold")/"ppo.json"
    gm=read(g.with_name("manifest.json"))
    assert m["gold"]==digest(g)
    assert (gm["first_seed"],gm["layouts"],gm["dr"])==(seed,80,dr)
    assert gm["golden"] and gm["models"]==["ppo"] and gm["opponents"]==RIVALS
    assert gm["gold_offset"]==800000 and gm["shared_localization"]
    for weights in [m["sha256"],gm["sha256"]]:
        for k,v in weights.items(): assert digest(ROOT.parent/k)==v,k
    d={k:v.numpy() for k,v in torch.load(p/"tree.pt",map_location="cpu",weights_only=True).items()}
    n=80*2*len(RIVALS)
    assert np.array_equal(d["board"],seed+np.arange(n)//2%80)
    assert np.array_equal(d["side"],np.arange(n)%2)
    assert d["x"].shape==(n,429) and d["y"].shape==(n,3,429)
    assert np.isfinite(d["x"]).all() and np.isfinite(d["y"]).all()
    assert (d["x"][:,418:421]==0).all() and (d["y"][:,:,418:421]==np.eye(3)).all()
    assert (d["a"][...,0]==np.arange(3)[None,:,None]).all()
    assert (d["b"][...,0]==np.arange(3)).all()
    assert (d["rival_a"]==d["rival_a"][:,:,:1]).all()
    rng=np.random.default_rng(seed+330)
    def order(): return np.argsort(rng.random((3,n)),axis=0)
    assert np.array_equal(d["order"],np.concatenate([v*3+order() for v in order()]).T)
    pt=d["points"][...,0]
    seen=pt>=0
    assert seen.sum()==m["valid"] and (d["health"][...,0][seen]==0).all()
    gold=read(g)
    side=d["side"][:,None,None]
    margin=d["score"][...,0]-d["score"][...,1]
    reg=np.where(margin==0,-1,np.where(margin>0,side,1-side))
    assert np.array_equal(reg[seen],d["regular"][...,0][seen])
    assert not (seen&(reg<0)&~np.asarray(gold["valid"],bool)[:,None,None]).any()
    final=np.where(reg<0,np.asarray(gold["winner"])[:,None,None],reg)
    assert (pt[seen]==np.where(final<0,.5,final==side)[seen]).all()
    return dict(board=d["board"],x=d["x"],y=d["y"],points=pt,regular=reg,
                risk=d["risk"].any(-1),side=d["side"],ok=seen.all((1,2)))


def features(x):
    h=x[...,:256].reshape(*x.shape[:-1],8,32)
    return np.concatenate((h[...,-1,:],h[...,-1,:]-h[...,0,:],
                           h[...,:4,:].mean(-2),x[...,256:]),axis=-1)


def learn(kind,x,w,seed):
    x=x.reshape(-1,x.shape[-1]).astype(np.float64)
    w=w.reshape(-1,3).astype(np.float64)
    assert len(x)==len(w) and len(x)>0
    target=w[:,1:]-w[:,:1]
    if kind=="extra":
        reg=ExtraTreesRegressor(n_estimators=128,max_features=30,min_samples_leaf=32,
                                max_depth=9,n_jobs=1,random_state=seed,bootstrap=False)
        mu=0.
        scale=1.
    else:
        assert kind=="ridge"
        mu=x.mean(0)
        scale=x.std(0).clip(min=.035)
        reg=Ridge(alpha=.3*len(x),solver="cholesky")
    reg.fit((x-mu)/scale,target)
    def pred(v):
        a=v.reshape(-1,v.shape[-1]).astype(np.float64)
        return reg.predict((a-mu)/scale).reshape(*v.shape[:-1],2)
    return pred


def choose(adv):
    return np.where(adv.max(-1)>CUT,1+adv.argmax(-1),0)


def fit(kind,x,y,board,w):
    # Inputs have been sliced to complete TRAIN histories before entry.
    assert (board%10<7).all()
    fold=board%10000%3
    oof=np.full((len(w),3),-1,dtype=np.int64)
    for f in range(3):
        val=fold==f
        assert val.any() and not np.intersect1d(board[~val],board[val]).size
        second=learn(kind,y[~val],w[~val],801308+f*72)
        oof[val]=choose(second(y[val]))
    assert np.isin(oof,[0,1,2]).all()
    targets=np.take_along_axis(w,oof[...,None],axis=-1)[...,0]
    return learn(kind,x,targets,219184),learn(kind,y,w,78129),oof


def predict(kind,d):
    board=d["board"]
    x=features(d["x"])
    y=features(d["y"])
    train=(board%10<7)&d["ok"]
    first,second,inner=fit(kind,x[train],y[train],board[train],d["points"][train]==1)
    adv1=first(x)
    a=choose(adv1)
    adv2=second(y)
    children=choose(adv2)
    i=np.arange(len(a))
    b=children[i,a]
    # Check that evaluating only the child actually reached is equivalent.
    assert np.array_equal(choose(second(y[i,a])),b)
    oof=np.full((len(a),3),-1,dtype=np.int64)
    oof[train]=inner
    return dict(first=a,second=children,actual=b,adv1=adv1,adv2=adv2,oof=oof)


def measure(d,cohort,plans):
    keep=d["ok"]&cohort
    excluded=int((cohort&~d["ok"]).sum())
    i=np.flatnonzero(keep)
    board=d["board"][keep]
    mask=np.ones(len(i),bool)
    out={}
    win={}
    for key,(a,b) in plans.items():
        idx=(i,a[keep],b[keep])
        win[key]=(d["points"][idx]==1).astype(int)
        out[key]=dict(wins=int(win[key].sum()),rate=float(win[key].mean()),
                      regular_wins=int((d["regular"][idx]==d["side"][keep]).sum()),
                      gold=int((d["regular"][idx]<0).sum()),
                      risk=int(d["risk"][idx].sum()),
                      choices=np.bincount(a[keep]*3+b[keep],minlength=9).reshape(3,3).tolist())
    for key in plans:
        for ref in ("read","fixed"):
            delta=win[key]-win[ref]
            stats=strata(board,delta,mask)
            stats.update(gained=int((delta>0).sum()),lost=int((delta<0).sum()),
                    all_case_worst_best_pp=[100.*(stats["net"]+s*excluded)/(len(i)+excluded) for s in [-1,1]])
            out[key]["vs_"+ref]=stats
    return dict(n=len(i),layouts=len(np.unique(board)),excluded=excluded,plans=out)


def run(dst):
    trees=[verify(tag) for tag in DOMAINS]
    d={k:np.concatenate([t[k] for t in trees]) for k in trees[0]}
    board=d["board"]
    train=(board%10<7)&d["ok"]
    counts=(d["points"][train]==1).sum(0)
    fixed=list(map(int,np.unravel_index(counts.argmax(),(3,3))))
    fill=lambda v:np.full(len(board),v,dtype=int)
    plans=dict(read=(fill(0),fill(0)),fixed=tuple(map(fill,fixed)))
    records=dict(board=board,ok=d["ok"],side=d["side"],fold=board%10000%3)
    for kind in METHODS:
        pred=predict(kind,d)
        records.update({kind+"_"+k:v for k,v in pred.items()})
        plans[kind]=(pred["first"],pred["actual"])
        plans[kind+"_first_only"]=(pred["first"],fill(0))
        plans[kind+"_second_only"]=(fill(0),pred["second"][:,0])
        print("fitted",kind,flush=True)
    # All training, action selection and hyperparameters are final before evaluation.
    report=dict(plan=digest(ALT/"plan.json"),trees={k:digest(OUT/k/"tree.pt") for k in DOMAINS},
                versions=dict(torch=torch.__version__,python=sys.version.split()[0],
                              sklearn=sklearn.__version__,numpy=np.__version__),
                fixed=fixed,options=OPTIONS,train_leaf_wins=counts.tolist(),
                folds=[dict(layouts=len(np.unique(board[train&(records["fold"]==f)])),
                            histories=int((train&(records["fold"]==f)).sum())) for f in range(3)])
    for k,mask in dict(train=board%10<7,validation=board%10==7,holdout=board%10>=8).items():
        report[k]=measure(d,mask,plans)
    for tag,(seed,_) in DOMAINS.items():
        report["holdout_"+tag]=measure(d,(board//10000==seed//10000)&(board%10>=8),plans)
    for k in ["read","fixed",*METHODS]:
        print(k,report["holdout"]["plans"][k])
    dst.mkdir(parents=True,exist_ok=True)
    with (dst/"decisions.npz").open("xb") as f:
        np.savez_compressed(f,**records)
    report["decisions"]=digest(dst/"decisions.npz")
    write(dst/"report.json",report)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task",choices=["freeze","fit"])
    cli.add_argument("--out",type=Path,default=ALT)
    a=cli.parse_args()
    if a.task=="freeze":
        ALT.mkdir(exist_ok=True)
        write(ALT/"plan.json",plan())
    else:
        assert read(ALT/"plan.json")==plan()
        import numpy as np
        import torch
        import sklearn
        from sklearn.ensemble import ExtraTreesRegressor
        from sklearn.linear_model import Ridge
        from strategy_v2.end_report import strata
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        run(a.out)
