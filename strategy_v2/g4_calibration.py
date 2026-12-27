"""Secondary, privileged sensitivity analysis only. Never query simulator parameters in live play.

Fit one sklearn CART regression split on dev+confirm DR board means. Lock it before
extra DR results exist. The primary confirm+extra study is unchanged by this probe.
"""
import argparse
from pathlib import Path

import numpy as np
from strategy_v2.g4_report import ROOT,OUT,load,save,digest,domain
from strategy_v2.g3_report import compare


LOCK=OUT/"bench_lock.json"
COLS=["max_speed_m_s","lateral_scale","drive_scale"]


def observations(stage):
    f=OUT/stage
    m=load(f/"manifest.json")
    d=load(f/"dr.json")
    keep,points,risk,_,_,_=domain(f,"dr")
    x=np.array(d["dr_params"],dtype=np.float32)[:,1:4]
    a=m["arms"].index("progress")
    win=(points[[0,a]]==1).astype(float)
    full=keep.all(0)
    return x[full],win[:,:,full],risk[[0,a]][:,:,full].any(-1).astype(float)


def freeze():
    import sklearn
    from sklearn.tree import DecisionTreeRegressor
    if (OUT/"extra"/"dr.json").exists() and not LOCK.exists():
        raise ValueError("Freeze before the last DR results are available")
    fit=[observations(stage) for stage in ("dev","confirm")]
    x=np.concatenate([d[0] for d in fit],0)
    p=np.concatenate([d[1] for d in fit],2)
    gain=(p[1]-p[0]).mean((0,2))
    tree=DecisionTreeRegressor(max_depth=1,min_samples_leaf=15,criterion="squared_error",random_state=17)
    tree.fit(x,gain)
    leaves=tree.tree_
    if leaves.node_count!=3:
        raise ValueError("No split")
    j=int(leaves.feature[0])
    ref=[OUT/stage/k for stage in ("dev","confirm") for k in ("dr.json","manifest.json")]
    ref.extend((Path(__file__).resolve(),ROOT/"g4_report.py",ROOT/"g3_report.py",OUT/"selection.json"))
    meta=dict(design="Supplementary only. dev and confirm DR fit. Unseen extra DR only. One calibrated CART split on known simulation parameters; positive leaf means progress, else PPO. Paired pure wins vs PPO and progress, risk secondary. No retraining.",
              sklearn=sklearn.__version__,variables=COLS,used=j,feature=COLS[j],
              threshold=float(leaves.threshold[0]),layouts=len(x),leaves=[
                dict(condition=c,n=int(leaves.n_node_samples[i]),gain=float(leaves.value[i,0,0]),
                     arm="progress" if leaves.value[i,0,0]>0 else "ppo") for i,c in enumerate(("le","gt"),1)],
              inputs={str(f.relative_to(ROOT)):digest(f) for f in ref})
    save(LOCK,meta)
    print(meta)


def test():
    m=load(LOCK)
    for path,h in m["inputs"].items():
        if digest(ROOT/path)!=h:
            raise ValueError("Changed "+path)
    x,w,r=observations("extra")
    right=x[:,m["used"]].astype(float)>m["threshold"]
    use=np.array([m["leaves"][int(i)]["arm"]=="progress" for i in right])
    k=np.ones((1,w.shape[1],len(x)),bool)
    selected=np.where(use[None,:,None],w[1],w[0])
    risk=np.where(use[None,:,None],r[1],r[0])
    result=dict(test_layouts=len(x),n=int(selected.size),progress_layouts=int(use.sum()),
                wins=int(selected.sum()),risky_games=int(risk.sum()),
                lock_sha256=digest(LOCK),data_sha256=digest(OUT/"extra"/"dr.json"),
                groups=[])
    for i,b in enumerate(("ppo","progress")):
        result["vs_"+b]=dict(baseline_wins=int(w[i].sum()),baseline_risky_games=int(r[i].sum()),
                wins=compare("wins",w[i:i+1],selected[None],k),
                risky=compare("risky",r[i:i+1],risk[None],k))
        cond=(right==i)
        result["groups"].append(dict(layouts=int(cond.sum()),ppo=int(w[0,:,cond].sum()),
                                      progress=int(w[1,:,cond].sum())))
    save(OUT/"bench_test.json",result)
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["freeze","test"])
    freeze() if p.parse_args().phase=="freeze" else test()
