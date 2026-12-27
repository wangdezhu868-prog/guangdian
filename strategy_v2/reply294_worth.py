"""Offline value sensitivity to the worth of a regulation draw. See reply294_use.md."""
from pathlib import Path
import os,sys,json
if __name__=="__main__":os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np
from strategy_v2.pulse_data import ROOT,digest,read,save
from strategy_v2.reserve_backward import design,select,make,infer,restore
from strategy_v2.reserve_inputs import features
from strategy_v2.whole294_metrics import compare
from strategy_v2.reply294_trial import OUT,MODEL,LOCK
BASE=OUT/"worth"
def labels():
    from strategy_v2.reply294_data import OLD,archive,batch
    out=[]
    for exp,tag in OLD+[("whole294","standard"),("whole294","random")]:
        for d in archive(exp,tag):
            for late in (False,True):
                s=batch(d,late)
                k=s["clean"]
                ids=s["ids"] if late else s["ids"][:,::3]
                p=d["points"][s["row"][:,None],ids]
                a=(p==.5).astype(float)
                out.append(dict(board=s["board"][k],late=np.full(k.sum(),late),
                     change=(a-a[:,:1])[k],points=(p-p[:,:1])[k]))
    paths={k:np.concatenate([d[k] for d in out]) for k in out[0]}
    p=MODEL/"learn.npz"
    assert digest(p)==read(MODEL/"data.json")["sha"]
    with np.load(p) as f:
        h=f["h"];late=paths["late"]
        assert np.array_equal(f["board"],paths["board"]) and np.array_equal(h[:,16],late)
        returns=f["returns"]
        reward=np.where(late[:,None],returns[:,:3],returns[:,::3])
        assert np.array_equal(.5*(reward-2),paths["points"])
        paths["x"]=design({k:f[k] for k in ("x","p","h")})
    print(len(paths["x"]),flush=True)
    np.savez_compressed(BASE/"supervision.npz",**paths)
def train():
    import sklearn
    from threadpoolctl import threadpool_limits
    import strategy_v2.reserve_backward as api
    api.MODEL=BASE
    with np.load(BASE/"supervision.npz") as z:d=dict(z)
    for late,k in enumerate(("mid","end")):
        train=(d["late"]==late)&(d["board"]%5!=0)
        test=(d["late"]==late)&~train
        x=d["x"];y=d["change"]
        with threadpool_limits(limits=2):
            m=make(x[train],y[train],1093+late)
            v=m.predict(x[test])
            assert not v[:,0].any()
            p=api.export(m,x[train],y[train],k)
        p.update(test=int(test.sum()),version=sklearn.__version__,mae=float(abs(v[:,1:]-y[test,1:]).mean()),rmse=float(np.mean((v[:,1:]-y[test,1:])**2)**.5),
             baseline_rmse=float(np.mean(y[test,1:]**2)**.5))
        save(BASE/(k+".json"),p);print(p,flush=True)
def models():
    res=[]
    for k in ("mid","end"):
        p=BASE/("back_"+k+".npz")
        assert digest(p)==read(BASE/(k+".json"))["sha"]
        with np.load(p) as z:res.append(dict(z))
    return res
def value(q,draw_delta,chance):
    chance=np.array(chance,dtype=float).reshape(-1,1)
    if (q.shape!=draw_delta.shape or q.ndim!=2 or q.shape[1]!=3 or len(q)!=len(chance) or
       not all(np.isfinite(v).all() for v in (q,draw_delta,chance)) or
       (chance<0).any() or (chance>1).any() or (q[:,0]!=0).any() or (draw_delta[:,0]!=0).any()):
        raise ValueError("invalid utility inputs")
    return q+(chance-.5)*draw_delta
def evidence():
    weights=models()
    for label in ("fixed","noise"):
        folder=OUT/label
        f=folder/"data.npz"
        assert digest(f)==read(folder/"manifest.json")["sha"]
        with np.load(f) as t:
            d={k:t[k] for k in ("side","board","role","first_act","mid_act","mid_ready","ready","mid_x","mid_tracks","mid_stage","x","tracks","stage")}
        keys={k:d[k] for k in ("side","role","board")}
        n=len(d["side"])
        for late,k in enumerate(("mid","end")):
            r=np.repeat(np.arange(n),3) if late else np.arange(n)
            a=np.tile(np.arange(3),n) if late else np.zeros_like(r)
            prev=d["mid_act"][r,a] if late else a.copy()
            def state(u):return d[("" if late else "mid_")+u][r,3*a]
            x,p,h=features(state("x"),state("tracks"),d["side"][r],state("stage"),d["first_act"][r],prev,late)
            xx=design(dict(x=x,p=p,h=h))
            keys[k+"_q"]=infer(xx,restore("late" if late else "greedy"))
            keys[k+"_draw"]=infer(xx,weights[late])
            keys[k+"_ready"]=state("ready")
        p=BASE/(label+".npz")
        np.savez_compressed(p,**keys)
        print(label,digest(p))
if __name__=="__main__":
    task=sys.argv[1]
    BASE.mkdir(exist_ok=True)
    if task=="labels":labels()
    elif task=="train":train()
    elif task=="evidence":evidence()
    else:raise ValueError(task)
