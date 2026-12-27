"""Train two sequential decision points with paired estimates and out-of-fold scores by layout."""
import os
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="")
import numpy as np
from strategy_v2.g8_fit import fitting,grouped_score
from strategy_v2.g9_data import OUT,ROOT,load,read,save,digest,checked,source_hashes,plate_bits
from strategy_v2.g9_targets import stage,diagnostic,response
from strategy_v2.g9_live import choose,predict

GRID=(.04,.08,.12,.16)
KINDS=("forest","ridge")


def train():
    if (OUT/"fit.json").exists():
        raise FileExistsError("Frozen G9")
    source=("g9_fit.py","g9_live.py","g9_inputs.py","g9_data.py","g9_targets.py","g8_fit.py","g7_fit.py","g8_inputs.py","g8_live.py")
    spec=dict(design=digest(OUT/"plan.json"),code={s:digest(ROOT/s) for s in source},
       thresholds=list(GRID),methods=list(KINDS),sensor="total face normal strength, hysteresis .06/.03 N, 150ms delay",
       primary="First fused policy vs original PPO. No full-state inputs, nonrequests use same baseline.",
       comparator="Identical training protocol without switches. Also frozen G8, unconditional options and repeat.",
       selection="Same threshold at t20 and t24. Earliest legal positive action above threshold, at t24 take the higher estimated gain. Maximize 4-fold OOF net gain minus one layout standard error, min 32 triggers.",
       target="Conditional gains estimated on eligible states vs mean of both PPO results. Stage2 is trained on the original PPO prefix only.",
       diagnostic="PPO only. Current physical disc and same-ID motion, plus 600ms-ahead outcome. Main time 4.20s. Observe velocity directions at each candidate +600ms.")
    save(OUT/"selection.json",spec)
    d=load("train")
    bits=plate_bits(d["measured"])
    w=d["win"]
    b=d["board"]
    k=d["keep"]
    result=dict(design=digest(OUT/"selection.json"),train=source_hashes("train"),n=int(k.sum()),models={},fits={})
    for mode in ("fused","vision"):
        pref="" if mode=="fused" else "vision_"
        datasets=[stage(d,bits,j,mode=="fused") for j in (0,1)]
        masks=np.column_stack([r[1] for r in datasets])
        stats=[]
        out={}
        for method in KINDS:
            gains=[]
            for x,m,y in datasets:
                q=np.zeros_like(y)
                covered=np.zeros(len(x),bool)
                for fold in range(4):
                    val=b%4==fold
                    tr=~val&k&m.any(1)
                    checked(set(b[val]).isdisjoint(b[tr]),"Fold overlap")
                    p,_=fitting(method,x[tr],y[tr])
                    q[val]=predict(x[val],p)
                    covered[val]=True
                checked(covered.all(),"Missing OOF prediction")
                gains.append(q)
            score=out[method]=np.column_stack(gains)
            for limit in GRID:
                a=choose(score,masks,limit)
                selected=(a>0)&k
                delta=(w[np.arange(len(a)),a]-w[:,:2].mean(1))*selected
                risk=(d["risk"][np.arange(len(a)),a]-d["risk"][:,:2].mean(1))*selected
                stats.append(dict(kind=method,limit=limit,requests=int(selected.sum()),net=float(delta.sum()),
                       se_adjusted=grouped_score(delta,b),risk=float(risk.sum()),counts=np.bincount(a,minlength=5).tolist()))
        best=max([r for r in stats if r["requests"]>=32],key=lambda r:r["se_adjusted"])
        out.update(board=b,masks=masks)
        np.savez_compressed(OUT/(pref+"oof.npz"),**out)
        result["models"][mode]=dict(chosen=best,candidates=stats)
        def export(name,p,e):
            np.savez_compressed(OUT/(pref+name+".npz"),**p)
            result["fits"][pref+name]=e
        for j,(x,m,y) in enumerate(datasets):
            tr=k&m.any(1)
            p,e=fitting(best["kind"],x[tr],y[tr])
            p["gate"]=np.array(best["limit"])
            export(("early","late")[j],p,e)
            if mode=="fused":
                z=np.eye(3)[response(d,j)].reshape(len(x),-1)
                p,e=fitting("forest",x[tr],z[tr])
                export("response_"+str(j),p,e)
        ds=[diagnostic(d,bits,j,mode=="fused") for j in range(6)]
        p,e=fitting("forest",np.concatenate([a[0] for a in ds]),np.concatenate([a[1] for a in ds]))
        export("diagnostic",p,e)
        result["prior"]=[a[1].mean(0).tolist() for a in ds]
        print(mode,best,flush=True)
    result["hashes"]={p.name:digest(p) for p in OUT.glob("*.npz") if p.name not in ("test_main.npz","test_dr.npz","train_main.npz","train_dr.npz")}
    save(OUT/"fit.json",result)


if __name__=="__main__":
    train()
