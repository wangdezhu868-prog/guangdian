"""Fit a single-fork policy and independent local-only diagnostic heads. CPU only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
import numpy as np
import sklearn
from strategy_v2.g7_fit import fit
from strategy_v2.g8_data import OUT,ROOT,STEPS,load,source_hashes,save,read,digest,checked
from strategy_v2.g8_live import predict,with_time

METHODS=("ridge","forest")
LIMITS=(0.,.04,.08,.12)


def grouped_score(y,boards):
    _,b=np.unique(boards,return_inverse=True)
    byboard=np.bincount(b,weights=y)
    return float(byboard.sum()-np.sqrt(len(byboard))*byboard.std(ddof=1))


def fitting(method,x,y):
    p,ref=fit(method,x,y)
    if method=="ridge":
        p["coef"]=np.atleast_2d(p["coef"])
    ref=np.asarray(ref).reshape(len(x),-1)
    p["columns"]=np.array(x.shape[1])
    err=0.
    for j in range(0,len(x),128):
        err=max(err,float(abs(predict(x[j:j+128],p)-ref[j:j+128]).max()))
    checked(err<2.e-6,"Export mismatch")
    return p,err


def train():
    if (OUT/"fit.json").exists():
        raise FileExistsError("Existing G8 fit")
    src=("g8_inputs.py","g8_data.py","g8_fit.py","g8_live.py","g7_fit.py")
    spec=dict(files={s:digest(ROOT/s) for s in src},design=digest(OUT/"plan.json"),seed=7121,methods=list(METHODS),
        thresholds=list(LIMITS),sklearn=sklearn.__version__,numpy=np.__version__,
        primary="First PPO vs frozen race gate, paired pure wins on all held-out boards incl passes.",
        control="Repeat and hold independent. Hold is a negative control after no meaningful first training batch differences.",
        selection="Board mod4 train OOF win gain vs both PPO paths minus one board standard error. At least 32 triggers.",
        labels="Estimate plate-disc contacts at sampled boundaries, same own disc at now and 600ms prior, its progress >=60mm toward home, PPO final win.",
        reaction="At 3.60 s compare rival commanded direction changes under race vs PPO among both alive. No treatment response input.")
    save(OUT/"selection_v2.json",spec)
    d=load("train")
    k=d["mask"][:,0]
    x=d["x"][k]
    y=d["win"][k]
    gain=(y[:,2]-y[:,:2].mean(1))[:,None]
    b=d["board"][k]
    stats=[]
    raw={}
    for method in METHODS:
        oof=np.zeros(len(y))
        for j in range(4):
            val=b%4==j
            checked(set(b[val]).isdisjoint(b[~val]),"Fold overlap")
            p,_=fitting(method,x[~val],gain[~val])
            oof[val]=predict(x[val],p)[:,0]
        raw[method]=oof
        for limit in LIMITS:
            used=oof>limit
            diff=gain[:,0]*used
            stats.append(dict(method=method,threshold=limit,used=int(used.sum()),oof_net=float(diff.sum()),
                      score=grouped_score(diff,b),vs_ppo=int(((y[:,2]-y[:,0])*used).sum())))
    selected=max([r for r in stats if r["used"]>=32],key=lambda r:r["score"])
    gate,e0=fitting(selected["method"],x,gain)
    gate["gate"]=np.array(selected["threshold"])
    commands=d["cmd"][k][:,[0,2]]
    y0=np.eye(8)[commands].reshape(len(y),-1)
    y1=np.eye(3)[d["response"][k,1]].reshape(len(y),-1)
    rival,e1=fitting("forest",x,np.column_stack([y0,y1]))
    u,v=[],[]
    for j,t in enumerate(STEPS):
        live=d["keep"]&d["active"][:,0,j]
        u.append(with_time(d["frames"][live,j:j+3],t))
        v.append(np.column_stack((d["labels"][live,0,j],d["win"][live,0])))
    touch,e2=fitting("forest",np.concatenate(u),np.concatenate(v))
    prior=[r.mean(0).tolist() for r in v]
    for name,p in (("gate",gate),("rival",rival),("touch",touch)):
        np.savez_compressed(OUT/(name+".npz"),**p)
    np.savez_compressed(OUT/"oof.npz",board=b,**raw)
    rec=dict(source=source_hashes("train"),spec=digest(OUT/"selection_v2.json"),candidates=stats,selected=selected,
          hashes={s:digest(OUT/s) for s in ("gate.npz","rival.npz","touch.npz","oof.npz")},
          portable_error=[e0,e1,e2],prior=prior,cmd=y0.mean(0).reshape(2,4,8).tolist(),
          response=y1.mean(0).reshape(4,3).tolist(),n=len(y),contact_rows=sum(map(len,v)))
    save(OUT/"fit.json",rec)
    print("Frozen",selected,rec["portable_error"],rec["n"])


if __name__=="__main__":
    train()
