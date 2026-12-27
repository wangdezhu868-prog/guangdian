"""G16 CPU training. One predeclared policy; no tuning on folds or test labels."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2")
import numpy as np
from strategy_v2.g11_audit import evaluation as g11
from strategy_v2.g12_audit import evaluation as g12
from strategy_v2.g11_report import verify
from strategy_v2.g15_audit import load_raw,assemble
from strategy_v2.g15_plan import ROOT,OUT as OLD,SEEDS,read,save,digest,checked
from strategy_v2.g15_live import WEIGHTS,Camera
from strategy_v2.g8_fit import fitting
from strategy_v2.g16_live import OUT,MARGIN,observables,choose,predict


def labels(w,r):
    """race vs PPO and repeat. Missing or paired draws are nonwins, per game rules."""
    dw=w[:,2,None]-w[:,:2]
    dr=r[:,2,None]-r[:,:2]
    return np.column_stack((dw.min(1),dw.mean(1),dr.max(1),dr.mean(1),dw,dr))


def source(g,d,camera):
    x,u,legal,_,_=observables(camera,d["hist"][:,0],d["tr"][:,0],d["st"][:,0],d["side"],d["active"][:,0])
    return dict(path=x,base=u,legal=legal,source=np.full(len(x),g),**{k:d[k] for k in
            ("board","domain","side","opponent","keep","win","risk")})


def load():
    verify()
    c=Camera(OUT.parent)
    parts=[source(i,fn()[0],c) for i,fn in enumerate((g11,g12))]
    old=read(OLD/"verified.json")
    for tag in SEEDS:
        checked(digest(OLD/(tag+".json"))==old["proof"]["archive"][tag],"Edited G15 archive")
        z,k,_=load_raw(tag,False,old["protocol"])
        parts.append(source(2,assemble(z,k,tag.startswith("random")),c))
    d={k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    d["keep"]=~np.isin(d["board"],d["board"][~d["keep"]])
    checked(len(np.unique(d["board"]))==192,"Duplicate layout IDs")
    return d


def summary(d,act,k):
    i=np.arange(len(k))
    w,r=d["win"],d["risk"]
    on=(act==2)&k
    use=on[:,None]
    dw=(w[:,2,None]-w[:,:2])*use
    dr=(r[:,2,None]-r[:,:2])*use
    return dict(n=int(k.sum()),requests=int(on.sum()),reference_changes=int(((w[:,0]!=w[:,1])&k).sum()),
          wins=int(w[i,act][k].sum()),net=dw.sum(0).astype(int).tolist(),risk=dr.sum(0).astype(int).tolist(),
          lower=int(dw.min(1).sum()),upper_risk=int(dr.max(1).sum()))


def train():
    OUT.mkdir(exist_ok=True)
    checked(not (OUT/"fit.json").exists(),"Already fitted")
    plan=dict(code={k:digest(ROOT/k) for k in ("g16_fit.py","g16_live.py","g8_fit.py","g7_fit.py","g15_live.py",
       "g11_policy.py","g10_lane.py","g8_live.py","g11_data.py","g10_data.py","g10_inputs.py","g15_audit.py")},
       data={k:digest(OUT.parent/k) for k in ("g11/report.json","g12/verified.json","g15/verified.json")},
       margin=MARGIN,source="G11, G12, G15 all complete healthy base layouts; G13/G14 absent.",
       model="Single frozen ExtraTrees G8 export, 128 trees depth 6 leaf 15 seed 7121. Train on legal, unheld, live t20 rows. Add G10 camera opponent position/velocity/availability history and lane geometry. No true physical labels as predictors.",
       primary="Only t20. Early race iff predicted per-start lower win advantage over both PPO replicates >.02 and predicted worst risk increase <=0. Otherwise original PPO. No late action. No tuning or promotion from OOF.",
       controls="Same forest mean heads and ungated-risk lower head, plus separate ExtraTrees without explicit lane history. Fixed G11 and G15 controls used only in new cohort.",
       split="board mod 5, colors, mirrors, physics and opponents kept together. No threshold sweep.")
    save(OUT/"training.json",plan)
    d=load()
    valid=d["legal"]&d["keep"]
    y=labels(d["win"],d["risk"])
    errors={}
    oof={}
    for name in ("path","base"):
        x=d[name]
        pred=np.zeros_like(y)
        for f in range(5):
            va=d["board"]%5==f
            tr=~va&valid
            checked(not set(d["board"][tr])&set(d["board"][va]),"Fold overlap")
            m,_=fitting("forest",x[tr],y[tr])
            pred[va]=predict(x[va],m)
        oof[name]=pred
        m,errors[name]=fitting("forest",x[valid],y[valid])
        np.savez_compressed(OUT/(name+".npz"),**m)
    modes={mode:choose(oof["path"],valid,mode) for mode in ("robust","mean","no_risk_gate")}
    modes["no_path"]=choose(oof["base"],valid)
    groups={"all":d["keep"],"standard":d["domain"]==0,"random":d["domain"]==1}
    groups.update({k:d["source"]==j for j,k in enumerate(("G11","G12","G15"))})
    report={name:{k:summary(d,a,m&d["keep"]) for k,m in groups.items()} for name,a in modes.items()}
    np.savez_compressed(OUT/"oof.npz",**oof,**modes,**{k:v for k,v in d.items() if k not in oof})
    info=dict(registry=digest(OUT/"training.json"),weights={k:digest(OUT.parent/k) for k in (*WEIGHTS,"g16/path.npz")},
         control=digest(OUT/"base.npz"),oof=digest(OUT/"oof.npz"),errors=errors,train=int(valid.sum()),
         boards=np.unique(d["board"]).tolist(),development=report)
    save(OUT/"fit.json",info)
    for key,r in report.items():
        print(key,r["all"],flush=True)


if __name__=="__main__":
    train()
