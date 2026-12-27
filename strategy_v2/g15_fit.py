"""CPU-only development with G11/G12. No G13 trajectory and no G15 match file."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
import warnings
import numpy as np
import sklearn
from sklearn.exceptions import DataConversionWarning
from strategy_v2.g11_audit import evaluation as run11
from strategy_v2.g12_audit import evaluation as run12
from strategy_v2.g11_report import verify
from strategy_v2.g12_plan import ROOT,read,save,digest,checked
from strategy_v2.g15_live import Camera, OUT, WEIGHTS, TIMES, actions, predict
from strategy_v2.g8_fit import fitting

METHODS=("forest","ridge")
CUTS=(0.,.025,.05,.075)
FOLDS=5


def development_spec():
    files=("g15_fit.py","g15_live.py","g11_audit.py","g12_audit.py","g8_fit.py","g7_fit.py",
           "g11_data.py","g11_policy.py","g8_live.py","g8_inputs.py","g10_inputs.py","g10_data.py",
           "g10_lane.py","g10_window.py","g7_options.py","g5_option.py")
    archives=[f"g11/{tag}" for tag in ("main","random")]+[f"g12/{tag}" for tag in ("main_A","main_B","random_A","random_B")]
    return dict(code={f:digest(ROOT/f) for f in files},
        camera={f:digest(OUT.parent/f) for f in WEIGHTS},
        data={tag:digest(OUT.parent/(tag+".json")) for tag in archives},
        proposals="Frozen G11 vision, with G11 own-disc protection. Only learn whether to decline a t20 request. Do not cancel t24.",
        target="First-goal win at t20 race minus delayed G11 vision continuation (late if it would request at t24, else mean of first PPO and replay). Actual intervention endpoints only. Equal weight per proposal.",
        split="board modulo 5, complete layouts held together across colors, domains, mirrors, opponents",
        methods=list(METHODS),limits=list(CUTS),algorithms="Same sklearn G8 export. ExtraTrees 128 trees depth6 leaf15 seed7121, Ridge alpha 800.",
        selection="Veto when fitted gain <= cutoff. At least 40 vetoes and at least 120 retained proposals out of fold. Maximize smaller of the two paired net wins against vision (when deferring to PPO use either first or repeat), minus layout-cluster SE across all layouts of the average gain. Ties prefer fewer flagged games then fewer vetoes. Shadow only if all variants negative.",
        versions=[np.__version__,sklearn.__version__])


def inputs():
    verify()
    c=Camera(OUT.parent)
    parts=[]
    layouts=[]
    for group,fetch in (("g11",run11),("g12",run12)):
        d,_=fetch()
        x=[]
        for j,t in enumerate(TIMES):
            x.append(c.features(t,d["hist"][:,j],d["tr"][:,j],d["st"][:,j],d["side"],d["active"][:,j]))
        early,late=(z[1] for z in x)
        vision=np.where(early,2,np.where(late,3,0))
        with np.load(OUT.parent/group/("choices.npz" if group=="g12" else "predictions.npz")) as z:
            checked(np.array_equal(z["vision"],vision),"G11 visual routes changed")
        k=d["keep"] & ~np.isin(d["board"],d["board"][~d["keep"]])
        layouts.append(np.unique(d["board"][k]))
        parts.append(dict(x=x[0][0],win=d["win"],risk=d["risk"],early=early,late=late,keep=k,
                  side=d["side"],board=d["board"],domain=d["domain"],old=np.full(len(k),group=="g11")))
    checked(not set(layouts[0]) & set(layouts[1]),"Source overlap")
    return {k:np.concatenate([z[k] for z in parts]) for k in parts[0]}


def advantages(y,late):
    return y[:,2,None]-np.where(late[:,None],y[:,3,None],y[:,:2])


def cv_summary(d,score,method,cut):
    k=d["keep"]
    vis,cand=actions(d["early"],d["late"],score,cut)
    veto=k&(vis!=cand)
    w=d["win"]
    r=d["risk"]
    i=np.arange(len(k))
    delta=-advantages(w,d["late"])*veto[:,None]
    ids,b=np.unique(d["board"][k],return_inverse=True)
    pooled=np.bincount(b,weights=delta[k].mean(1))
    se=float(np.sqrt(len(ids))*pooled.std(ddof=1))
    gain=delta.sum(0)
    return dict(method=method,cutoff=cut,veto=int(veto.sum()),remaining=int(((cand==2)&k).sum()),
        net=gain.tolist(),se=se,score=float(gain.min()-se),
        flagged=int((r[i,cand]-r[i,vis])[veto].sum()),
        vision_wins=int(w[i,vis][k].sum()),candidate_wins=int(w[i,cand][k].sum()),ppo_wins=int(w[k,0].sum()),
        gain_by_source=[int(delta[d["old"]==q,0].sum()) for q in (True,False)],
        gain_by_domain=[int(delta[d["domain"]==q,0].sum()) for q in (0,1)])


def train():
    OUT.mkdir(exist_ok=True)
    save(OUT/"training.json",development_spec())
    checked(not (OUT/"fit.json").exists(),"G15 training complete")
    d=inputs()
    eligible=d["keep"]&d["early"]
    target=advantages(d["win"],d["late"]).mean(1)
    rows=[]
    archive={}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=DataConversionWarning)
        for method in METHODS:
            oof=np.zeros(len(target))
            touched=np.zeros(len(oof),bool)
            for fold in range(FOLDS):
                tr=eligible&(d["board"]%FOLDS!=fold)
                va=eligible&~tr
                checked(set(d["board"][tr]).isdisjoint(d["board"][va]),"Validation overlap")
                p,_=fitting(method,d["x"][tr],target[tr,None])
                oof[va]=predict(d["x"][va],p)[:,0]
                touched|=va
            checked(np.array_equal(touched,eligible),"Not all proposals held out")
            archive[method]=oof
            for cut in CUTS:
                row=cv_summary(d,oof,method,cut)
                rows.append(row)
                print(method,cut,"veto",row["veto"],"Δ",row["net"],"risk",row["flagged"],"dev",round(row["score"],3),flush=True)
        chosen=max([r for r in rows if r["veto"]>=40 and r["remaining"]>=120],
                   key=lambda r:(r["score"],-r["flagged"],-r["veto"]))
        p,err=fitting(chosen["method"],d["x"][eligible],target[eligible,None])
    np.savez_compressed(OUT/"keep.npz",**p)
    np.savez_compressed(OUT/"oof.npz",**archive,**{k:v for k,v in d.items() if k!="x"},target=target)
    weights={f:digest(OUT.parent/f) for f in (*WEIGHTS,"g15/keep.npz")}
    y,c=np.unique(target[eligible],return_counts=True)
    info=dict(training=digest(OUT/"training.json"),weights=weights,oof=digest(OUT/"oof.npz"),rows=rows,
         selected=chosen,export_max_error=err,layouts=np.unique(d["board"][d["keep"]]).tolist(),
         n=int(d["keep"].sum()),early=int(eligible.sum()),late_only=int((d["keep"]&~d["early"]&d["late"]).sum()),
         late_overlap=int((eligible&d["late"]).sum()),distribution=dict(zip(map(str,y),c.tolist())))
    save(OUT/"fit.json",info)
    print("Selected",chosen,flush=True)


if __name__=="__main__":
    train()
