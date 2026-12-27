"""Secondary CPU-only development after exploratory proposal vetoes. No new match loads."""
import warnings
from strategy_v2.g15_fit import (np,DataConversionWarning,OUT,ROOT,Camera,run11,run12,checked,
    read,save,digest,advantages,fitting,FOLDS,verify,TIMES)
from strategy_v2.g15_extra import expanded_action,expanded_value

CUTS=(.02,.05,.08,.11)
VARIANTS=(("forest",False),("forest",True),("ridge",True))


def data():
    verify()
    cam=Camera(OUT.parent)
    allx=[]
    eligible=[]
    for run in (run11,run12):
        d,_=run()
        x,on,_=cam.features(20,d["hist"][:,0],d["tr"][:,0],d["st"][:,0],d["side"],d["active"][:,0])
        _,legal,held,_,_=cam.describe(d["hist"][:,0],d["tr"][:,0],d["st"][:,0],d["side"],None,"vision")
        allx.append(x)
        eligible.append(legal&~held&d["active"][:,0])
    checked(read(OUT/"fit.json")["oof"]==digest(OUT/"oof.npz"),"Early source archive")
    with np.load(OUT/"oof.npz",allow_pickle=False) as f:
        d=dict(f)
    d.update(x=np.vstack(allx),eligible=np.concatenate(eligible)&d["keep"])
    checked(not (d["early"]&d["keep"]&~d["eligible"]).any(),"Coverage")
    return d


def metrics(d,y,method,residual,cut):
    k=d["keep"]
    cand=expanded_action(d["eligible"],d["late"],y,cut)
    diff=(((cand==2).astype(int)-d["early"].astype(int))*k)
    w=advantages(d["win"],d["late"])*diff[:,None]
    flags=advantages(d["risk"],d["late"])*diff[:,None]
    _,idx=np.unique(d["board"][k],return_inverse=True)
    total=np.bincount(idx,weights=w[k].mean(1))
    se=float(total.std(ddof=1)*np.sqrt(len(total)))
    score=float(w.sum(0).min()-se)
    return dict(method=method,residual=residual,cutoff=cut,added=int((diff==1).sum()),veto=int((diff==-1).sum()),
        net=w.sum(0).tolist(),risk=flags.sum(0).tolist(),se=se,score=score,
        domain=[int(w[d["domain"]==a,0].sum()) for a in (0,1)])


def train():
    checked(not (OUT/"extra.json").exists(),"Already frozen")
    plan=dict(primary=digest(OUT/"fit.json"),code={s:digest(ROOT/s) for s in ("g15_extra.py","g15_expand_fit.py")},
        exploratory="Additional variants defined after the negative initial development screen. Same G11 and G12 training boards. Every legal, unheld t20. Outcome advantage vs t24 continuation minus .10 times own-flag change. Direct regression or fit residual relative to G11. Keep normal t24.",
        variants=[list(v) for v in VARIANTS],cutoffs=list(CUTS),
        selection="5-fold by board, maximize lower paired net win across two PPO continuations minus board SE. Require >=40 extra early interventions. Tie prefer fewer flags, then fewer changes.")
    save(OUT/"explore.json",plan)
    d=data()
    valid=d["eligible"]
    target=d["target"]-.10*advantages(d["risk"],d["late"]).mean(1)
    table=[]
    predictions={}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=DataConversionWarning)
        for method,residual in VARIANTS:
            train_y=target-residual*d["x"][:,-1]
            oof=np.zeros(len(target))
            for fold in range(FOLDS):
                tr=valid&(d["board"]%FOLDS!=fold)
                va=valid&~tr
                checked(not set(d["board"][tr])&set(d["board"][va]),"Fold overlap")
                p,_=fitting(method,d["x"][tr],train_y[tr,None])
                p["residual"]=np.array(int(residual))
                oof[va]=expanded_value(d["x"][va],p)
            predictions[method+str(int(residual))]=oof
            for cut in CUTS:
                r=metrics(d,oof,method,residual,cut)
                table.append(r)
                print(method,residual,cut,"add",r["added"],"remove",r["veto"],"net",r["net"],"risk",r["risk"],flush=True)
        best=max([r for r in table if r["added"]>=40],key=lambda r:(r["score"],-max(r["risk"]),-r["added"]-r["veto"]))
        train_y=target-best["residual"]*d["x"][:,-1]
        p,err=fitting(best["method"],d["x"][valid],train_y[valid,None])
        p["residual"]=np.array(int(best["residual"]))
    np.savez_compressed(OUT/"extra.npz",**p)
    np.savez_compressed(OUT/"extra_oof.npz",eligible=valid,target=target,**predictions)
    info=dict(plan=digest(OUT/"explore.json"),weights=digest(OUT/"extra.npz"),oof=digest(OUT/"extra_oof.npz"),
              selected=best,methods=table,training=int(valid.sum()),error=err)
    save(OUT/"extra.json",info)
    print("Selected",best)


if __name__=="__main__":
    train()
