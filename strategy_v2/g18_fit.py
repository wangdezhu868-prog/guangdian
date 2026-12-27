"""Offline group-cross-fitted response and effect forests, trained on observed intervention pairs only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2")
import numpy as np
import sklearn
from sklearn.model_selection import GroupKFold
from strategy_v2.g8_fit import fitting
from strategy_v2.g18_data import SOURCES,ROOT,OUT,compile_data,put,sha,read,check
from strategy_v2.g18_live import score,predict,WEIGHTS,HORIZONS

GRID=[dict(penalty=r,cut=c) for r in (.25,.75,1.5) for c in (0.,.04)]


def forest(x,y):
    return fitting("forest",x,y)[0]


def splits(d,ids):
    y=d["board"][ids]
    for tr,va in GroupKFold(4,shuffle=True,random_state=1829).split(ids,groups=y):
        check(not set(y[tr])&set(y[va]),"Board contamination")
        yield ids[tr],ids[va]


def train(d,ids,test):
    # Cross-fit the response head inside each outer training fold before training the outcome estimator.
    x=d["motion"]
    y=d["reaction"]
    recorded=np.full(y.shape,np.nan,np.float32)
    for tr,va in splits(d,ids):
        recorded[va]=predict(x[va],forest(x[tr],y[tr]))
    check(np.isfinite(recorded[ids]).all() and np.isnan(recorded[test]).all(),"Nested leakage")
    mind=forest(x[ids],y[ids])
    recorded[test]=predict(x[test],mind)
    base=np.column_stack((d["current"],x))
    full=np.column_stack((base,recorded))
    out=d["outcome"]
    effect=forest(full[ids],out[ids])
    without=forest(base[ids],out[ids])
    return dict(mind=mind,effect=effect),dict(mind=recorded[test],effect=predict(full[test],effect),
        ablate=predict(base[test],without),prior=np.repeat(y[ids].mean(0)[None],len(test),axis=0))


def policy(d,k,pred,rule):
    on=k&(d["first"]>0)
    if pred is not None:
        on&=score(pred,rule)>rule["cut"]
    diff=d["outcome"][:,0]*on
    risk=d["outcome"][:,1]*on
    return dict(starts=int(k.sum()),layouts=len(set(d["board"][k])),requests=int(on.sum()),net=int(diff.sum()),
      gains=int((diff>0).sum()),losses=int((diff<0).sum()),risk=int(risk.sum()),
      wins=[int(d["wins"][k,0].sum()),int(d["wins"][k,0].sum()+diff.sum())],
      by_source={name:[int(diff[d["source"]==i].sum()),int(risk[d["source"]==i].sum())] for i,name in enumerate(SOURCES)},
      fixed_random=[int(diff[d["noise"]==i].sum()) for i in (0,1)])


def quality(d,k,p):
    m=k&(d["first"]>0)
    truth=d["reaction"][m].reshape(-1,3,14)
    info={}
    for head in ("mind","prior"):
        q=p[head][m].reshape(-1,3,14)
        info[head]=[dict(seconds=round(h*.15,2),original_accuracy=float((q[:,j,:6].argmax(1)==truth[:,j,:6].argmax(1)).mean()),
                  original_brier=float(((q[:,j,:6]-truth[:,j,:6])**2).sum(1).mean()),
                  intervention_accuracy=float((q[:,j,6:12].argmax(1)==truth[:,j,6:12].argmax(1)).mean()),
                  changed_brier=float(((q[:,j,13]-truth[:,j,13])**2).mean()),
                  changed_frequency=float(truth[:,j,13].mean()),predicted_change=float(q[:,j,13].mean())) for j,h in enumerate(HORIZONS)]
    for head in ("effect","ablate"):
        q=p[head][m,:2]
        info[head]=dict(mse=((q-d["outcome"][m,:2])**2).mean(0).tolist(),mean=q.mean(0).tolist())
    return info


def run():
    OUT.mkdir(exist_ok=True)
    if (OUT/"fit.json").exists():
        raise FileExistsError("Frozen G18")
    names=("g18_fit","g18_live","g18_data","g7_fit","g8_fit","g8_live","g15_live","g11_policy","g10_inputs")
    spec=dict(method="ExtraTreesRegressor, 128 trees, max_depth 6, max_features 0.65, min_samples_leaf 15, seed 7121. Export g8_fit.",
      examples="4 unique rivals per board, original G11 first intervention opportunity only. Stage 20 rejected freezes PPO for remaining game. Never fabricate t24 after rejected t20.",
      labels="Observed paired gold pure win change, flag change and respective gain/loss indicators. Rival dominant command on the two paths +0.6, +1.2, +2.4s with terminal class, joint activity and changed while both active.",
      folds="Locked prior archives grouped by underlying board across domain, role, color and mirror. board%5=0 internal development check. Others 4-fold GroupKFold outer policy OOF, nested 4-fold cross-fitting of response model on each outer training fold. No refit on internal check.",
      choice="OOF stacked forest only. Highest minimum net across sources after deducting positive net flags for that source. Tie break higher overall net less extra flags, then fewer total flags, then smaller intervention count. Pure PPO, G11 and matched no-prediction forest descriptive. The new simulator trial is the only independent test.",
      grid=GRID,source={k:sha(OUT.parent/k/"verified.json") for k in SOURCES},
      files={name:sha(ROOT/(name+".py")) for name in names},sklearn=sklearn.__version__,numpy=np.__version__)
    put(OUT/"training.json",spec)
    d,groups=compile_data()
    valid=d["first"]>0
    hold=d["board"]%5==0
    dev=np.flatnonzero(~hold&valid)
    test=np.flatnonzero(hold&valid)
    arr={}
    folds=np.full(len(hold),-2)
    for j,(tr,va) in enumerate([*splits(d,dev),(dev,test)]):
        models,p=train(d,tr,va)
        for k,v in p.items():
            if k not in arr:
                arr[k]=np.zeros((len(hold),v.shape[1]),np.float64)
            arr[k][va]=v
        check((folds[va]==-2).all(),"Repeated validation")
        folds[va]=j
        print("Fold",j,len(tr),len(va),flush=True)
    check((folds[valid]>=0).all() and (folds[hold&valid]==4).all(),"All opportunities")
    grid=[]
    for params in GRID:
        row=policy(d,~hold,arr["effect"],params)
        lower=min(v[0]-max(0,v[1]) for v in row["by_source"].values())
        grid.append(dict(params=params,stats=row,order=[lower,row["net"]-max(0,row["risk"]),-row["risk"],-row["requests"]]))
    rule=max(grid,key=lambda a:a["order"])["params"]
    metrics={}
    for name,k in (("oof",~hold),("check",hold)):
        metrics[name]=dict(g11=policy(d,k,None,rule),ablation=policy(d,k,arr["ablate"],rule),
                           candidate=policy(d,k,arr["effect"],rule),quality=quality(d,k,arr))
        print(name,metrics[name]["candidate"],flush=True)
    for k,v in models.items():
        np.savez_compressed(OUT/(k+".npz"),**v)
    np.savez_compressed(OUT/"predictions.npz",**arr,fold=folds,**{k:v for k,v in d.items() if k not in ("current","motion")})
    a=read(OUT.parent/"g17/plan.json")["weighted"]
    check(a=={k:sha(OUT.parent/k) for k in WEIGHTS},"Old weight bytes")
    fit=dict(spec=sha(OUT/"training.json"),weights=a,models={k:sha(OUT/(k+".npz")) for k in models},
        predictions=sha(OUT/"predictions.npz"),source=groups,rule=rule,grid=grid,metrics=metrics,
        boards=sorted(set(d["board"].astype(int).tolist())),train_count=len(dev),checked_count=len(test))
    put(OUT/"fit.json",fit)
    print("Frozen",rule,sha(OUT/"fit.json"),flush=True)


if __name__=="__main__":
    run()
