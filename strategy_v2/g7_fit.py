"""G7 train-only policy selection. CPU scikit-learn; no held-out branch is read here."""
import os
os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="")
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from strategy_v2.g7_data import OUT,ROOT,load,read,save,digest,checked,source_hashes
from strategy_v2.g7_live import predict,choose

METHODS=("ridge","forest")
LIMITS=(.025,.075,.15)
SEED=7121


def fit(method,x,y):
    if method=="ridge":
        scale=StandardScaler().fit(x.astype(float))
        z=scale.transform(x.astype(float))
        est=Ridge(alpha=800.).fit(z,y)
        p=dict(kind=np.array(method),mean=scale.mean_,scale=scale.scale_,coef=est.coef_,bias=est.intercept_)
        return p,est.predict(z)
    est=ExtraTreesRegressor(n_estimators=128,max_depth=6,max_features=.65,min_samples_leaf=15,
                            random_state=SEED,n_jobs=1).fit(x,y)
    trees=[q.tree_ for q in est.estimators_]
    n=max(q.node_count for q in trees)
    def stack(name,dtype):
        buf=np.zeros((len(trees),n),dtype)
        for i,t in enumerate(trees):
            buf[i,:t.node_count]=getattr(t,name)
        return buf
    val=np.zeros((len(trees),n,y.shape[1]),np.float32)
    for i,t in enumerate(trees):
        val[i,:t.node_count]=t.value[:,:,0]
    p=dict(kind=np.array(method),feature=stack("feature",np.int32),left=stack("children_left",np.int32),
        right=stack("children_right",np.int32),threshold=stack("threshold",np.float64),depth=np.array(6),value=val)
    return p,est.predict(x)


def design():
    files=("g7_fit.py","g7_data.py","g7_live.py","g7_options.py")
    return dict(protocol=digest(OUT/"plan.json"),code={s:digest(ROOT/s) for s in files},
        methods=list(METHODS),limits=list(LIMITS),seed=SEED,fold="board mod 4",
        training="win difference vs mean of paired PPO and its repeated simulation; full-action data on eligible cases",
        selection="Best out-of-fold net wins vs mean of two PPO runs, minimum 20 requests. Ties prefer fewer risk events then fewer requests. Shadow even when negative. No promotion.",
        primary="All complete new test pairs. Win difference vs first PPO. If no action, retain first PPO.",
        secondary="Compare to replay, separate domains, risk, and opponent commands. Command label uses dominant velocity axis and speed floor 0.1 m/s. 5.70 s main response endpoint.",
        versions=dict(sklearn=sklearn.__version__,numpy=np.__version__))


def train():
    spec=design()
    save(OUT/"selection.json",spec)
    if (OUT/"fit.json").exists():
        raise FileExistsError("G7 already frozen")
    d=load("train")
    ok=d["keep"]&d["eligible"]
    x=d["x"][ok]
    y=d["win"][ok]
    risk=d["risk"][ok]
    b=d["board"][ok]
    reward=y[:,2:]-y[:,:2].mean(1,keepdims=True)
    stats=[]
    raw={}
    for method in METHODS:
        oof=np.zeros_like(reward)
        covered=np.zeros(len(x),bool)
        for fold in range(4):
            val=b%4==fold
            checked(set(b[val]).isdisjoint(set(b[~val])),"Overlapping folds")
            p,_=fit(method,x[~val],reward[~val])
            oof[val]=predict(x[val],p)
            covered[val]=True
        checked(covered.all(),"OOF missing")
        raw[method]=oof
        for limit in LIMITS:
            action=choose(oof,x,limit)
            used=action>0
            idx=np.arange(len(x))
            delta=(y[idx,action]-y[:,:2].mean(1))*used
            hazard=(risk[idx,action]-risk[:,:2].mean(1))*used
            stats.append(dict(method=method,limit=limit,used=int(used.sum()),
                    counts=np.bincount(action,minlength=4).tolist(),net=float(delta.sum()),risk=float(hazard.sum())))
    selected=max([r for r in stats if r["used"]>=20],key=lambda r:(r["net"],-r["risk"],-r["used"]))
    p,ref=fit(selected["method"],x,reward)
    p["gate"]=np.array(selected["limit"])
    yc=np.eye(8)[d["cmd"][ok]].reshape(len(x),-1)
    yr=np.eye(3)[d["response"][ok]].reshape(len(x),-1)
    pr,ref2=fit("forest",x,np.column_stack([yc,yr]))
    errs=[float(abs(predict(x,q)-expected).max()) for q,expected in ((p,ref),(pr,ref2))]
    checked(max(errs)<2.e-6,"Export mismatch")
    np.savez_compressed(OUT/"policy.npz",**p)
    np.savez_compressed(OUT/"response.npz",**pr)
    np.savez_compressed(OUT/"oof.npz",**raw,board=b)
    record=dict(plan=digest(OUT/"selection.json"),sources=source_hashes("train"),selected=selected,
       n=int(d["keep"].sum()),eligible=int(ok.sum()),train_layouts=int(len(set(d["board"]))),candidates=stats,
       portable_max_error=errs,prior_command=yc.mean(0).reshape(4,4,8).tolist(),prior_response=yr.mean(0).reshape(3,4,3).tolist(),
       hashes={s:digest(OUT/s) for s in ("policy.npz","response.npz","oof.npz")})
    save(OUT/"fit.json",record)
    print("Locked",selected,"raw",len(d["board"]),"eligible",len(x),"portable error",errs)


if __name__=="__main__":
    train()
