"""ExtraTrees point estimates from full-information paired simulations. NumPy evaluator."""
import numpy as np
from strategy_v2.watch_alt import features
from strategy_v2.pulse_data import ROOT,OUT,MODEL,digest,save,read,training
WEIGHTS=MODEL/"extra.npz"
def predict(x,w):
    a=features(x).astype(np.float32,copy=False)
    m=len(w["values"])
    i=np.zeros((len(x),m),np.int32)
    t=np.arange(m)[None];r=np.arange(len(x))[:,None]
    for _ in range(int(w["depth"])):
        left=a[r,w["col"][t,i]]<=w["cut"][t,i]
        i=np.where(left,w["left"][t,i],w["right"][t,i])
    return w["values"][t,i].mean(1)
def load():
    z=read(MODEL/"trees.json")
    if z["weights"]!=digest(WEIGHTS):raise ValueError("extra checksum")
    with np.load(WEIGHTS,allow_pickle=False) as f:return dict(f)
def train():
    import sklearn
    from sklearn.ensemble import ExtraTreesRegressor
    from threadpoolctl import threadpool_limits
    if (MODEL/"trees.json").exists():raise FileExistsError("trees.json")
    d,tr=training()
    active=d["guard"]&(d["x"][:,-1,6]>.5)
    train=tr&active
    val=(~tr)&active
    fe=features(d["x"])
    q=d["outcome"]*.5
    target=np.column_stack((q[:,1]-q[:,0],q[:,2]-q[:,0],q[:,0],d["status"][:,-1]==0,
             d["flags"][:,1:3],q[:,0]==0))
    model=ExtraTreesRegressor(n_estimators=192,max_depth=11,min_samples_leaf=16,
             max_features=.4,random_state=204,n_jobs=2)
    with threadpool_limits(limits=2):model.fit(fe[train],target[train])
    trees=[a.tree_ for a in model.estimators_]
    n=max(t.node_count for t in trees)
    w={k:np.zeros((len(trees),n),np.int32 if k!="cut" else float) for k in ("left","right","col","cut")}
    w["depth"]=np.array(max(t.max_depth for t in trees))
    w["values"]=np.zeros((len(trees),n,target.shape[1]))
    for i,t in enumerate(trees):
        row=np.arange(t.node_count)
        terminal=t.children_left<0
        for k,a in (("left",t.children_left),("right",t.children_right)):
            w[k][i,row]=np.where(terminal,row,a)
        w["col"][i,row]=np.maximum(t.feature,0)
        w["cut"][i,row]=t.threshold
        w["values"][i,row]=t.value[:,:,0]
    pred=predict(d["x"][val],w)
    err=float(np.abs(pred-model.predict(fe[val])).max())
    assert err<1.e-10
    np.savez_compressed(WEIGHTS,**w)
    result=dict(weights=digest(WEIGHTS),source=digest(ROOT/"pulse_forest.py"),data=digest(ROOT/"pulse_data.py"),
        features=digest(ROOT/"watch_alt.py"),train=int(train.sum()),val=int(val.sum()),error=err,
        sklearn=sklearn.__version__,params=model.get_params(),n=int(n),columns=["probe_delta","direct_delta","stay","behind","probe_contact","direct_contact","loss"])
    save(MODEL/"trees.json",result)
    print(result)
    for k in [0,.02,.04,.06,.08,.1]:
        ix=pred[:,:2].argmax(1);idv=(pred[:,:2].max(1)>k)
        print(k,idv.sum(),target[val][np.arange(len(ix)),ix][idv].sum(),target[val][idv,0].sum())
if __name__=="__main__":train()
