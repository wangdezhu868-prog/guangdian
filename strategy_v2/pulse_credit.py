"""One extra, prospective two-stage policy. Learn the early advantage of a fixed later policy.
Train on the main arena alone. Hold noise out. NumPy inference without sklearn.
"""
from pathlib import Path
import numpy as np
from strategy_v2.pulse_forest import features,predict
from strategy_v2.pulse_data import OUT,ROOT,MODEL,read,save,digest,directions,events
LOCK=OUT/"credit_plan.json"
OUTS=["delta_win","delta_regular","delta_alert","turn_1.2","turn_3","turn_6",
      "return_only_3","leave_only_3","both_win","only_probe","only_wait"]
def plan():
    return dict(base=digest(OUT/"plan.json"),source=digest(ROOT/"pulse_credit.py"),
        forecast=digest(ROOT/"pulse_live.py"),fit="main only, external eligible, all leaves valid with shared gold",
        test="noise only, external all complete, compare credit vs pulse and old as secondary",targets=OUTS,
        policy="78s optimize 0.75 final win + 0.25 regulation points - 0.1 alert. Change only if expected advantage > 0.01. Continue with frozen pulse at 102 s on either child.",
        settings=dict(n_estimators=192,min_samples_leaf=12,max_depth=8,max_features=.45,n_jobs=2,random_state=4281))
def labels(d):
    i=np.arange(len(d["board"]))[:,None]
    r=np.arange(2)[None,:]
    q=d["late_pulse"]
    def compare(a):return a[i,r,q].astype(float)
    win=compare(d["win"])
    reg=compare(d["points"])
    flag=compare(d["alert"])
    cmd=directions(d["early_cmd"])
    flip=cmd[:,0]!=cmd[:,1]
    react=events(d["early_base"][:,0,:2],d["early_path"][:,:,:3,:2])[:,0,1]
    diff=lambda z:z[:,1]-z[:,0]
    return np.column_stack((diff(win),diff(reg),diff(flag),flip,react==1,
        win.sum(1)==2,diff(win)>0,diff(win)<0))
def select(v):
    return (.75*v[:,0]+.25*v[:,1]-.1*v[:,2])>.01
def load(folder):
    path=Path(folder)/"credit.npz"
    info=read(path.with_suffix(".json"))
    if digest(path)!=info["weights"] or info["targets"]!=OUTS:raise ValueError("early tree")
    with np.load(path,allow_pickle=False) as f:return dict(f)
def train():
    from sklearn.ensemble import ExtraTreesRegressor
    from threadpoolctl import threadpool_limits
    import sklearn
    assert read(LOCK)==plan()
    path=MODEL/"credit.npz"
    if path.exists():raise FileExistsError(path)
    data=OUT/"main"/"credit_inputs.npz"
    with np.load(data,allow_pickle=False) as f:d=dict(f)
    mask=(d["role"]<8)&d["early_act"][:,1].astype(bool)&d["valid"].all((1,2))
    assert ((d["board"]>=20400000)&(d["board"]<20400080)).all()
    x=d["x"][mask]
    y=labels(d)[mask]
    fe=features(x)
    m=ExtraTreesRegressor(**plan()["settings"])
    with threadpool_limits(limits=2):m.fit(fe,y)
    trees=[a.tree_ for a in m.estimators_]
    n=max(t.node_count for t in trees)
    w={k:np.zeros((len(trees),n),np.int32 if k!="cut" else float) for k in ("left","right","col","cut")}
    w["depth"]=np.array(max(t.max_depth for t in trees))
    w["values"]=np.zeros((len(trees),n,y.shape[1]))
    for i,t in enumerate(trees):
        ix=np.arange(t.node_count)
        for k,a in (("left",t.children_left),("right",t.children_right)):
            w[k][i,ix]=np.where(a<0,ix,a)
        w["col"][i,ix]=np.maximum(t.feature,0)
        w["cut"][i,ix]=t.threshold
        w["values"][i,ix]=t.value[:,:,0]
    err=float(abs(predict(x,w)-m.predict(fe)).max())
    assert err<1.e-10
    np.savez_compressed(path,**w)
    save(path.with_suffix(".json"),dict(weights=digest(path),plan=digest(LOCK),inputs=digest(data),
          targets=OUTS,train=len(y),sklearn=sklearn.__version__,mean=y.mean(0).tolist(),error=err))
    print("main only",len(y),err)
if __name__=="__main__":
    import sys
    if sys.argv[1:]==["freeze"]:
        if LOCK.exists():raise FileExistsError()
        save(LOCK,plan())
    elif sys.argv[1:]==["train"]:train()
    else:raise ValueError()
