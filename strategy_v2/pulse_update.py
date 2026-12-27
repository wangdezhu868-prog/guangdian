"""Shadow correction of 102 s forecasts at 103.2 s, from the realized arm only.
Fit two matched ExtraTrees regressors on main. Noise is the only assessment set.
"""
import numpy as np
from strategy_v2.pulse_data import OUT,ROOT,MODEL,read,digest,save,directions,events
from strategy_v2.pulse_live import PulsePolicy
from strategy_v2.watch_metric import categorical,auc
from pathlib import Path
LOCK=OUT/"update_plan.json"
def plan():
    return dict(base=digest(OUT/"plan.json"),source=digest(ROOT/"pulse_update.py"),
        fit="main only, external valid guards with both readings fresh. Probe and direct under no intervention at 78. Duplicate intentional if probe is itself direct.",
        assess="noise external, directions at 105 s, change relative to read, return and leave under this branch only. Report Brier vs GRU and same trees without new observation; no control change.",
        params=dict(n_estimators=128,max_depth=10,min_samples_leaf=6,max_features=.7,n_jobs=2,random_state=845))
def observed(v,side):
    sign=(1.-2.*side).astype(np.float32)
    return np.stack((1500+sign*(v[:,0]-1500),v[:,1]-1000,1500+sign*(v[:,2]-1500),v[:,3]-1000,
                   sign*v[:,4],v[:,5],v[:,6]),1)
def vectors(arm,before,after,side,direction,change,event):
    n=len(side);ix=np.arange(n)
    x=observed(before,side)
    y=observed(after,side)
    p=np.column_stack((direction[ix,arm,1],change[ix,arm-1,1],event[ix,arm-1,1,:,1]))
    base=np.column_stack((arm,x,direction[:,0,1],p,event[ix,arm-1,1].reshape(n,-1))).astype(np.float32)
    full=np.column_stack((base,y,y-x,y[:,2:4]-y[:,:2])).astype(np.float32)
    return p,base,full

def dataset(tag):
    folder=OUT/tag
    assert read(folder/"manifest.json")["sha"]==digest(folder/"data.npz")
    with np.load(folder/"selected.npz",allow_pickle=False) as f:
        take=(f["role"]<8)&f["valid"].all((1,2))&(f["act"][:,0,1]>0)
        i=np.repeat(np.flatnonzero(take),2)
        arm=np.tile([1,2],take.sum())
        side=f["side"][i]
        y=directions(f["cmd"][:,0,:3])
        ev=events(f["base"][:,0,0,:2],f["path"][:,0,:3,:3,:2])
        truth=np.column_stack((np.eye(5)[y[i,arm,1]],y[i,arm,1]!=y[i,0,1],ev[i,arm-1,1]==1))
        with np.load(folder/"data.npz",allow_pickle=False) as d:
            v=d["local"][i,0,arm,:,:7]
        valid=((v[:,:9:8,2]>=0)&(v[:,:9:8,6]>=0)&(v[:,:9:8,6]<.45)).all(1)
        p,b,x=vectors(arm,v[:,0],v[:,8],side,f["behavior"][i],f["shift"][i],f["response"][i])
        return [a[valid] for a in (p,b,x,truth)]

def predict(a,w):
    i=np.zeros((len(a),len(w["values"])),np.int32)
    r=np.arange(len(a))[:,None]
    t=np.arange(i.shape[1])[None]
    for j in range(int(w["depth"])):
        i=np.where(a[r,w["col"][t,i]]<=w["cut"][t,i],w["left"][t,i],w["right"][t,i])
    return w["values"][t,i].mean(1)
def fit():
    from sklearn.ensemble import ExtraTreesRegressor
    from threadpoolctl import threadpool_limits
    assert plan()==read(LOCK)
    p,b,x,y=dataset("main")
    info=dict(plan=digest(LOCK),train=len(p),models=[])
    for k,a in enumerate((b,x)):
        path=MODEL/("update%d.npz"%k)
        if path.exists():raise FileExistsError(path)
        model=ExtraTreesRegressor(**plan()["params"])
        with threadpool_limits(limits=2):model.fit(a,y)
        trees=[m.tree_ for m in model.estimators_]
        n=max(t.node_count for t in trees)
        w={q:np.zeros((len(trees),n),np.int32 if q!="cut" else float) for q in ("left","right","col","cut")}
        w["depth"]=np.array(max(t.max_depth for t in trees))
        w["values"]=np.zeros((len(trees),n,8))
        for j,t in enumerate(trees):
            ix=np.arange(t.node_count)
            for q,tgt in (("left",t.children_left),("right",t.children_right)):
                w[q][j,ix]=np.where(tgt<0,ix,tgt)
            w["col"][j,ix]=np.maximum(t.feature,0)
            w["cut"][j,ix]=t.threshold
            w["values"][j,ix]=t.value[:,:,0]
        err=float(abs(predict(a,w)-model.predict(a)).max())
        assert err<1.e-9
        np.savez_compressed(path,**w)
        info["models"].append(dict(weights=digest(path),error=err))
    save(MODEL/"update.json",info)
    print(info)
def load(folder,k=1):
    info=read(Path(folder)/"update.json")
    path=Path(folder)/("update%d.npz"%k)
    if digest(path)!=info["models"][k]["weights"]:raise ValueError("bad update model")
    with np.load(path,allow_pickle=False) as f:return dict(f)
def assess():
    assert plan()==read(LOCK) and digest(LOCK)==read(MODEL/"update.json")["plan"]
    prior,b,x,y=dataset("noise")
    out={}
    for name,p in zip(("prior","recalibrated","updated"),(prior,predict(b,load(MODEL,0)),predict(x,load(MODEL)))):
        rec=out[name]=categorical(p[:,:5],y[:,:5].argmax(1))
        for j,key in enumerate(("changed","back_only","leave_only"),5):
            rec[key]=dict(n=int(y[:,j].sum()),auc=auc(p[:,j],y[:,j]),brier=float(((p[:,j]-y[:,j])**2).mean()))
    print(out)
    save(OUT/"update.json",out)

class UpdatePolicy(PulsePolicy):
    """Only enrich the observer when a real intervention has happened at 102 s."""
    def __init__(self,team,*,pulse="models/pulse",**kwargs):
        self.updater=load(pulse)
        super().__init__(team,pulse=pulse,**kwargs)
    def _reset_watch(self):
        super()._reset_watch()
        self.pending=None
        self.updated=None
    def _choose(self,t,car,kin,summary):
        old=self.released
        answer=super()._choose(t,car,kin,summary)
        if (not old and self.at and self.at.get("executed") and 102.-1.e-7<=t<102.15):
            self.pending=self.at,np.concatenate(self.readings,1)
        if self.pending is not None and 103.2-1.e-7<=t<103.35-1.e-7 and self.seen_stamp==t:
            v,b=self.pending
            self.pending=None
            if kin[0]>=0 and 0<=kin[4]<np.float32(.45):
                arg=[np.asarray(v[k],np.float32)[None] for k in ("direction","shift","route")]
                _,_,x=vectors(np.array([v["executed"]]),b,np.concatenate(self.readings,1),self.side,*arg)
                if np.isfinite(x).all():
                    p=predict(x,self.updater)[0]
                    self.updated=dict(observed_s=float(t),target_s=105.,direction=p[:5].tolist(),
                         shift=float(p[5]),back_only=float(p[6]),leave_only=float(p[7]))
        return answer

if __name__=="__main__":
    import sys
    if sys.argv[1:]==["freeze"]:
        if LOCK.exists():raise FileExistsError()
        save(LOCK,plan())
    elif sys.argv[1:]==["fit"]:fit()
    elif sys.argv[1:]==["assess"]:assess()
    else:raise ValueError()
