"""Separate ExtraTrees baseline on exactly the neural training split.
One model per observed prefix. Response and value targets, no role identity, scores or future observations as inputs.
"""
from strategy_v2.pulse_data import ROOT,read,digest,save
def predict(a,w):
    i=np.zeros((len(a),len(w["values"])),np.int32)
    r=np.arange(len(a))[:,None]
    t=np.arange(i.shape[1])[None]
    for j in range(int(w["depth"])):
        i=np.where(a[r,w["col"][t,i]]<=w["cut"][t,i],w["left"][t,i],w["right"][t,i])
    return w["values"][t,i].mean(1)
import numpy as np
OUT=ROOT/"results/relay"
MODEL=OUT/"model"
def features(x,t):
    if t not in (1,5,11) or x.shape[1]<t or x.dtype!=np.float32:raise ValueError()
    q=x[:,:t,:66]
    z=np.column_stack((q[:,0],x[:,0,66:],q[:,-1],q.mean(1,dtype=np.float64),q.std(1,dtype=np.float64)))
    if not np.isfinite(z).all():raise ValueError()
    return z.astype(np.float32)
def truth(s):
    y=s["pair"]
    reg=s["reg"]*.5
    alert=s["post"].astype(float)
    return np.column_stack((np.eye(5)[y//5],np.eye(5)[y%5],(y//5)!=(y%5),reg[:,1:]-reg[:,:1],
                           alert[:,1:]-alert[:,:1]))
def action(pred,legal):
    value=pred[:,11:13]-.15*np.maximum(0,pred[:,13:15])
    return np.where(legal&(value.max(1)>.025),1+value.argmax(1),0)
def fit():
    from sklearn.ensemble import ExtraTreesRegressor
    from threadpoolctl import threadpool_limits
    import sklearn
    folder=OUT/"standard"
    assert read(MODEL/"trained.json")["source"]["sample"]==digest(folder/"sample.npz")
    with np.load(folder/"sample.npz",allow_pickle=False) as h:s=dict(h)
    k=s["clean"]&(s["board"]%5!=0)
    assert k.sum()==read(MODEL/"trained.json")["train"]
    report=dict(source=digest(ROOT/"relay_tree.py"),train=int(k.sum()),split="standard clean, board%5!=0",sklearn=sklearn.__version__,
            comparison="auxiliary only, added after inspecting standard aggregate before any evaluation of the random domain",
            forest={},steps=[1,5,11],labels="baseline 0:5, actual 5:10, shift 10, regular gain 11:13, alert gain 13:15",
            selection="t=105, if fresh and max(gain - .15 * positive increase in alert)>.025, choose maximizing alternative")
    y=truth(s)[k]
    for t in report["steps"]:
        path=MODEL/("tree%d.npz"%t)
        if path.exists():raise FileExistsError(path)
        x=features(s["x"][k],t)
        model=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=7,max_depth=11,max_features=.42,random_state=521,n_jobs=2)
        with threadpool_limits(limits=2):model.fit(x,y)
        ts=[a.tree_ for a in model.estimators_]
        n=max(a.node_count for a in ts)
        w={u:np.zeros((len(ts),n),np.int32 if u!="cut" else float) for u in ("left","right","col","cut")}
        w["depth"]=np.array(max(a.max_depth for a in ts))
        w["values"]=np.zeros((len(ts),n,y.shape[1]))
        for i,z in enumerate(ts):
            r=np.arange(z.node_count)
            for name,u in (("left",z.children_left),("right",z.children_right)):
                w[name][i,r]=np.where(u<0,r,u)
            w["col"][i,r]=np.maximum(z.feature,0)
            w["cut"][i,r]=z.threshold
            w["values"][i,r]=z.value[:,:,0]
        error=float(abs(predict(x,w)-model.predict(x)).max())
        assert error<1.e-10
        np.savez_compressed(path,**w)
        report["forest"][str(t)]=dict(error=error,sha=digest(path))
        print(t,len(y),error)
    save(MODEL/"reference.json",report)
def weights(t,folder=MODEL):
    path=folder/("tree%d.npz"%t)
    if digest(path)!=read(folder/"reference.json")["forest"][str(t)]["sha"]:raise ValueError("bad tree")
    with np.load(path,allow_pickle=False) as f:return dict(f)
if __name__=="__main__":fit()
