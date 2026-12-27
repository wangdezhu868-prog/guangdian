"""Multi-output ExtraTrees comparator, exported without pickle. Fit split identical to the GRU."""
from strategy_v2.pulse_data import ROOT,digest,read,save
from strategy_v2.relay_tree import predict
import numpy as np
OUT=ROOT/"results/reserve"
MODEL=OUT/"model"
def design(s):
    x,p,h=s["x"],s["p"],s["h"]
    return np.column_stack((x[:,0],x[:,-1],x.mean(1),x.std(1),p.sum(1),p.max(1),h)).astype("f")
def truth(s):
    direction=s["pair"][:,:,1]%5
    effect=direction[:,1:]!=direction[:,:1]
    return np.column_stack((np.eye(5)[direction].reshape(len(direction),15),effect,
       .5*(s["returns"]-2),s["risk"],s["score"][:,:,0]*.1,s["score"][:,:,3]*.1))
def action(v,ok):
    gain,risk,lost,other=np.split(v[:,17:],4,axis=1)
    q=gain-.15*np.maximum(risk-risk[:,:1],0.)-.08*np.maximum(lost-lost[:,:1],0.)-.04*np.maximum(other-other[:,:1],0.)
    assert (q[:,0]==0).all()
    return np.where(ok&(q.max(1)>.025),q.argmax(1),0)
def fit():
    from sklearn.ensemble import ExtraTreesRegressor
    from threadpoolctl import threadpool_limits
    import sklearn
    report=dict(source=digest(ROOT/"reserve_tree.py"),sklearn=sklearn.__version__,forest={})
    for i,t in enumerate(("mid","late")):
        folder=OUT/"fit"/(t+".npz")
        assert digest(folder)==read(OUT/"data.json")["files"][i]["sha"]
        with np.load(folder,allow_pickle=False) as h:s=dict(h)
        k=s["clean"]&(s["board"]%5!=0)
        x=design(s)[k]
        y=truth(s)[k]
        path=MODEL/("tree_"+t+".npz")
        model=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=10,max_depth=10,max_features=.40,random_state=197,n_jobs=2)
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
        report["forest"][t]=dict(error=error,sha=digest(path))
        print(t,len(y),error)
    save(MODEL/"trees.json",report)
def weights(t,folder=MODEL):
    path=folder/("tree_"+t+".npz")
    if digest(path)!=read(folder/"trees.json")["forest"][t]["sha"]:raise ValueError("bad tree")
    with np.load(path,allow_pickle=False) as f:return dict(f)
if __name__=="__main__":fit()
