"""CPU comparator. Export numerical arrays for the GPU environment."""
import numpy as np
from strategy_v2.g14_design import ROOT,OUT,sha,load
from strategy_v2.reserve_tree import predict
from strategy_v2.pulse_data import save
def fit_forest():
    from sklearn.ensemble import ExtraTreesRegressor
    with np.load(OUT/"input.npz",allow_pickle=False) as f:
        assert load(OUT/"input.json")["samples"]==sha(OUT/"input.npz")
        tr=f["board"]%5!=0
        x=f["x"][tr].reshape(tr.sum(),-1)
        y=np.concatenate([np.eye(3)[f["y"][tr]],np.eye(6)[f["d"][tr]].reshape(tr.sum(),12)],1)
    forest=ExtraTreesRegressor(n_estimators=96,random_state=313,max_depth=14,max_features=.25,min_samples_leaf=12,n_jobs=2)
    forest.fit(x,y)
    return export(forest,x,y)

def export(model,x,y):
    path=OUT/"extra.npz"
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
    return dict(sha=sha(path),max_error=error,n=len(x))


if __name__=="__main__":
    import sklearn
    record=fit_forest()
    record.update(version=sklearn.__version__,source=sha(ROOT/"g14_tree.py"),training=sha(OUT/"input.json"))
    save(OUT/"extra.json",record)
    print(record)
