"""New-data ExtraTrees comparator. Fit only the prior archive; deploy the exported arrays, never pickle."""
import numpy as np
from strategy_v2.pulse_data import ROOT,digest,save,read
from strategy_v2.reserve_tree import design,predict
F=ROOT/"results/whole294/model"
def make(x,y,seed):
    from sklearn.ensemble import ExtraTreesRegressor
    model=ExtraTreesRegressor(n_estimators=96,max_depth=12,max_features=.4,min_samples_leaf=9,random_state=seed,n_jobs=2)
    model.fit(x,y)
    return model
def export(model,x,y,name):
    path=F/("response_"+name+".npz")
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
    return dict(sha=digest(path),max_error=error,n=len(x))

def main():
    import sklearn
    from threadpoolctl import threadpool_limits
    if (F/"trees.json").exists():raise FileExistsError(F)
    assert digest(F/"learn.npz")==read(F/"archive.json")["sha"]
    with np.load(F/"learn.npz",allow_pickle=False) as f:
        z=dict(f)
    ix=z["board"]%5!=0
    x=design(z)
    p=z["pair"][:,:,1]
    t=(p[:,1:]//5!=p[:,1:]%5)
    danger=z["danger"]
    gain=.5*(z["outcome"]-2)-.15*(danger[:,1:]-danger[:,:1])
    y=np.column_stack((gain,t,z["dist"]>=150.,np.eye(5)[p%5].reshape(len(x),15),z["dist"]*.001))
    report={}
    with threadpool_limits(limits=2):
        for i,name in enumerate(("mid","late")):
            q=ix&(z["h"][:,-1]==i)
            forest=make(x[q],y[q],2914+i)
            report[name]=export(forest,x[q],y[q],name)
            print(name,report[name],flush=True)
    save(F/"trees.json",dict(source=digest(ROOT/"whole294_tree.py"),archive=digest(F/"archive.json"),models=report,version=sklearn.__version__))
if __name__=="__main__":main()
