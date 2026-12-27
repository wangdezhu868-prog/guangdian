"""ExtraTrees forecast and utility comparator, trained on the same old board split."""
import numpy as np
from strategy_v2.reply294_trial import MODEL,ROOT,read,save,digest
from strategy_v2.reply294_policy import design_tree
from strategy_v2.reserve_tree import predict
F=MODEL
def make(x,y,seed):
    from sklearn.ensemble import ExtraTreesRegressor
    model=ExtraTreesRegressor(n_estimators=96,max_depth=12,max_features=.23,min_samples_leaf=9,random_state=seed,n_jobs=2)
    model.fit(x,y)
    return model
def export(model,x,y,name):
    path=F/(name+".npz")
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
    assert digest(F/"learn.npz")==read(F/"data.json")["sha"]
    with np.load(F/"learn.npz",allow_pickle=False) as z:data=dict(z)
    meta=dict(version=sklearn.__version__,source=digest(ROOT/"reply294_tree.py"),data=digest(F/"data.json"))
    with threadpool_limits(limits=2):
        for j,name in enumerate(("mid","late")):
            keep=(data["board"]%5!=0)&(data["h"][:,-1]==j)
            d={k:v[keep] for k,v in data.items()}
            x=design_tree(d)
            q=(d["returns"]-2)*.5-.15*(d["risk"]-d["risk"][:,:1])
            if j:q=q.reshape(-1,3,3).transpose(0,2,1).reshape(-1,9)
            p=d["pair"][:,:,1]
            direction=np.column_stack((p[:,0]//5,p%5))
            y=np.column_stack((q,np.eye(5)[direction].reshape(len(x),15),p//5!=p%5,
               d["displaced"][:,:,0],np.eye(3)[d["signs"][:,:,0]].reshape(len(x),6)))
            m=make(x,y,8800+j)
            meta[name]=export(m,x,y,name)
            print(name,meta[name],flush=True)
    save(F/"trees.json",meta)
if __name__=="__main__":main()
