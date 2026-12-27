"""Separate offline fitted Q / cross-fitted schedule evaluation. Does not change the primary comparison.
Ernst et al., JMLR 2005. MushroomRL algorithms/value/batch_td/fqi.py.
"""
import numpy as np
from strategy_v2.reserve_tree import design,predict,MODEL,OUT,ROOT,save,read,digest
TAX=.15
LIMIT=.025
def select(q,fresh):
    return np.where(fresh&(q.max(1)>LIMIT),q.argmax(1),0)
def restore(name,folder=MODEL):
    p=folder/("back_"+name+".npz")
    if digest(p)!=read(folder/"back.json")["models"][name]["sha"]:raise ValueError("archive")
    with np.load(p,allow_pickle=False) as z:return dict(z)
def infer(x,weights):
    return np.concatenate([predict(rows,weights) for rows in np.array_split(x,1+len(x)//160)])
def run(mid,late,folder=MODEL):
    x,z=design(mid),design(late)
    r=np.arange(len(x))
    q=infer(z,restore("late",folder))
    b=select(q,late["legal"])
    choices={}
    for name in ("exact","max","greedy"):
        a=select(infer(x,restore(name,folder)),mid["legal"])
        choices[name]=3*a+b[3*r+a]
    choices["only111"]=b[::3]
    return choices

def make(x,y,seed):
    from sklearn.ensemble import ExtraTreesRegressor
    model=ExtraTreesRegressor(n_estimators=96,max_depth=12,max_features=.4,min_samples_leaf=9,random_state=seed,n_jobs=2)
    model.fit(x,y)
    return model
def export(model,x,y,name):
    path=MODEL/("back_"+name+".npz")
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
def target(s):
    return (s["returns"]-2)*.5-TAX*(s["risk"]-s["risk"][:,:1])
def backup(mid,late,q):
    # Domain of the control is 2 stages, ordered 3*middle+last.
    n=len(mid["x"])
    rows=np.arange(n)
    a=select(q,late["legal"])
    paths=3*np.arange(3)+a.reshape(n,3)
    return_all=target(mid)
    exact=return_all[rows[:,None],paths]
    greedy=return_all[:,::3]
    fqi=greedy+np.where(late["legal"],q.max(1),0.).reshape(n,3)
    return {name:y-y[:,:1] for name,y in (("exact",exact),("max",fqi),("greedy",greedy))}
def fit():
    from threadpoolctl import threadpool_limits
    import sklearn
    dst=MODEL/"back.json"
    if dst.exists():raise FileExistsError(dst)
    def data(k,i):
        p=OUT/"fit"/(k+".npz")
        assert digest(p)==read(OUT/"data.json")["files"][i]["sha"]
        with np.load(p,allow_pickle=False) as h:return dict(h)
    mid,late=data("mid",0),data("late",1)
    assert np.array_equal(late["board"],np.repeat(mid["board"],3))
    x,z=design(mid),design(late)
    y=target(late)
    train=mid["clean"]&(mid["board"]%5!=0)
    tl=late["clean"]&(late["board"]%5!=0)
    # All rows from a board, including both sides and all second choices, remain together.
    assert np.array_equal(late["row"],np.arange(len(z))//3)
    keep=np.repeat(train,3)
    assert np.isin(late["returns"][keep],np.arange(5)).all()
    model={}
    q=np.zeros_like(y,float)
    folds=[]
    with threadpool_limits(limits=2):
        for f in range(4):
            test=(late["board"]//5)%4==f
            learn=tl&~test
            probe=keep&test
            assert not set(late["board"][learn])&set(late["board"][probe])
            assert probe.any()
            forest=make(z[learn],y[learn],987+f)
            q[probe]=forest.predict(z[probe])
            folds.append(dict(training=int(learn.sum()),queries=int(probe.sum())))
        assert sum(f["queries"] for f in folds)==int(keep.sum())
        full=make(z[tl],y[tl],996)
        model["late"]=export(full,z[tl],y[tl],"late")
        for k,w in backup(mid,late,q).items():
            forest=make(x[train],w[train],997)
            model[k]=export(forest,x[train],w[train],k)
    record=dict(algorithm="Finite horizon counterfactual advantage trees with cross-fitting",sklearn=sklearn.__version__,
        justification="Separate exploratory controls. Train only new fit split, before held scoring. Same late estimator on every branch.",
        source=digest(ROOT/"reserve_backward.py"),data=digest(OUT/"data.json"),selection=digest(OUT/"selection.json"),models=model,
        fit_boards=np.unique(late["board"][tl]).tolist(),folds=folds,penalty=TAX,threshold=LIMIT)
    save(dst,record)
    print(model)
if __name__=="__main__":fit()
