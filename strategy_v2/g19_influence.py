"""Exploratory post-study prediction. Never use response labels or this test subset for action selection."""
import numpy as np
import sys
from strategy_v2.g19_fit import arrays,folds
from strategy_v2.g19_live import OUT,sha,read,put,ROOT,flatten,feed,infer,ort
from strategy_v2.g8_live import predict,read_model
from strategy_v2.watch_metric import auc,estimate
def signals(d,t):
    v=t["dir"][:len(d["side"])]
    return ((v[:,2]!=v[:,0])&(v[:,0]!=5)&(v[:,2]!=5))
def X(d,t):
    return flatten({k:t[k][:len(d["board"])] for k in ("x","early","meta")})
def fit():
    from strategy_v2.g8_fit import fitting
    d,t=arrays()
    x=X(d,t);y=signals(d,t).astype(float)
    pred=np.zeros_like(y);err=[]
    for j,(a,b) in enumerate(folds(d)):
        p,e=fitting("forest",x[a],y[a]);err.append(float(e))
        if j==4:
            np.savez_compressed(OUT/"influence.npz",**p)
        else:pred[b]=predict(x[b],p)
    np.savez_compressed(OUT/"influence_cv.npz",p=pred)
    put(OUT/"influence_fit.json",dict(code=sha(ROOT/"g19_influence.py"),raw=sha(OUT/"paired.npz"),g7=sha(ROOT/"g7_fit.py"),
         cv=sha(OUT/"influence_cv.npz"),final=sha(OUT/"influence.npz"),maxerr=max(err)))
def batch(y,board,base,nn,trees):
    def one(p):
        err=(y-p)**2
        diff=estimate(board,dict(count=np.ones(len(y)),dummy=np.zeros(len(y)),mse=err-(y-base)**2))["mse"]
        return dict(brier=float(err.mean()),auc=auc(p,y),mean=float(p.mean()),
           delta_ci=(np.array(diff["ci"])/100.).tolist(),mean_pos=float(p[y].mean()),mean_neg=float(p[~y].mean()))
    return dict(rows=len(y),boards=len(set(board)),changed=int(y.sum()),prior=one(base),gru=one(nn),trees=one(trees))
def run():
    d,t=arrays()
    names=["influence.npz","influence_cv.npz","paired.npz"]
    info=read(OUT/"influence_fit.json")
    assert all(sha(OUT/n)==info[k] for n,k in zip(names,["final","cv","raw"]))
    y=signals(d,t);n=len(y)
    base=np.zeros_like(y,float)
    for a,b in list(folds(d))[:-1]:base[b]=y[a].mean(0)
    with np.load(OUT/"influence_cv.npz") as f:oof=f["p"]
    with np.load(OUT/"joint_cv.npz") as f:nn=f["change"][:n,2].astype(float)
    p=read_model(OUT/"influence.npz")
    paths=[]
    for tag in ("fixed","noise"):
        file=OUT/"test"/tag/"results.npz"
        assert sha(file)==read(OUT/"score.json")["evidence"][tag]
        with np.load(file) as z:
            m=z["focus"][:,0]&(z["action"][:,0]==2)
            paths.append({k:z[k][m] for k in z})
    z={k:np.concatenate([v[k] for v in paths]) for k in paths[0]}
    x=z["first"]
    assert len(x)==35 and np.all(z["action"][:,1]==0)
    args=feed(0,x,x,z["side"],np.zeros(len(x),int))
    forest=predict(flatten(args),p)
    live=z["change"][:,0].astype(float)
    np.testing.assert_allclose(infer(ort("joint"),0,args)[2][:,2],live,atol=1.e-5)
    a,b=z["base"][:,0],z["path"][:,0]
    actual=(a!=b)&(a<5)&(b<5)
    table={}
    for j in (0,1):
        table[str(j)]=dict(oof=batch(y[:,j],d["board"],base[:,j],nn[:,j],oof[:,j]),
             posthoc=batch(actual[:,j],z["board"],np.full(len(x),y[:,j].mean()),live[:,j],forest[:,j]))
    return table
if __name__=="__main__":
    if "--fit" in sys.argv:fit()
    result=run()
    path=OUT/"influence.json"
    if not path.exists():put(path,result)
    else:
        def check(a,b):
            if isinstance(a,dict):
                for k in a:check(a[k],b[k])
            else:np.testing.assert_allclose(a,b,atol=1.e-7)
        check(read(path),result)
    for h,v in result.items():
        for k,w in v.items():print(h,k,w["rows"],w["boards"],w["changed"],[(m,round(w[m]["brier"],4),round(w[m]["auc"],4)) for m in ("prior","gru","trees")])
