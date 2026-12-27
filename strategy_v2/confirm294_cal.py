"""Post-hoc stacking for opponent turn probability, frozen before independent scoring.
Guo et al. 2017 and the scikit-learn sigmoid calibration/stacking documentation.
No changes to the policy or its observations. Inputs are predicted probabilities and action only.
"""
from pathlib import Path
import sys
import numpy as np
from strategy_v2.pulse_data import ROOT,read,save,digest,join
from strategy_v2.watch_metric import auc
OLD=ROOT/"results/reserve"
NEW=ROOT/"results/confirm294"
CAL=NEW/"calibration.json"

def design(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=2:raise ValueError("two alternatives required")
    x=np.stack((a,b),2)
    if not (np.isfinite(x).all() and x.min()>=-1.e-6 and x.max()<=1.000001):raise ValueError("probabilities")
    x=x.clip(.0001,.9999)
    return np.concatenate((np.log(x/(1.-x)),np.broadcast_to(np.eye(2)[:,1:],(*a.shape,1))),2)

def apply(cal,a,b):
    x=design(a,b)
    z=x@np.array(cal["coef"])+cal["intercept"]
    if not np.isfinite(z).all():raise ValueError("nonfinite score")
    return 1./(1.+np.exp(-z.clip(-60.,60.)))

def collect(p):
    old=p==OLD
    if old:
        assert digest(p/"actions.npz")==read(p/"diagnosis.json")["archive"]
        with np.load(p/"actions.npz",allow_pickle=False) as f:valid=f["clean"];ext=f["ext"]
        assert digest(p/"back_paths.npz")==read(p/"backward.json")["actions"]
        with np.load(p/"back_paths.npz",allow_pickle=False) as f:paths=f["greedy"]
    else:
        assert digest(p/"feedback.npz")==read(p/"feedback.json")["data"]
        with np.load(p/"feedback.npz",allow_pickle=False) as f:valid=f["clean"];ext=f["role"]<8;paths=f["path"]
    report=read(p/"report.json")
    groups={"mid":[],"late":[]}
    for j,tag in enumerate(("fixed","noise")):
        folder=p/tag
        assert report[tag]["proof"]["sample"]==digest(folder/"data.npz")
        assert report[tag]["decisions"]==digest(folder/"decisions.npz")
        with np.load(folder/"data.npz",allow_pickle=False) as d,np.load(folder/"decisions.npz",allow_pickle=False) as z:
            board=d["board"];n=len(board);r=np.arange(n)
            assert len(paths)==2*n
            sl=slice(j*n,(j+1)*n)
            a,b=divmod(paths[sl],3)
            for k,row,action,ready in (("mid",r,a,d["mid_ready"][:,0]),("late",3*r+a,b,d["ready"][r,3*a])):
                label=z[k+"_pair_label"][row,1:,1]
                assert np.array_equal(label//5,np.broadcast_to(z[k+"_pair_label"][row,:1,1]%5,label.shape))
                groups[k].append(dict(board=board,valid=valid[sl]&ready,external=ext[sl],noise=np.full(n,bool(j)),
                    switch=action[:,None]==np.array([1,2]),y=label//5!=label%5,
                    net=z[k+"_change"][row,1:,1],tree=z[k+"_tree"][row,15:17]))
    return {k:join(v) for k,v in groups.items()}

def fit():
    from sklearn.linear_model import LogisticRegression
    import sklearn
    if CAL.exists():raise FileExistsError(CAL)
    plan=dict(source=digest(Path(__file__)),old=digest(OLD/"report.json"),trial=digest(NEW/"protocol.json"),
        package=sklearn.__version__,labels="3 s change in requested direction vs continue, same parent. At 111 s take the actual 105 greedy path.",
        scope="Exploratory probability calibration only. Two alternatives on all healthy fresh external cases, old fixed and noise. Test new boards and internal roles without refit. Brier score first. No adjustments to decisions.",
        models={})
    for k,t in collect(OLD).items():
        mask=t["valid"]&t["external"]
        a,b,y=[t[z][mask] for z in ("net","tree","y")]
        x=design(a,b).reshape(-1,3)
        model=LogisticRegression(C=1.,solver="lbfgs",max_iter=1000,tol=1.e-9).fit(x,y.ravel())
        params=dict(coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),pairs=len(a),
                    mean=float(y.mean()),boards=np.unique(t["board"][mask]).tolist())
        assert np.max(abs(apply(params,a,b).ravel()-model.predict_proba(x)[:,1]))<1.e-10
        plan["models"][k]=params
    save(CAL,plan)
    print([(k,m["pairs"],m["coef"]) for k,m in plan["models"].items()])

def score(cal,b):
    from strategy_v2.watch_metric import estimate
    a=b["net"];t=b["tree"];y=b["y"]
    assert not set(b["board"])&set(cal["boards"])
    p=apply(cal,a,t)
    output={}
    for name,mask in (("all",b["external"]),("fixed",b["external"]&~b["noise"]),("noise",b["external"]&b["noise"]),
                      ("chosen",b["external"]),("internal",~b["external"])):
        q=np.broadcast_to((mask&b["valid"])[:,None],p.shape).copy()
        if name=="chosen":q&=b["switch"]
        yy=y[q]
        if not len(yy):continue
        def stat(pred):
            v=pred[q]
            return dict(n=len(yy),actual=float(yy.mean()),mean=float(v.mean()),brier=float(((v-yy)**2).mean()),auc=auc(v,yy))
        z=output[name]=dict(net=stat(a),tree=stat(t),stack=stat(p),constant=stat(np.full_like(p,cal["mean"])))
        z["bins"]=[]
        for low,high in ((0.,.1),(.1,.2),(.2,.3),(.3,.4),(.4,.5),(.5,.6),(.6,.7),(.7,1.000001)):
            use=q&(p>=low)&(p<high)
            if use.any():z["bins"].append(dict(lo=low,n=int(use.sum()),yes=int(y[use].sum()),expect=float(p[use].mean())))
        if name in ("all","chosen","internal"):
            n=q.sum(1);e=(p-y)**2
            diffs=dict(count=n,total=n,vs_net=(((a-y)**2-e)*q).sum(1),vs_tree=(((t-y)**2-e)*q).sum(1))
            z["decrease_x100"]=estimate(b["board"],diffs)
    return output

def evaluate():
    params=read(CAL)
    assert params["source"]==digest(Path(__file__)) and params["trial"]==digest(NEW/"protocol.json")
    assert params["old"]==digest(OLD/"report.json")
    report=dict(params=digest(CAL),test=digest(NEW/"report.json"))
    for k,b in collect(NEW).items():
        r=score(params["models"][k],b)
        report[k]=r
        print(k,r["all"]["net"]["brier"],r["all"]["tree"]["brier"],r["all"]["stack"])
    save(NEW/"reliability.json",report)

if __name__=="__main__":
    assert sys.argv[1:] in (["fit"],["test"])
    if sys.argv[1]=="fit":fit()
    else:evaluate()
