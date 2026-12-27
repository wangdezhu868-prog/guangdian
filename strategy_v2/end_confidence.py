"""Diagnostic temperature scaling, Guo et al., ICML 2017. Never used by the decision threshold."""
from strategy_v2.end_report import OUT,MODEL,digest,read
from strategy_v2.end_audit import boot
import numpy as np,json

def logit(p):
    z=np.clip(np.asarray(p,float),1.e-6,1.-1.e-6)
    return np.log(z)-np.log1p(-z)
def scaled(p,t):
    return 1/(1+np.exp(-logit(p)/t))
def temperature(p,y):
    z=logit(p)
    # Binary cross entropy is convex in beta=1/T. Solve its derivative
    # on a positive interval rather than fitting offsets on the test split.
    lo,hi=1./8.,4.
    for _ in range(65):
        b=.5*(lo+hi)
        if np.mean(z*(1/(1+np.exp(-z*b))-y))<0.:lo=b
        else:hi=b
    return 2/(lo+hi)
def summarize(p,y):
    error=[];rows=[]
    for i in range(10):
        k=np.minimum((p*10).astype(int),9)==i
        if k.any():
            error.append(abs((p[k]-y[k]).sum()))
            rows.append([i,int(k.sum()),float(p[k].mean()),float(y[k].mean())])
    z=logit(p)
    return dict(n=int(y.size),bins=rows,brier=float(np.mean((p-y)**2)),
                 nll=float(np.mean(np.logaddexp(z,0.)-z*y)),ece=float(sum(error)/y.size))
def compare(p,y,t,boards):
    revised=scaled(p,t)
    diff=((revised-y)**2-(p-y)**2).reshape(len(boards),-1).mean(1)
    bs=boot(boards,np.stack([diff,np.ones(len(boards))],1))
    return dict(raw=summarize(p,y),adjusted=summarize(revised,y),delta=float(diff.mean()),
                ci=np.percentile(bs[:,0]/bs[:,1],[2.5,97.5]).tolist())

def main():
    fit=read(MODEL/"fit.json")
    assert digest(MODEL/"decisions.npz")==fit["decisions"]
    with np.load(MODEL/"decisions.npz") as f:d=dict(f)
    va=d["ok"]&(d["board"]%10==7);hold=d["ok"]&(d["board"]%10>=8)
    i=np.arange(len(va))
    a=d["first"];b=d["actual"]
    outcome=d["win"][i,a,b]
    y1=np.take_along_axis(d["win"],d["second"][:,:,None],axis=2)[...,0]
    assert np.array_equal(y1[i,a],outcome)
    result=dict(scope="Post hoc display only. Validation temperature from per-board average log loss over all branches. Held-out split already inspected for a high-confidence failure. Decisions unchanged.",
        validation=int(va.sum()),held_out=int(hold.sum()),fit=digest(MODEL/"fit.json"),script=digest(OUT.parents[1]/'end_confidence.py'))
    for k,y,q,chosen in ((1,y1,d["q1"],d["q1"][i,a]),(2,d["win"],d["q2"],d["q2"][i,a,b])):
        t=temperature(q[va],y[va])
        info=dict(t=t,all=compare(q[hold],y[hold],t,d["board"][hold]),
            chosen=compare(chosen[hold],outcome[hold],t,d["board"][hold]))
        result[str(k)]=info
        print(k,t,[(s,info[s]["raw"]["brier"],info[s]["adjusted"]["brier"],info[s]["ci"]) for s in ("all","chosen")])
    (OUT/"confidence.json").write_text(json.dumps(result,indent=2,allow_nan=False),"utf8")
if __name__=="__main__":main()
