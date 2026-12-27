"""Board-level verification of a read-only forecast. No online controller consumes these results."""
import sys
import numpy as np
from pathlib import Path
from strategy_v2.stable294_routes import Routes,check,bounded
from strategy_v2.stable294_routes_data import OUT,FOLDER,ROOT,MODEL,supervised,target,digest,read,save
NAMES=("hold","constant","expected","mode","oracle3","home_brier","threat_brier","hold_home","hold_threat",
       "return_brier","absent_brier","count_return","count_absent","actual_return","actual_leave","valid")
def bins(x):
    a,b=x[...,0],abs(x[...,1])
    return np.stack(((a>=2.08)&(b<.58),(a<.92)&(b<.54)),-1)
def groups(d,z,model):
    current,truth,fresh=target(d)
    data=supervised(d)
    n=len(d)
    v=data[:,:,4:6]*.90
    horizon=np.array([1.2,3.,6.],"f")
    p,delta,zone,h=model.batch(data)
    top=(-p).argsort(-1)[:,:,:3]
    modes=bounded(current[:,:,None,None]+model.centers[top])
    expect=bounded(current[:,:,None]+delta)
    hold=current[:,:,None]
    velocity=bounded(hold+v[:,:,None]*horizon[:,None])
    error=lambda v:np.linalg.norm(truth-v,axis=-1)*1000.
    actual=bins(truth)
    now=bins(current)[:,:,None]
    eff=(zone-actual.astype("f"))**2
    prev=(now!=actual).astype("f")
    best=np.linalg.norm(modes-truth[:,:,None],axis=-1)*1000.
    # Pick one closest complete route among three, never a different one at each endpoint.
    oracle=np.take_along_axis(best,best.mean(-1).argmin(-1)[:,:,None,None],axis=2)[:,:,0]
    away=(~now[...,0]);guard=now[...,0]
    counts=np.ones_like(eff[...,0])
    metrics=np.stack([error(hold),error(velocity),error(expect),error(modes[:,:,0]),oracle,eff[...,0],eff[...,1],
        prev[...,0],prev[...,1],eff[...,0]*away,eff[...,0]*guard,counts*away,counts*guard,
        actual[...,0]*away,(~actual[...,0])*guard,counts],-1).astype("d")*fresh[:,:,None,None]
    return metrics
def audit(tag,model):
    root=OUT/tag
    assert read(root/"manifest.json")["sha"]==digest(root/"data.npz")
    with np.load(root/"data.npz") as f:
        board,x,role=f["board"],f["tape"],f["role"]
    assert not set(board)&set(read(MODEL/"fit.json")["boards"])
    use=role<8
    ids,ix=np.unique(board[use],return_inverse=True)
    data=x[use]
    rows=np.zeros((len(ids),4,3,len(NAMES)),"d")
    for a in range(0,len(data),64):
        batch=groups(data[a:a+64],None,model)
        q=np.stack([batch[:,i:j].sum(1) for i,j in ((0,161),(0,51),(51,101),(101,161))],1)
        np.add.at(rows,ix[a:a+64],q)
    dest=FOLDER/(tag+".npz")
    np.savez_compressed(dest,rows=rows,board=ids,examples=data[np.arange(8)*192+13])
    return digest(dest)
def metric(s):
    a=dict(zip(NAMES,s.T))
    ok=a["valid"]
    assert (ok>0).all()
    def m(k):return (a[k]/ok).tolist()
    z={k:m(k) for k in NAMES[:9]}
    z.update(n=int(ok[0]),returns=(a["actual_return"]/a["count_return"]).tolist(),
        leave=(a["actual_leave"]/a["count_absent"]).tolist(),while_away=(a["return_brier"]/a["count_return"]).tolist(),
        while_home=(a["absent_brier"]/a["count_absent"]).tolist())
    return z
def recompute():
    groups=[];result={};boot=0
    gen=np.random.default_rng(526)
    for tag in ("fixed","noise"):
        with np.load(FOLDER/(tag+".npz")) as f:
            rows=f["rows"]
            assert rows.shape==(96,4,3,len(NAMES))
        groups.append(rows);result[tag]=metric(rows[:,0].sum(0))
        indices=gen.integers(0,len(rows),size=(16384,len(rows)))
        weights=np.zeros((len(indices),len(rows)))
        np.add.at(weights,(np.arange(len(indices))[:,None],indices),1)
        t=rows[:,0];focus=np.concatenate([t[:,:,2]-t[:,:,0],t[:,:,-1]],1)
        boot+=weights@focus
    s=np.concatenate(groups).sum(0)
    for key,val in zip(("all","opening","mid","late"),s):result[key]=metric(val)
    result["expected_minus_hold_ci"]=np.percentile(boot[:,:3]/boot[:,3:],[2.5,97.5],axis=0).T.tolist()
    return result
def main():
    assert read(FOLDER/"net.json")["plan"]==digest(FOLDER/"plan.json")
    for k,v in read(FOLDER/"plan.json")["files"].items():assert digest(ROOT/(k+".py"))==v
    path=FOLDER/"report.json"
    if sys.argv[1:]==["--check"]:
        x=read(path)
        for k,v in x["data"].items():assert digest(FOLDER/(k+".npz"))==v
        assert recompute()==x["result"]
        print(x["result"]["all"]);return
    if path.exists():raise FileExistsError(path)
    model=Routes()
    sha={k:audit(k,model) for k in ("fixed","noise")}
    out=dict(data=sha,model=digest(FOLDER/"net.json"),test=check(),result=recompute())
    save(path,out)
    print(out["result"]["all"])
if __name__=="__main__":main()
