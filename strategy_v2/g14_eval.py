"""Held G13 audit. Scores are forecasts, not numbers of additional wins."""
from time import perf_counter
import numpy as np
from strategy_v2.g14_design import ROOT,OUT,plan,sha,load
from strategy_v2.g14_portable import Forecast
from strategy_v2.pulse_data import save
from strategy_v2.watch_metric import auc

def read_forest():
    meta=load(OUT/"extra.json")
    assert meta["sha"]==sha(OUT/"extra.npz") and meta["training"]==sha(OUT/"input.json") and meta["source"]==sha(ROOT/"g14_tree.py")
    with np.load(OUT/"extra.npz",allow_pickle=False) as f:return dict(f)

def evaluate(z,tick,constant):
    use=z["tick"]==tick
    b=z["board"][use]
    y=z["y"][use]
    target=y==1
    d=z["d"][use]
    chance=(constant-target)**2
    boards,idx=np.unique(b,return_inverse=True)
    assert len(boards)==48
    n=len(b)
    w=np.bincount(idx)
    bootstrap=np.random.default_rng(29711).integers(0,len(w),(16384,len(w)))
    def interval(delta):
        sums=np.bincount(idx,weights=delta)
        values=sums[bootstrap].sum(1)/w[bootstrap].sum(1)
        return dict(net=float(delta.mean()),ci=np.percentile(values,[2.5,97.5]).tolist())
    summary=dict(n=n,boards=len(boards),count=np.bincount(y,minlength=3).tolist(),constant=float(chance.mean()))
    errors=[]
    for method in ("network","forest"):
        pred=z[method][use]
        assert np.isfinite(pred).all() and np.allclose(pred[:,:3].sum(1),1.,atol=.00002)
        risk=pred[:,1]
        err=(risk-target)**2
        errors.append(err)
        out=dict(auc=auc(risk,target),brier=float(err.mean()),reduction=interval(chance-err),risk=float(risk.mean()),directions=[])
        for j,q in enumerate((pred[:,3:9],pred[:,9:])):
            visible=d[:,j]!=5
            acc=q[:,:5].argmax(1)==d[:,j]
            assert np.allclose(q.sum(1),1.,atol=.00002)
            out["directions"].append(dict(active=int(visible.sum()),acc=float(acc[visible].mean()),
              majority=float(np.bincount(d[visible,j]).max()/visible.sum()),
              ended=int((~visible).sum()),all_acc=float((q.argmax(1)==d[:,j]).mean())))
        bins=np.array_split(np.argsort(risk,kind="stable"),5)
        out["quintiles"]=[dict(n=len(l),pred=float(risk[l].mean()),actual=float(target[l].mean())) for l in bins]
        summary[method]=out
    summary["forest_minus_network"]=interval(errors[1]-errors[0])
    return summary
def run():
    from strategy_v2.g14_data import collect
    assert plan()==load(OUT/"plan.json")
    assert load(OUT/"train.json")["source"]==sha(ROOT/"g14_train.py")
    net=Forecast(OUT)
    from strategy_v2.reserve_backward import infer
    forest=read_forest()
    report=dict(train=sha(OUT/"train.json"),code=sha(ROOT/"g14_eval.py"))
    for base in ("ppo","vision"):
        z,files=collect(base)
        x=z.pop("x")
        z["network"]=np.concatenate([net.raw(v) for v in np.array_split(x,64)])
        z["forest"]=infer(x.reshape(len(x),-1),forest)
        f=OUT/(base+".npz")
        np.savez_compressed(f,**z)
        validate=ROOT/"results/g13"/base/"main_A.npz"
        with np.load(validate,allow_pickle=False) as data:
            local,tracks,cmd,side,active=[data[k] for k in ("local","tracks","cmd","side","active")]
            times=[]
            for i in range(24):
                net.reset()
                for t in range(12,29):
                    j=t-12
                    then=perf_counter()
                    answer=net.step(t,local[0,i,j],tracks[0,i,j],int(side[i]),None if j==0 else cmd[0,i,j-1,0],active=bool(active[0,i,j]))
                    if t<20 or not active[0,i,j]:
                        assert answer is None
                        continue
                    times.append((perf_counter()-then)*1000.)
                    row=(z["board"]==data["board"][i])&(z["side"]==side[i])&(z["random"]==0)&(z["tick"]==t)&(z["opponent"]==0)
                    # A and B use the same seed, A precedes B.
                    expected=z["network"][np.flatnonzero(row)[0]]
                    np.testing.assert_allclose(answer,expected,atol=5.e-5)
        summary={str(t):evaluate(z,t,load(OUT/"train.json")["constant"]) for t in (20,24,28)}
        entry=summary["28"]
        print(base,entry["n"],entry["network"]["brier"],entry["network"]["auc"],entry["forest"]["brier"],flush=True)
        report[base]=dict(files=files,sha=sha(f),estimates=summary,live=len(times),ms_p50_p95=np.percentile(times,[50,95]).tolist())
    save(OUT/"report.json",report)

def verify():
    report=load(OUT/"report.json")
    train=load(OUT/"train.json")
    assert report["train"]==sha(OUT/"train.json") and report["code"]==sha(ROOT/"g14_eval.py")
    with np.load(OUT/"example.npz",allow_pickle=False) as ex:
        net=Forecast(OUT)
        np.testing.assert_allclose(net.raw(ex["x"]),ex["forecast"],atol=.0001)
    for base in ("ppo","vision"):
        sample=OUT/(base+".npz")
        assert report[base]["sha"]==sha(sample)
        with np.load(sample,allow_pickle=False) as f:z=dict(f)
        assert not set(z["board"])&set(train["boards"])
        for t,res in report[base]["estimates"].items():
            actual=evaluate(z,int(t),train["constant"])
            def check(a,b):
                if isinstance(a,dict):
                    assert set(a)==set(b)
                    for k in a:check(a[k],b[k])
                elif isinstance(a,list):
                    assert len(a)==len(b)
                    for i,v in enumerate(a):check(v,b[i])
                else:assert abs(a-b)<1.e-8
            check(actual,res)
    print("Verified G14")
if __name__=="__main__":
    import sys
    if len(sys.argv)==1:run()
    else:assert sys.argv[1:]==["--verify"]
    verify()
