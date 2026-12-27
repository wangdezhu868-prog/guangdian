"""Reconstruct the frozen Ridge policy on training data. Validate every recorded prediction."""
import argparse
from time import perf_counter_ns
from strategy_v2 import end_alt as experiment
from strategy_v2.end_alt_live import RidgePolicy
import numpy as np
import torch
from sklearn.linear_model import Ridge

experiment.np=np
experiment.torch=torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def coefficients(x,w):
    x=x.reshape(-1,x.shape[-1]).astype(np.float64)
    w=w.reshape(-1,3).astype(np.float64)
    mu=x.mean(0)
    scale=x.std(0).clip(min=.035)
    net=Ridge(alpha=.3*len(x),solver="cholesky").fit((x-mu)/scale,w[:,1:]-w[:,:1])
    W=net.coef_.T/scale[:,None]
    return W,net.intercept_-mu@W


def export(dst):
    e=experiment
    assert e.plan()==e.read(e.ALT/"plan.json")
    report=e.read(e.ALT/"report.json")
    assert report["plan"]==e.digest(e.ALT/"plan.json")
    assert report["decisions"]==e.digest(e.ALT/"decisions.npz")
    with np.load(e.ALT/"decisions.npz",allow_pickle=False) as z:
        log=dict(z)
    trees=[e.verify(k) for k in e.DOMAINS]
    d={k:np.concatenate([t[k] for t in trees]) for k in trees[0]}
    assert np.array_equal(log["board"],d["board"]) and np.array_equal(log["ok"],d["ok"])
    train=(d["board"]%10<7)&d["ok"]
    assert (log["ridge_oof"][~train]==-1).all()
    selected=log["ridge_oof"][train]
    assert np.isin(selected,[0,1,2]).all()
    wins=d["points"][train]==1.
    targets=np.take_along_axis(wins,selected[...,None],axis=-1)[...,0]
    M0,c0=coefficients(e.features(d["x"][train]),targets)
    M1,c1=coefficients(e.features(d["y"][train]),wins)
    dst.mkdir(exist_ok=True,parents=True)
    path=dst/"ridge.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,W=np.stack([M0,M1]),b=np.stack([c0,c1]),version=1,cut=e.CUT,ticks=[680,740])
    policy=RidgePolicy(path)
    proof=dict(source=e.digest(e.ALT/"report.json"),script=e.digest(e.Path(__file__)),
        inference=e.digest(e.ROOT/"end_alt_live.py"),weights=e.digest(path),size_bytes=path.stat().st_size,
        params=policy.weights.size+policy.bias.size,training_rows=int(train.sum()),cut=policy.cut,steps=[])
    for j,(key,name) in enumerate([("x","first"),("y","second")]):
        x=d[key]
        adv=log["ridge_adv"+str(1+j)]
        ref=log["ridge_"+name]
        predicted=policy.advantage(j,x)
        actions=policy(j,x)
        test_torch=policy.tensor(j,torch.from_numpy(x)).numpy()
        err=float(np.abs(adv-predicted).max())
        assert err<1.e-10 and np.array_equal(actions,ref) and np.array_equal(test_torch,ref)
        arr=x.reshape(-1,429)
        # Check actual one-vector inference, bad inputs and wrong-stage protection.
        start=perf_counter_ns()
        single=np.asarray([policy(j,row).item() for row in arr])
        elapsed=perf_counter_ns()-start
        assert np.array_equal(single,ref.ravel())
        bad=arr[:6].copy()
        bad[:,10]=np.nan
        for wrong in [bad,arr[:6]]:
            step=j if wrong is bad else 1-j
            assert (policy(step,wrong)==0).all()
            assert (policy.tensor(step,torch.from_numpy(wrong))==0).all()
        proof["steps"].append(dict(stage=j,raw_inputs=len(arr),max_abs_error=err,
             numpy_mismatch=0,numpy_single_mismatch=0,torch_cpu_mismatch=0,
             local_single_us=round(elapsed/len(arr)/1e3,4)))
    e.write(dst/"export.json",proof)
    print(proof)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=experiment.Path,default=experiment.ALT)
    export(cli.parse_args().out)
