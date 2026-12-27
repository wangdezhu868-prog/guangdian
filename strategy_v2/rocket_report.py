"""Independent CPU holdout scoring. Predictions are made before touching role labels."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
from time import perf_counter
from pathlib import Path
import numpy as np
from strategy_v2.rocket_core import SRC,ROOT,OUT,TICKS,digest,read,save,Style


def baseline(tape,path):
    import onnxruntime as ort
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),opt,providers=["CPUExecutionProvider"])
    # The reply blend consumes prior; the style branch has no edge from it.
    prior=np.zeros((1,6,3,13),np.float32)
    result=[]
    indices=set(t//2 for t in TICKS)
    for seq in tape:
        h=np.zeros((2,1,64),np.float32)
        c=np.zeros_like(h)
        pred=[]
        for i,frame in enumerate(seq):
            q,h,c=session.run(["style","hn","cn"],dict(frame=frame[None],h=h,c=c,prior=prior))
            if i in indices:
                pred.append(q[0])
        result.append(pred)
    return np.asarray(result,dtype=float)


def metrics(pred,labels,payoff,fresh):
    p=pred.argmax(-1)
    n=p.size
    value=pred@payoff
    choose=value<0.
    expected=np.maximum(value,0.)
    actual=payoff[labels]
    events=np.arange(len(pred))[:,None]
    when=np.arange(len(TICKS))[None,:]
    return dict(total=n,correct=int((p==labels).sum()),accuracy=float((p==labels).mean()),
        top2=float((pred.argsort(-1)[:,:,-2:]==labels[...,None]).any(-1).mean()),
        nll=float(-np.log(pred[events,when,labels].clip(1e-15)).mean()),
        brier=float(((np.eye(8)[labels]-pred)**2).sum(-1).mean()),
        confusion=np.bincount((8*labels+p).ravel(),minlength=64).reshape(8,8).tolist(),
        by_time_s={str(round(t*.15,1)):dict(accuracy=float((p[:,i]==labels[:,i]).mean()),
                   read=int(choose[:,i].sum()),gain=int((~choose[:,i]).sum()),
                   mean_expected_gain_minus_read=float(value[:,i].mean())) for i,t in enumerate(TICKS)},
        switch=dict(gain=int((~choose).sum()),read=int(choose.sum()),read_distinct_games=int(choose.any(1).sum()),
           read_among_fresh=int((choose&fresh).sum()),fresh=int(fresh.sum()),
           read_counts_by_actual_role=np.bincount(labels[choose],minlength=8).tolist(),
           read_when_true_payoff_negative=int((choose&(actual<0)).sum()),
           negative_count=int((actual<0).sum()),mean_predicted_margin=float(value.mean()),
           margin_quantiles=np.quantile(value,[0,.05,.25,.5,.75,.95,1]).tolist(),
           predicted_selected_over_read=float(expected.mean()),
           predicted_selected_over_gain=float((expected-value).mean()),
           proxy_true_role_over_read=float((~choose*actual).mean()),
           proxy_true_role_over_gain=float((-1.*choose*actual).mean())))


def interval(diff,boards):
    rng=np.random.default_rng(9888)
    boot=0.
    for d in np.unique(boards//10000):
        ids=np.unique(boards[boards//10000==d])
        means=np.asarray([diff[boards==b].mean() for b in ids])
        boot=boot+means[rng.integers(0,len(ids),(16384,len(ids)))].mean(1)/2
    return np.percentile(boot,[2.5,97.5]).tolist()


def main():
    src=read(OUT/"source.json")
    lock=read(OUT/"lock.json")
    assert lock["source"]==digest(OUT/"source.json")
    assert lock["route"]==digest(SRC/"model"/"route.json")
    assert lock["fit"]==digest(ROOT/"rocket_fit.py") and lock["core"]==digest(ROOT/"rocket_core.py")
    earlier=read(SRC/"model"/"holdout.json")
    assert earlier["policy_hash"]==lock["route"]
    for key in ("train","val","holdout"):
        assert src["hashes"][key]==digest(OUT/(key+".npz"))
    with np.load(OUT/"holdout.npz",allow_pickle=False) as h:
        x=h["x"]
        assert (h["split"]==7).all()
        model=Style()
        pred=np.empty((len(x),7,8))
        times=[]
        for i,seq in enumerate(x):
            for j,tick in enumerate(TICKS):
                start=perf_counter()
                pred[i,j],_,_=model(seq[:tick//2+1],tick)
                times.append(1000*(perf_counter()-start))
        path=SRC/"model"/"adapt.onnx"
        assert digest(path)==read(SRC/"model"/"route.json")["onnx"]
        old=baseline(x,path)
        labels=np.broadcast_to(h["role"][:,None],pred.shape[:2])
        boards=h["board"]
        fresh=x[:,h["end"],6]>.5
    assert np.unique(boards).size==8 and labels.size==earlier["n"]
    for side in pred,old:
        assert side.shape==(*labels.shape,8) and np.allclose(side.sum(-1),1.)
    correct=lambda probs:(probs.argmax(-1)==labels).astype(float)
    a,b=correct(pred),correct(old)
    reward=lambda probs:-1.*((probs@model.payoff)<0)*model.payoff[labels]
    results=dict(boards=np.unique(boards).tolist(),roles=model.roles,prior_payoff=model.payoff.tolist(),
        source=digest(OUT/"lock.json"),report=digest(Path(__file__)),old_hash=digest(path),
        rocket=metrics(pred,labels,model.payoff,fresh),adapt=metrics(old,labels,model.payoff,fresh),
        inference_ms=np.percentile(times,[50,95,99]).tolist(),
        parameters_bytes=sum((OUT/p).stat().st_size for p in lock["artifacts"]),
        delta=dict(accuracy=float((a-b).mean()),ci=interval(a-b,boards),
          rocket_only=int((a>b).sum()),adapt_only=int((a<b).sum()),
          payoff_proxy=float((reward(pred)-reward(old)).mean()),
          payoff_ci=interval(reward(pred)-reward(old),boards)),
        per_board=[dict(seed=int(k),rocket_correct=int(a[boards==k].sum()),
                   lstm_correct=int(b[boards==k].sum())) for k in np.unique(boards)],
        limits="Read counts are offline switch profile selections at 7 observed checkpoints. No executor boundary state or closed-loop matches. Historical payoff proxies do not equal new game wins.")
    assert results["adapt"]["confusion"]==earlier["confusion"]
    # Runtime measurements vary; freeze the first observation for subsequent checks.
    dst=OUT/"report.json"
    if dst.exists():
        results["inference_ms"]=read(dst)["inference_ms"]
    save(dst,results)
    np.savez(OUT/"predictions.npz",rocket=pred,adapt=old,boards=boards,role=labels[:,0],ticks=TICKS)
    for k in ("rocket","adapt"):
        print(k,results[k]["accuracy"],results[k]["nll"],results[k]["switch"])
    print(results["delta"],results["inference_ms"])


if __name__=="__main__":
    main()
