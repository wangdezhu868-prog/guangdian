"""Read-only CPU checks of gate timing, branch memory and existing controller interfaces."""
from unittest.mock import patch
import numpy as np

from strategy_v2 import finish294_trial as study
from strategy_v2.finish294_eval import render
from strategy_v2.shift294_check import synthetic,fixture


def local():
    n = 576
    ids = np.arange(n)%3
    enabled = np.arange(n)%2==1
    blind_actions = np.column_stack((enabled*3,np.zeros(n,int),np.full(n,4)))
    i = np.arange(n)
    def which(x):
        return (36,60,90).index(round(120.*float(x[0,-1,20])))
    def fake_cart(x,plan,method):
        if which(x)!=0 or method!="cart":
            raise ValueError("CART selected twice")
        return ids
    def fake_gate(x,plan,method):
        if method!="blind":
            raise ValueError("wrong model")
        return blind_actions[:,which(x)]
    def fake_options(x,plan):
        t = which(x)
        return np.column_stack((np.zeros(n,int),np.full(n,1+t),np.full(n,4-t)))
    def frame(t):
        x = np.zeros((n,11,58),"f")
        x[:,:,20] = (t+np.arange(-10,1)*.6)/120.
        x[:,:,6] = 1.
        return x,np.zeros((n,16),"f")
    memory = study.Memory(fake_options,fake_cart,fake_gate)
    try:
        memory(*frame(60))
    except ValueError:
        pass
    else:
        raise AssertionError("unordered observation accepted")
    for rep in range(4):
        ids = (ids+1)%3
        enabled = ~enabled
        blind_actions[:,0] = enabled*3
        for t,second in enumerate((36,60,90)):
            x,plan = frame(second)
            q = memory(x,plan)
            np.testing.assert_array_equal(q[:,0],0)
            np.testing.assert_array_equal(q[:,1],fake_options(x,plan)[i,ids])
            np.testing.assert_array_equal(q[:,2],np.where(enabled,blind_actions[:,t],0))
    memory.check(4)


def verify():
    local()
    base,metric = study.base,study.metric
    old = base.OUT
    names = metric.ARMS
    # Use only historical tapes to verify inference, without looking at outcomes.
    location = old/"fixed/play.npz"
    with np.load(location,allow_pickle=False) as src:
        x,plan,prior = [src[k][:,0] for k in ("x","plan","proposed")]
    if not (np.isfinite(x).all() and np.isfinite(plan).all()):
        raise ValueError("bad reference tape")
    with study.bound() as memory:
        if base.OUT!=study.OUT or metric.OUT!=study.OUT:
            raise ValueError("archive binding")
        # Verify that fresh worker checksum evaluation also works inside the binding.
        study.protocol()
        if study.SEAL.exists() and study.read(study.SEAL)!=study.seal():
            raise ValueError("in-worker seal mismatch")
        with patch.object(metric,"ARMS",names):
            synthetic()
        sample,gold = fixture()
        proof = metric.inspect("fixed",sample)
        proof.update(cart=[384,0,0],blind_open=0,blind_closed=384,
                     blind_late_after_closed=0,gold_invalid=0)
        z = metric.outcomes(sample,gold)
        r = metric.table([z])
        if set(r["arms"])!=set(study.ARMS[:3]):
            raise RuntimeError("controller label mismatch")
        text = render(dict(primary=r,selfplay=r,regulation=r,fixed=r,noise=r,promote={},
                           proof={"fixed":proof}))
        assert "CART" in text
        for tag,(seed,_,count) in study.SETS.items():
            d = base.layout(tag)
            np.testing.assert_array_equal(np.unique(d["board"]),seed+np.arange(count))
            np.testing.assert_array_equal(np.bincount(d["repeat"]),[192]*3)
        ids = study.predict(x[:,0],plan[:,0],method="cart")
        gate = study.blind(x[:,0],plan[:,0],"blind")>0
        # Changing row order between slots must not leak the prior slot's memory.
        for rep in range(2):
            idx = np.arange(len(x))[::1 if rep==0 else -1]
            for t in range(3):
                a,b = x[idx,t],plan[idx,t]
                got = base.decide(a,b)
                b_req = study.blind(a,b,"blind")
                np.testing.assert_array_equal(got[:,1],prior[idx,t,ids[idx]])
                np.testing.assert_array_equal(got[:,2],np.where(gate[idx],b_req,0))
        memory.check(2)
    if base.OUT!=old or metric.OUT!=old or base.decide is not study.SHIFT_PROPOSE:
        raise ValueError("binding leaked across jobs")
    print("finish294 CPU memory, rewind, archive and old-batch routing checks passed",flush=True)
