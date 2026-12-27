"""CPU NumPy audit of partition, no-future-input, PPV geometry and switch parity."""
from itertools import combinations
import numpy as np
import pytest
from strategy_v2.rocket_core import OUT,TICKS,Style,read,prefix,convolution,feature,digest


@pytest.fixture(scope="module")
def model():
    return Style()


def test_disjoint_and_grouped():
    pools=[]
    source=read(OUT/"source.json")
    for name,count,split in (("train",48,range(6)),("val",8,[6]),("holdout",8,[7])):
        p=OUT/(name+".npz")
        assert digest(p)==source["hashes"][name]
        with np.load(p) as f:
            assert set(f.files)=={"x","end","role","board","split"}
            assert (2*f["end"]).tolist()==list(TICKS)
            boards=set(f["board"])
            assert len(boards)==count and all(not boards&prev for prev in pools)
            assert np.isin(f["split"],list(split)).all()
            assert np.array_equal(f["split"],(f["board"]-16700000)%8)
            for b in boards:
                assert np.array_equal(np.bincount(f["role"][f["board"]==b]),np.full(8,2))
            pools.append(boards)


@pytest.mark.parametrize("tick",TICKS)
def test_future_is_inaccessible(model,tick):
    with np.load(OUT/"holdout.npz") as d:
        x=d["x"][0]
    n=tick//2+1
    pred=model(x[:n],tick)
    edited=np.concatenate((x[:n],np.full((500,32),np.nan)))
    assert np.array_equal(model(edited,tick)[0],pred[0])
    assert np.array_equal(prefix(x,tick)[-1],x[n-1])
    with pytest.raises(ValueError):
        model(x[:n-1],tick)
    with np.load(OUT/"predictions.npz") as results:
        np.testing.assert_allclose(pred[0],results["rocket"][0,TICKS.index(tick)],atol=1e-10)
    with np.load(OUT/"train.npz") as d:
        train=d["x"][:,:n].astype(np.float64)
    np.testing.assert_allclose(model.models[tick]["mean"],train.mean((0,1)),atol=1e-10)
    np.testing.assert_allclose(model.models[tick]["scale"],train.std((0,1)).clip(.075),atol=1e-10)


def test_reference_kernel_and_positive_proportion(model):
    m=model.models[TICKS[0]]
    x=np.random.default_rng(394).normal(size=(68,32))
    out=feature(x,m)
    z=(x-m["mean"])/m["scale"]
    assert len(out)==5040
    assert set(tuple(np.flatnonzero(v==2)) for v in m["weight"])==set(combinations(range(9),3))
    for k in range(0,len(m["step"]),13):
        d=m["step"][k]
        kernel=np.zeros(8*d+1)
        kernel[::d]=m["weight"][k]
        cols=m["channel"][k]
        summed=z[:,cols[cols>=0]].sum(1)
        mode="valid" if m["pad"][k] else "same"
        r=np.correlate(summed,kernel,mode)
        lo,hi=m["offset"][k:k+2]
        np.testing.assert_allclose((r[:,None]>m["bias"][lo:hi]).mean(0),out[lo:hi])


def test_existing_switch_agrees_at_all_individual_probes(model):
    from strategy_v2.adapt_plan import select
    report=read(OUT/"report.json")
    with np.load(OUT/"predictions.npz") as d:
        for name in ("rocket","adapt"):
            p=d[name].reshape(-1,8)
            n=len(p)
            profile=np.ones(n,int)
            choice,margin,override=select(np,profile,10.,np.zeros((n,7)),np.zeros((n,8)),np.zeros(n),
                       np.zeros((n,16)),p,np.zeros((n,6,3,12)),model.payoff,np.zeros(2))
            np.testing.assert_allclose(margin,p@model.payoff,atol=1e-10)
            assert not override.any()
            assert int((choice==0).sum())==report[name]["switch"]["read"]


def test_selection_criterion_and_paired_counts():
    lock=read(OUT/"lock.json")
    assert lock["winner"]==max(lock["grid"],key=lambda r:(r["accuracy"],-r["nll"]))
    r=read(OUT/"report.json")
    assert r["rocket"]["correct"]-r["adapt"]["correct"]==r["delta"]["rocket_only"]-r["delta"]["adapt_only"]
    assert sum(cell["rocket_correct"] for cell in r["per_board"])==r["rocket"]["correct"]
    assert sum(cell["lstm_correct"] for cell in r["per_board"])==r["adapt"]["correct"]
