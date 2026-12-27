"""CPU-only invariants. No new-board verification inputs or simulation calls."""
import numpy as np
import pytest
from strategy_v2.watch_alt import Conservative,features,gate,decide
from strategy_v2.watch_alt_data import ALT,split,linked,status,load,join
import os
from unittest.mock import patch
# The frozen, CPU-only analysis entry points restrict threads/CUDA at import.
# Restore the parent process environment after collecting these tests.
with patch.dict(os.environ):
    from strategy_v2.watch_alt_fit import choose
    from strategy_v2.watch_alt_check import comparison


def rows(count=4):
    x=np.zeros((count,171,58),np.float32)
    x[:,:,20]=np.arange(171)*.6/120.
    x[:,-1,6]=1.
    x[:,-1,13]=.75
    return x


def test_raw_features_only_and_history():
    x=rows()
    a=features(x)
    x[0,120,16]=.8
    b=features(x)
    assert np.array_equal(a[1:],b[1:]) and not np.array_equal(a[0],b[0])
    assert a.shape==(4,294)
    assert np.array_equal(features(x[:,:100]),features(rows()[:,:100]))


def test_original_guard_is_always_required():
    x=rows()
    x[0,-1,13]=np.float32(.14)
    x[1,-1,6]=0
    phase=np.array([8,8,0,8])
    eligible=gate(x,phase)
    assert eligible.tolist()==[False,False,False,True]
    q=np.tile([.8,.1,.1],(4,1))
    assert decide(q,q,eligible,.25).tolist()==[0,0,0,1]
    assert not decide(q,q[:,::-1],eligible,.25).any()


def test_threshold_selection_and_empty_constraint():
    a=np.asarray([[.95,0,.05],[.90,0,.10],[.80,0,.20],[.56,0,.44],[.58,.1,.32]])
    y=np.array([0,0,0,0,2])
    cut,grid=choose(a,a,np.ones(5,bool),y)
    chosen=next(row for row in grid if row["cut"]==cut)
    assert chosen["released_status"]==[3,0,0]
    assert chosen["retained_behind_fraction"]==.75
    assert choose(a,a,np.ones(5,bool),np.ones(5,int))[0]==0.


def test_complete_layout_isolation():
    d=dict(board=np.repeat([18100005,18100006],3),ok=np.ones((6,4),bool))
    d["ok"][1,2]=False
    d["ok"][3,0]=False
    train,val=split(d)
    assert train.tolist()==[False,False,False,False,True,True]
    assert val.tolist()==[True,False,True,False,False,False]
    assert status(np.array([[1,2],[2,2],[3,2]])).tolist()==[0,1,2]


def test_shared_gold_invalid_and_selfplay():
    d=dict(role=np.array([0,3,7,8]),ok=np.ones((4,4),bool),side=np.array([0,1,0,0]),
           outcome=np.tile([1,2,0,1],(4,1)))
    valid,wins=linked(d,np.array([True,True,False]),np.array([0,0,0]))
    assert wins[0].tolist()==[True,True,False,True]
    assert wins[1].tolist()==[False,True,False,False]
    assert valid[2].tolist()==[False,True,True,False]
    assert valid[3].all() and not wins[3,0] and not wins[3,3]


def test_paired_arm_selection_and_missing_bound():
    n=6
    d=dict(board=np.array([18200000]*3+[18210000]*3),eligible=np.ones(n,bool),
           valid=np.ones((n,5),bool),action=np.tile([0,1,2,0,1],(n,1)),
           option=np.tile([-1,2,1,-1,1],(n,1)),status=np.ones((n,171),int),
           outcome=np.tile([2,0,1,2,0],(n,1)),alerts=np.zeros((n,5),bool))
    d["win"]=d["outcome"]==2
    d["valid"][0,0]=False
    d["valid"][1,4]=False
    result=comparison(d,np.ones(n,bool),np.zeros(n,int))
    assert result["n"]==5 and result["effects"]["stat_probe_win"]["net"]==5
    assert result["effects"]["worst_lower"]["net"]==5
    assert result["effects"]["worst_upper"]["net"]==6


@pytest.mark.skipif(not (ALT/"fit.json").exists(),reason="requires frozen model")
def test_exported_active_bad_clock_and_no_score_dependency():
    bot=Conservative()
    x=rows()
    q=bot.propose(x,np.full(len(x),8))
    assert np.allclose(q["status"].sum(1),1.)
    assert q["probe"].shape==(4,)
    bad=x.copy()
    bad[:,90,20]=0
    with pytest.raises(ValueError): bot.predict(bad)
    with pytest.raises(ValueError): bot.predict(x.astype(np.float64))
    with pytest.raises(ValueError): bot.predict(x[:,:170])
    bad=x.copy()
    bad[0,6,22]=np.nan
    with pytest.raises(ValueError): bot.predict(bad)


@pytest.mark.skipif(not (ALT/"fit.json").exists(),reason="requires frozen model")
def test_all_validation_gate_matches_and_decisions_stable():
    d=join(load("train"),load("random"))
    _,v=split(d)
    x=d["x"][v]
    bot=Conservative()
    z=bot.propose(x,d["stage"][v])
    assert np.array_equal(z["eligible"],d["eligible"][v])
    assert not ((z["probe"]>0)&~d["eligible"][v]).any()
    assert z["probe"].sum()==bot.info["trigger"]["probes"]["stat"]["attempt"]
    row=bot.propose(x[:1],d["stage"][v][:1])
    np.testing.assert_allclose(row["status"],z["status"][:1],atol=1.e-10)


@pytest.mark.skipif(not (ALT/"fit.json").exists(),reason="requires frozen model")
def test_holdout_schema_with_synthetic_gold_and_gru_inputs():
    """No holdout file is needed. Construct a known paired-gold contrast."""
    from strategy_v2.watch_alt_check import evaluate
    n=20
    x=rows(n)
    d=dict(board=np.repeat([18200000,18210000],10),role=np.tile(np.arange(10),2),
           eligible=np.ones(n,bool),side=np.arange(n)%2,stage=np.full(n,8),x=x,
           ok=np.ones((n,5),bool),action=np.tile([0,1,2,0,1],(n,1)),
           option=np.tile([-1,2,1,-1,1],(n,1)),status=np.ones((n,171),int),
           outcome=np.tile([1,0,0,1,1],(n,1)),alerts=np.zeros((n,5),bool),
           p_status=np.tile([.2,.1,.7],(n,1)),veto=np.zeros(n,int))
    ext=d["role"]<8
    d["valid"],d["win"]=linked(d,np.ones(ext.sum(),bool),d["side"][ext])
    result=evaluate(d,Conservative())
    assert result["primary"]["n"]==16
    assert result["primary"]["policies"]["read"]["win"]==16
    assert result["primary"]["policies"]["probe"]["win"]==0
    assert result["primary"]["effects"]["gru_probe_win"]["pp"]==100.
    assert result["selfplay_regular_only"]["policies"]["read"]["win"]==0
