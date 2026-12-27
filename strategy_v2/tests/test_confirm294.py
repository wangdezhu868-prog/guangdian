"""Behavioral unit tests for the gate flags and after-fit observer, no historical outcomes required."""
import numpy as np
import pytest
from strategy_v2.confirm294_cal import design,apply,read,digest,CAL
from strategy_v2.confirm294_view import feedback
from strategy_v2.confirm294_eval import choose
from strategy_v2 import confirm294 as trial

def test_lineage():
    assert trial.protocol()==read(trial.LOCK)
    cal=read(CAL)
    assert cal["trial"]==digest(trial.LOCK)
    for model in cal["models"].values():
        for s,_,n in trial.SETS.values():
            assert not set(range(s,s+n))&set(model["boards"])

@pytest.mark.parametrize("bad",[np.nan,np.inf,-.01,1.2])
def test_check_nonprobability(bad):
    with pytest.raises(ValueError):design([[.2,bad]],[[.2,.4]])

def test_calibrator():
    v=np.array([[.24,.76],[0.,1.]])
    q=apply(dict(coef=[1.,0.,0.],intercept=0.),v,v)
    np.testing.assert_allclose(q,v.clip(.0001,.9999))
    assert np.array_equal(design(v,v)[:,:,2],[[0,1],[0,1]])
    with pytest.raises(ValueError):design(v,v[:1])

def test_no_oracle():
    def block(n):
        return dict(x=np.zeros((n,11,66),"f"),p=np.zeros((n,32,14),"f"),h=np.zeros((n,17),"f"),
                    legal=np.ones(n,bool))
    mid=block(6);late=block(18)
    before=choose(mid,late)
    for obj in (mid,late):
        obj.update(returns=np.nan,score=np.nan,pair=None,risk=None,board=None,role=-1)
    assert all(np.array_equal(x,y) for x,y in zip(before,choose(mid,late)))
    mid["legal"][:]=False;late["legal"][:]=False
    assert (choose(mid,late)[0]==0).all()

def test_three_second_sibling_not_future():
    n=2
    d=dict(side=np.arange(n),role=np.zeros(n),board=np.arange(n),win=np.zeros((n,10)),first_act=np.array([1,0]),
           valid=np.ones((n,10),bool),ready=np.ones((n,10),bool),mid_ready=np.ones((n,3),bool),
           mid_mm=np.zeros((n,3,10,68),int),mm=np.zeros((n,10,15,68),int))
    z=dict(greedy=np.array([4,6]),mid_pair_label=np.zeros((n,3,3),int),late_pair_label=np.zeros((n*3,3,3),int),
           mid_change=np.zeros((n,3,3)),late_change=np.zeros((n*3,3,3)))
    # A red car pulls the white car outside its goal in the first window. A different parent is irrelevant at 111.
    d["mid_mm"][0,0,4,2:4]=[2600,700];d["mid_mm"][0,1,4,2:4]=[2599,700]
    d["mm"][0,0,4,2:4]=[2610,800]
    d["mm"][0,3,4,2:4]=[2450,780];d["mm"][0,4,4,2:4]=[2610,800]
    d["mid_mm"][1,0,4,:2]=[401,900];d["mid_mm"][1,2,4,:2]=[400,900]
    z["late_pair_label"][1,1,1]=11
    out=feedback(d,z)
    assert out["mid_depart"].tolist()==[True,False] and out["mid_returned"].tolist()==[False,True]
    assert out["late_returned"].tolist()==[True,False] and out["late_turn"].tolist()==[True,False]
    assert out["late_dist"].tolist()==pytest.approx([np.hypot(160,20),0])
    assert out["drivenhome"].tolist()==[True,False]
