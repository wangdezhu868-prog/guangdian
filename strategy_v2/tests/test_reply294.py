"""CPU-only decision invariants and evidence checks."""
import numpy as np
import pytest
from strategy_v2.reply294_policy import inputs,diagnose,alternatives,matrix,recommendations,utility,Planner
from strategy_v2.reply294_verify import network_checks
from strategy_v2.reply294_trial import MODEL,ROOT,LOCK,read,digest
from strategy_v2.reply294_metrics import assess
from strategy_v2.whole294_metrics import paired

def test_option_cost_of_waiting():
    q=np.array([[[0,.1,.12],[.09,.08,.06],[.13,.12,.10]],
                [[0,.02,.01],[.01,.16,.03],[.07,.06,.01]]])
    a,b,x=recommendations(q,np.ones(2,bool),False)
    assert a.tolist()==[0,1]
    assert b.tolist()==[2,1]
    np.testing.assert_allclose(x,[[0,-.03,.01],[0,.14,.05]])
def test_no_decision_on_expired_tracks():
    a,b,_=recommendations(np.arange(9,dtype=float).reshape(1,3,3),np.zeros(1,bool),False)
    assert not a[0] and not b[0]
def test_redundant_final_columns():
    a=np.arange(18).reshape(2,3,3)
    q=matrix(a,True)
    np.testing.assert_allclose(q[:,:,0],q[:,:,2])
    c,b,v=recommendations(q,np.array([True,False]),True)
    assert c.tolist()==[2,0] and b.tolist()==[0,0]
def test_relative_scores():
    a=np.array([[0,1,2],[.25,.11,.12],[0.,0.,0.]])[None]
    assert np.allclose(matrix(a+2.,False),matrix(a,False))
    assert np.allclose(alternatives(a+2.,False),alternatives(a,False))
    block=np.broadcast_to(np.eye(5)[2],(1,3,3,5))
    q=utility({"gain":block,"risk":np.ones((1,3,3))},"gain")
    np.testing.assert_allclose(q,-.15)
def test_invalid_q():
    with pytest.raises(ValueError):recommendations(np.full((1,3,3),np.nan),np.array([True]),False)
def test_split_and_hash():
    v=read(MODEL/"data.json")
    assert v["lock"]==digest(LOCK)
    assert len(v["boards"])==len(set(v["boards"]))==672
    assert v["train"]+v["val"]==v["n"]
    for seed,_,count in read(LOCK)["sets"].values():
        assert not set(v["boards"])&set(range(seed,seed+count))
def load_sample():
    with np.load(MODEL/"full_check.npz",allow_pickle=False) as z:return dict(z)
def test_prior_independence_and_mask():
    info=network_checks()
    assert info["blind"]["direct_change"]==0 and info["full"]["direct_change"]>0
def test_invalid_joint_rejected():
    v=load_sample()
    diagnose(v)
    v["joint"]=np.roll(v["joint"],5,axis=-1)
    with pytest.raises(ValueError):diagnose(v)
def test_future_block():
    s=load_sample()
    inputs(s)
    s["h"][0,16]=0.
    s["h"][0,13:16]=[0.,1.,0.]
    with pytest.raises(ValueError):inputs(s)
@pytest.mark.parametrize("field",["x","p","h","past"])
def test_nonfinite(field):
    s=load_sample()
    s[field].flat[0]=np.nan
    with pytest.raises(ValueError):inputs(s)
def test_action_threshold():
    q=np.zeros((2,3,3));q[0,1,2]=.025;q[1,1,2]=.02501
    assert recommendations(q,np.ones(2,bool),False)[0].tolist()==[0,1]
def test_permutation():
    old=ROOT/"results/reserve/model"
    if not (old/"back_greedy.npz").exists():old=ROOT.parent/"models/reserve"
    full=Planner(MODEL,old)
    d=inputs(load_sample())
    for late in (False,True):
        use=(d["h"][:,-1]==late)
        assert use.any()
        z={k:v[use] for k,v in d.items()}
        a,_=full.run(z,late)
        b,_=full.run(dict(z,p=z["p"][:,::-1]),late)
        for k in ("joint","turn","gain","risk","effect","movement"):
            np.testing.assert_allclose(a[k],b[k],atol=.00003)
