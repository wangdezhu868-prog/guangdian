import numpy as np
import pytest
from strategy_v2.stable294_policy import decide,goodness,accept,diagnose,arguments,Ensemble
from strategy_v2.stable294_data import MODEL,IN,OUTPUT
from strategy_v2.stable294_tree import fit,predict

@pytest.fixture(scope="module")
def fixture():
    with np.load(MODEL/"history_test.npz") as s:return dict(s)

def test_sealed_marginals_and_pair_identity(fixture):
    y={k:fixture[k].copy() for k in OUTPUT}
    diagnose(y)
    y["prob_turn"][0,0,0,0]=float("nan")
    with pytest.raises(ValueError):diagnose(y)
    y["prob_turn"]=fixture["prob_turn"].copy()
    y["prob_turn"][1,1,1,1]=.3 if y["prob_turn"][1,1,1,1]<.2 else .1
    with pytest.raises(ValueError):diagnose(y)

def test_gate_must_beat_both_and_not_increase_risk():
    p=np.zeros((6,2,3,3),float);p[:,:,1,0]=.05
    p[0,1,1,0]=.025
    p[1,1,1,0]=.02
    p[2,0,1,0]=0.
    a=np.zeros_like(p);a[3,1,1,0]=.01
    old=np.array([0,0,0,0,0,0]);proposed=np.array([1,1,1,1,1,0])
    ok=np.array([True]*5+[False])
    np.testing.assert_array_equal(accept(p,a,old,proposed,ok),[0,0,0,0,1,0])
    np.testing.assert_array_equal(accept(p,a,old,proposed,ok,False),[1,1,0,0,1,0])
    proposed[-1]=1
    with pytest.raises(ValueError):accept(p,a,old,proposed,ok)
    proposed[-1]=3
    with pytest.raises(ValueError):accept(p,a,old,proposed,ok)

@pytest.mark.parametrize("is_late",[False,True])
def test_no_information_from_future_or_invalid_data(fixture,is_late):
    group=fixture["h"][:,-1]==int(is_late)
    x={k:fixture[k][group].copy() for k in IN}
    assert len(x["x"])
    args=arguments(x,is_late)
    with pytest.raises(ValueError):arguments(x,not is_late)
    for invalid in (x["long"][:,:34],x["long"].astype(float),x["long"]*np.float32("nan")):
        with pytest.raises(ValueError):arguments(dict(x,long=invalid),is_late)
    model=Ensemble()
    y=model.run(args,is_late)
    h=x["h"].copy();h[:,:10]=h[::-1,:10]
    rev=model.run(dict(args,h=h,x=x["x"][::-1],p=x["p"][::-1]),is_late)
    for k in ("intent","prior"):np.testing.assert_array_equal(y[k],rev[k])
    ok=np.zeros(len(h),bool)
    for v in decide(y,np.zeros(len(ok),int),ok,is_late).values():
        assert not np.any(v[0])
    scores=goodness(y,is_late)[0]["free_net"]
    if is_late:
        assert np.array_equal(scores[:,:,:,0],scores[:,:,:,2])
    else:
        assert not np.array_equal(scores[:,:,:,0],scores[:,:,:,2])

def test_depth_two_welfare_xor_matches_enumeration():
    # A greedy first split is useless. A global two-level search should still find the XOR.
    a=np.tile([True,True,False,False],16)
    b=np.tile([True,False,True,False],16)
    c={"a":a,"b":b}
    target=np.where(a==b,1,2)
    pay=np.zeros((len(a),4),int)
    pay[np.arange(len(a)),target+1]=5
    t=fit(c,pay,4)
    assert t["gain40"]==5*len(a)
    old=np.ones(len(a),int)
    np.testing.assert_array_equal(predict(c,old,np.ones(len(a),bool),t),target)
    np.testing.assert_array_equal(predict(c,old,np.zeros(len(a),bool),t),np.zeros(len(a),int))
    assert fit(c,pay,len(a))["gain40"]==5*len(a)//2
    assert fit(c,0*pay,1)["action"]=="whole"
    with pytest.raises(ValueError):fit(c,pay*.1,2)

def test_signed_utility_is_relative_to_continuation(fixture):
    vals,pair,alarm=goodness(fixture,False)
    for v in (*vals.values(),pair,alarm):
        assert (v[:,:,0,0]==0.).all()
    diff=vals["without_response_cost"]-vals["free_net"]
    assert np.all(diff>=-1.e-6)
    assert np.max(abs(diff[:,:,0]))<1.e-6
