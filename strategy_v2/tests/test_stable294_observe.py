"""CPU dry checks for telemetry and the observational heads."""
import numpy as np
import pytest
from strategy_v2.stable294_routes_data import FOLDER,target,nearest
from strategy_v2.stable294_routes import Routes,check
from strategy_v2.stable294_far import Estimate,verify
from strategy_v2.stable294_stress import perturb
from strategy_v2.stable294_data import MODEL,IN

@pytest.fixture
def data():
    with np.load(MODEL/"history_test.npz") as h:return {k:h[k] for k in IN}

def test_path_labels_are_strictly_future_and_require_visibility():
    x=np.zeros((1,15,58),"f")
    x[:,:,2]=np.arange(15)/30
    x[:,:,6]=1.
    x[:,7,6]=0.
    pos,fut,ok=target(x)
    assert ok[0].tolist()==[True,True,False,True,True]
    np.testing.assert_allclose(fut[0,0,:,0],[.2,.5,1.],atol=1.e-6)
    centers=fut[0,:2].copy()
    assert nearest(centers,centers).tolist()==[0,1]

def test_update_reject_clock_gaps_and_clear_memory():
    with np.load(FOLDER/"sample.npz") as z:v=z["x"][0]
    d=Routes()
    r=d.update(0,v[0])
    assert r["fresh"] and len(r["routes"])==3
    assert sum(item["mass"] for item in r["routes"])<=1.00001
    assert d.last==0
    for wrong in (0,2,-1,161,False):
        with pytest.raises(ValueError):d.update(wrong,v[1])
    assert d.last==0
    bad=v[1].copy();bad[6]=0.
    assert not d.update(1,bad)["fresh"]
    d.reset();assert d.last is None and not d.state.any()
    assert r==d.update(0,v[0])
    bad[0]=np.nan
    with pytest.raises(ValueError):d.update(1,bad)
    assert d.last==0

def test_rnn_rollout():
    r=check()
    assert r["online_vs_batch"]<5.e-5

def test_remote_gate_distribution(data):
    verify();z=Estimate()
    arg={k:v[:1] for k,v in data.items()};late=bool(arg["h"][0,-1])
    r=z.report(arg,late)
    bins=r["points_p10_p50_p90"]
    assert sorted(bins)==bins and r["estimate_only"]
    assert 0<=r["p_at_least_four"]<=1
    with pytest.raises(ValueError):z.report(arg,not late)

def test_interface_offsets(data):
    backup={k:v.copy() for k,v in data.items()}
    u=perturb(data,"cam_y20")
    np.testing.assert_array_equal(u["x"],data["x"])
    ok=data["p"][:,:,13]>0
    assert ok.any()
    np.testing.assert_allclose((u["p"][:,:,1]-data["p"][:,:,1])[ok],.02,atol=1.e-6)
    np.testing.assert_allclose((u["p"][:,:,3]-data["p"][:,:,3])[ok],.01,atol=1.e-6)
    w=perturb(data,"rad_x-50")
    v=w["x"]
    np.testing.assert_array_equal(w["p"],data["p"])
    np.testing.assert_allclose(v[:,:,58:],v[:,:,:8]-v[:,0:1,:8])
    for k in backup:np.testing.assert_array_equal(backup[k],data[k])
    with pytest.raises(ValueError):perturb(data,"bad")
