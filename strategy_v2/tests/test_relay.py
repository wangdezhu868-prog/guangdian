"""Windowing, causal fusion, action lookup and probability checks."""
from pathlib import Path
import numpy as np
import pytest
from strategy_v2.relay_rules import align,choose,prior,release,LABELS,WIDTH,ARM_INDEX,utility
from strategy_v2.relay_live import Reaction
from strategy_v2.pulse_live import Pulse
from strategy_v2.pulse_data import ROOT,MODEL

def test_only_if_old_would_not_leave():
    x=np.zeros((9,171,58),np.float32)
    x[:,-1,6]=1.
    x[3,-1,13]=.3
    x[4,-1,12]=-.6
    s=np.full(9,8)
    s[1]=1
    ok=np.ones(9,bool)
    ok[0]=False
    v=np.array([[0,1],[0,1],[0,1],[0,1],[1,0],[2,1],[1,1],[-1,0],[-.4,-.3]])
    assert release(x,s,ok,v).tolist()==[0,0,2,1,1,0,0,0,0]

def test_children_are_local_to_entry():
    assert ARM_INDEX.tolist()==[[0,0,0],[1,4,5],[2,6,7]]
    q=np.arange(3)
    assert np.all(ARM_INDEX[q,0]==q)

def test_uncertainty_and_alert_can_abstain():
    y=[None]*9
    z=np.zeros((3,2,3,3))
    z[:,0,0,2]=.1
    z[:,0,0,0]=.9
    z[:,1,2,0]=1.
    y[4]=z
    y[5]=np.array([[0,1,0],[0,0,0],[0,0,0]])
    y[-1]=np.array([[0.,0.],[.3,0.],[0.,0.]])
    assert np.allclose(utility(y),[[.1,-1]]*3)
    a,b,v=choose(y,np.ones(3,bool))
    assert a.tolist()==[0,0,1] and b.tolist()==[1,1,1]
    assert not choose(y,np.zeros(3,bool))[0].any()

def test_normalization_and_prefixes():
    with np.load(MODEL/"sample.npz",allow_pickle=False) as f:x=f["x"][:3]
    y,t=Pulse(MODEL).forecast(x)
    p=prior(y,t,np.array([1,2,1]))
    assert p.shape==(3,WIDTH)
    head=align(x[:,:5],p)
    copy=x.copy()
    copy[:,5:,:]=100
    assert np.array_equal(head,align(copy[:,:11],p)[:,:5])
    with pytest.raises(ValueError):prior(y,t,np.array([1,0,1]))
    with pytest.raises(ValueError):align(x[:,:12],p)
    with pytest.raises(ValueError):align(x[:,:5],np.full_like(p,np.nan))

@pytest.fixture
def model():
    path=ROOT/"results/relay/model"
    return Reaction(path),np.load(path/"fixture.npz",allow_pickle=False)["x"][:8]

def test_no_future_frames(model):
    net,x=model
    y=net.infer(x)[0]
    for t in range(1,11):
        z=x.copy()
        z[:,t:,:]*=-10.
        assert np.allclose(net.infer(z)[0][:,:t],y[:,:t],atol=1.e-5)
        assert np.allclose(net.infer(x[:,:t])[0],y[:,:t],atol=1.e-5)
        assert "next" not in net.update(x[:1,:t])

def test_scalar_parity(model):
    net,x=model
    z=net.infer(x)
    sel=choose(z,np.ones(len(x),bool))[0]
    for i,a in enumerate(sel):
        q=net.update(x[i:i+1])
        assert q["next"]==a
        assert np.allclose(q["gain"],utility(z)[i],atol=2.e-5)
        assert abs(sum(q["baseline_direction"])-1.)<2.e-5
        assert abs(sum(q["actual_direction"])-1.)<2.e-5
        assert -.00001<=q["shift_probability"]<=1.00001
