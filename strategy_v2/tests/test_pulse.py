"""Check decisions, timing, labels and counterfactual accounting on CPU."""
import numpy as np
import pytest
from strategy_v2.pulse_data import events,directions,MODEL
from strategy_v2.pulse_rule import choices,scores,POLICIES
from strategy_v2.pulse_live import Pulse
from strategy_v2.pulse_credit import labels,select
from strategy_v2.end_actions import select as option

def test_ordered_joint_utility():
    q=np.zeros((2,2,3,3))
    q[0,0,0,2]=1
    q[0,1,0,1]=1
    q[1,0,2,0]=1
    q[1,1,2,2]=1
    wait,gain=scores((None,q))
    np.testing.assert_array_equal(wait,[0,1])
    np.testing.assert_array_equal(gain,[[1,.5],[-1,0]])

def test_direction_and_paired_event():
    a=np.zeros((1,3,40,2))
    a[0,0,:,0]=.8
    a[0,1,:,1]=-.6
    a[0,2,:,0]=-.4
    assert (directions(a)[0]==np.array([[1],[3],[2]])).all()
    x=np.array([[1.5,0]])
    y=np.array([[[[1.5,0],[1.5,0],[2,0]],[[2,0],[1,.1],[2,0]],[[1.5,0],[1.5,0],[1,0]]]])
    z=events(x,y)
    assert z.shape==(1,2,3,2)
    assert z[0,0,:,0].tolist()==[1,0,3]
    assert z[0,1,:,0].tolist()==[0,0,2]
    assert z[0,1,:,1].tolist()==[0,0,1]

def test_early_supervision_follows_later_policy():
    p=np.zeros((1,2,4),float)
    p[0,0,2]=.5
    p[0,1,0]=p[0,1,3]=1.
    d=dict(board=np.zeros(1),late_pulse=np.array([[2,0]]),points=p,alert=p>1.,win=p==1,
       early_cmd=np.zeros((1,2,40,2)),early_base=np.zeros((1,2,7)),early_path=np.zeros((1,2,5,7)))
    y=labels(d)
    assert y[0,:3].tolist()==[1.,.5,0.] and select(y).item()
    d["late_pulse"][0,1]=2
    assert not select(labels(d)).item()

def test_probe_matches_role_and_freshness():
    k=np.zeros((6,5),np.float32)
    k[:,:2]=np.array([[2550,1100],[450,900],[1100,1200],[1850,1200],[1920,1000],[2040,1000]])
    side=np.array([0,1,0,1,0,0])
    k[-1,-1]=.45
    z=option(np,0,np.ones(6,int),None,k,side)
    assert z.tolist()==[2,2,3,3,1,-1]
    assert (option(np,0,np.zeros(6,int),None,k,side)==-1).all()

@pytest.mark.parametrize("t",[131,171])
def test_scalar_policy_and_batch(t):
    net=Pulse(MODEL)
    with np.load(MODEL/"sample.npz",allow_pickle=False) as f:x=f["x"][:32,:t]
    xx=x.copy()
    y,tree=net.forecast(x)
    z=choices(x,np.full(len(x),8),np.ones(len(x),bool),y,tree)
    for i in range(len(x)):
        p=net.decision(x[i:i+1],8,True)
        for k,v in z.items():assert v[i]==p["proposals"][k]
    assert np.array_equal(x,xx)
    assert not any(net.decision(x[:1],8,False)["proposals"].values())
    assert not any(net.decision(x[:1],3,True)["proposals"].values())
    if t==131:
        assert tree is None and "direction" not in p
    else:
        assert set(z)==set(POLICIES)
        assert np.allclose(y[1].sum((2,3)),1.,atol=1.e-5)
        assert tree.shape==(32,7)

def test_incomplete_tape():
    p=Pulse(MODEL)
    for j in (1,130,132,170,172):
        with pytest.raises(ValueError):p.forecast(np.zeros((1,j,58),np.float32))
    with pytest.raises(ValueError):p.forecast(np.full((1,171,58),np.inf,np.float32))
