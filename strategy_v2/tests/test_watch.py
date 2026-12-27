"""Unit checks on decision/analysis invariants. No model training or hardware needed."""
import numpy as np
import pytest
from strategy_v2.watch_rule import recommendations,row
from strategy_v2.watch_metric import auc,estimate,categorical,stats
from strategy_v2.watch_live import Watch
from strategy_v2.mini_geometry import generated,TARGET

def sample():
    return [np.array([True,True,False,False]),np.array([8,8,8,8]),np.array([True,True,True,False]),
         np.zeros((4,171,58),np.float32),
         np.array([[.15,.25,.6],[.65,.3,.05],[.65,.15,.2],[.9,.1,0.]],np.float32),
         np.zeros((4,3,3),np.float32),np.zeros((4,2,3),np.float32),np.zeros((4,3),np.float32)]

def test_conflict_blocks_wrong_exit():
    a,b=recommendations(np,*sample())
    assert a.tolist()==[0,1,0,0] and b.tolist()==[0,1,1,0]
def test_response_controls_direct():
    s=sample()
    s[5][:,2,2]=.3
    s[6][1,0,1]=.8
    assert recommendations(np,*s)[1].tolist()==[0,1,2,0]
    s[7][2,2]=.15
    assert recommendations(np,*s)[1].tolist()==[0,1,1,0]
def test_numpy_torch_match():
    import torch
    s=sample()
    a=recommendations(np,*s)
    b=recommendations(torch,*map(torch.as_tensor,s))
    for x,y in zip(a,b):np.testing.assert_array_equal(x,y.numpy())
def test_frame_width_and_history():
    x=np.random.default_rng(5).normal(size=(3,8,32))
    c=np.random.default_rng(6).normal(size=(3,152))
    z=row(np,x,c)
    assert z.shape==(3,58)
    x[:,:-1]=np.nan
    c[:,34:]=np.nan
    np.testing.assert_array_equal(row(np,x,c),z)
def test_fail_closed():
    a=object.__new__(Watch)
    with pytest.raises(ValueError):a.predict(np.zeros((1,170,58),np.float32))
    with pytest.raises(ValueError):a.predict(np.full((1,171,58),np.nan,np.float32))
def test_generated():
    assert generated()==TARGET.read_text("utf8")
    assert "0.315" not in generated()
    assert generated().count("0.309")==2 and generated().count("0.296")==2
def test_paired_auc():
    assert auc([.5,.5,.7],[0,1,1])==.75 and auc([.2,.3],[1,1]) is None
    assert categorical(np.eye(3),np.arange(3))["brier"]==0
    tab=estimate(np.array([10000,10000,10001,10001]),dict(count=[1,1,1,1],all=[1,1,1,1],paired=[1,-1,0,0]))
    assert tab["paired"]["ci"]==[0.,0.]
def test_identical_action_cancels():
    n=3
    z=np.zeros((n,4),int)
    v=z.astype(bool)
    ok=~v;ok[2,2]=False
    d=dict(board=np.arange(n),action=z,option=z,valid=ok,eligible=np.ones(n,bool),veto=np.array([0,1,1]),swing=z[:,0],
        win=np.array([[1,0,0,1],[0,1,1,0],[0,0,0,0]],bool),outcome=z,alerts=v,risk=z[:,:,None],score=np.stack([z,z],2),
        direction=np.zeros((n,4,3)),status=np.array([[2],[0],[0]]))
    r=stats(d,np.ones(n,bool))
    assert r["n"]==2 and r["effect"]["veto_probe_win"]["net"]==1
    assert r["effect"]["worst_lower"]["net"]==r["effect"]["worst_upper"]["net"]==1
