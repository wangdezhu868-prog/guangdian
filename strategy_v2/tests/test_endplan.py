import numpy as np
import torch
import pytest
from strategy_v2.end_actions import vector,select,intervene
from strategy_v2.end_report import pick,strata
from strategy_v2.end_audit import summary
from strategy_v2.end_noise import table,cdf,noisy
from strategy_v2.end_live import Endpoint

def test_eyes():
    raw=torch.tensor([[[5,6,0,10],[1,2,-1,0],[-1,5,1,5],[4,2,1,0]]],dtype=torch.float32)
    counts=table()
    assert counts.sum()==3045
    lut=torch.tensor(cdf(counts),dtype=torch.float32)
    assert torch.equal(lut[:,-1],torch.ones(33))
    out=noisy(torch,raw,lut,torch.full((1,4),.9))
    assert torch.equal(raw[:,1:],out[:,1:]) and torch.equal(out[:,:,:2],raw[:,:,:2])

def test_time_and_legality():
    n=8
    side=np.arange(n)%2
    car=np.zeros((n,7),np.float32)
    kin=np.zeros_like(car)
    kin[:,0]=[2330,670,1070,1930,1880,1120,-1,2000]
    kin[:,1]=950
    kin[-1,4]=.45
    act=np.ones(n,dtype=int)
    assert select(np,0,act,car,kin,side).tolist()==[2,2,3,3,1,1,-1,-1]
    assert select(np,1,act,car,kin,side).tolist()==[1]*6+[-1,-1]
    assert select(np,1,act*2,car,kin,side).tolist()==[4]*6+[-1,-1]
    assert (select(np,1,act*0,car,kin,side)==-1).all()

@pytest.mark.parametrize("j,t",[(0,102.),(1,111.)])
def test_tables(j,t):
    rng=np.random.default_rng(932)
    n=40
    X=lambda *s:rng.normal(0,.2,(n,*s)).astype(np.float32)
    h=X(8,32);ctx=X(152)
    state=np.zeros((n,16),np.float32)
    prev=rng.integers(-1,3,n)
    z=vector(np,h,ctx,state,prev)
    assert z.shape==(n,429)
    np.testing.assert_allclose(z,vector(torch,*map(torch.as_tensor,[h,ctx,state,prev])).numpy())
    car=X(7);car[:,:2]=rng.uniform(150,1800,(n,2))
    k=car.copy();k[:,4]=.15
    arr=[rng.integers(0,3,n),np.full(n,4,dtype=np.int32),ctx,X(6),X(6,3,6),car,k,X(12),np.arange(n)%2,state]
    ts=[torch.tensor(a) for a in arr]
    a=intervene(np,j,arr[0],arr[1],t,*arr[2:])
    b=intervene(torch,j,ts[0],ts[1],t,*ts[2:])
    for p,q in zip((*a,state),(*b,ts[-1])):np.testing.assert_allclose(p,q.numpy(),atol=1e-5)

def test_dual_summary():
    n=12
    W=np.tile(np.array([0,1,0,1])[:,None],(1,n))
    data=dict(board=np.arange(n),a=W,b=W,win=W,reg=W,gold=W*0,valid=W>=0,
              risk=W*0,points=W)
    m=summary(data,np.ones(n,bool))
    assert m["win_model_vs_avg"]["pp"]==50.
    assert m["win_model_vs_avg"]["ci"]==[50.,50.]
    assert m["options"][1][1]==n and m["bounds_pp"]==[50.,50.]
    assert strata(data["board"],W[1]-W[0],np.ones(n,bool))["net"]==n

def test_refusal():
    np.testing.assert_array_equal(pick(np.array([[0.,.015,0.],[0.,.016,.1],[0.,-.01,-.1]]),.015),[0,2,0])
    endpoint=Endpoint.__new__(Endpoint)
    with pytest.raises(ValueError):endpoint.infer(1,np.zeros((1,429)),np.zeros((1,2,3)))
    with pytest.raises(ValueError):endpoint.infer(0,np.full((1,429),np.nan),np.zeros((1,6,3,13)))
