"""Prefix information, memory, routing, noninterference and slot balance."""
import numpy as np
import pytest
import torch
from strategy_v2.adapt_plan import decide,select,LOG
from strategy_v2.adapt_net import H,MEMBERS,Committee
from strategy_v2.gain_plan import decide as previous
from strategy_v2.tests.test_mind import sample
from strategy_v2.adapt_arena import allocation


def common(n):
    style=np.eye(8,dtype=np.float32)[np.arange(n)%8]
    reply=np.zeros((n,6,3,12),np.float32)
    payoff=np.linspace(-.12,.13,8,dtype=np.float32)
    return [style,reply,payoff,np.array([.02,.02],np.float32),np.zeros((n,LOG),np.float32)]


def test_distinguish_already_leaving():
    ctx,now,future,car,kin,sums,side,state=sample(4)
    style,reply,payoff,floor,_=common(4)
    profile=np.full(4,2,np.int32)
    # All predict movement with the action. Only the first row expects new movement.
    reply[:,2,1,6]=.8
    reply[:,2,1,8]=[.55,.02,.2,.4]
    reply[:,2,1,10]=[.05,.02,.4,.1]
    kin[3,4]=.45
    result,_,override=select(np,profile,24.,car,kin,side,state,style,reply,payoff,floor)
    assert result.tolist()==[0,1,1,0]
    assert override.tolist()==[False,True,True,False]


def test_step_parity_controls_and_no_predictive_pivot():
    n=12
    data=sample(n)
    old=[a.copy() for a in data]
    tx=[torch.from_numpy(a.copy()) for a in data]
    plans=np.arange(n,dtype=np.int32)%4
    arms=(plans==0).astype(np.int32)
    fixed=(plans==0)|(plans==3)
    rng=np.random.default_rng(704)
    mem=np.zeros((n,12),np.float32)
    tm=torch.tensor(mem)
    om=mem.copy()
    aux=common(n)
    ta=[torch.tensor(a) for a in aux]
    for tick in range(72):
        if tick==12:
            for d in data,old,tx:
                d[3][:,0]=1580.
                d[4][:,0]=1730.
        t=22.+tick*.15
        a=rng.normal(0,.04,(n,6,3,3)).astype(np.float32)
        sd=np.abs(a)*.05
        aux[1][:]=rng.uniform(size=aux[1].shape)
        ta[1].copy_(torch.tensor(aux[1]))
        y=decide(np,plans,t,*data,a,sd,mem,*aux)
        z=decide(torch,torch.tensor(plans),t,*tx,torch.tensor(a),torch.tensor(sd),tm,*ta)
        ref=previous(np,arms,t,*old,a,sd,om)
        for u,v,r in zip(y,z,ref):
            np.testing.assert_allclose(u,v.numpy(),atol=1.e-6)
            np.testing.assert_allclose(u[fixed],r[fixed],atol=1.e-6)
        np.testing.assert_allclose(mem,tm.numpy(),atol=1.e-6)
        np.testing.assert_allclose(aux[-1],ta[-1].numpy(),atol=1.e-6)
        np.testing.assert_allclose(old[-1][fixed],data[-1][fixed],atol=1.e-6)
        if tick<12:assert not aux[-1][:,8].any()


@pytest.mark.parametrize("tag",["standard","dr"])
def test_balanced(tag):
    z=allocation(tag)
    assert (np.sort(z,0)==np.arange(4)[:,None,None,None]).all()
    assert (z[...,0]!=z[...,1]).all()
    for i in range(4):assert ((z==i).sum(2)==4).all()


@torch.no_grad()
def test_step_equals_causal_prefix_and_isolation():
    torch.manual_seed(21)
    net=Committee().eval()
    x=torch.rand(4,24,32)
    ticks=torch.tensor([0,7,12,23])
    scores,y=net.batch(x,ticks)
    zero=torch.zeros(MEMBERS,len(x),H)
    h,c=zero,zero.clone()
    for j in range(x.shape[1]):
        style,q,h,c=net(x[:,j],h,c,torch.zeros(len(x),6,3,13))
        if j in ticks:
            k=ticks.tolist().index(j)
            torch.testing.assert_close(q,y[:,k])
            torch.testing.assert_close(style,scores[:,:,j].softmax(-1).mean(0))
    x[1:,13:]=1000.
    scores2,y2=net.batch(x,ticks)
    torch.testing.assert_close(scores[:,:,:13],scores2[:,:,:13])
    torch.testing.assert_close(y[:,:3],y2[:,:3])
    torch.testing.assert_close(y[0],y2[0])
