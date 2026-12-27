"""Contract and symmetry tests for the conditional observer."""
import numpy as np
import torch
from strategy_v2.mind_features import prime,features,WIDTH,HISTORY
from strategy_v2.mind_net import Reaction,Predict,labels,loss
from strategy_v2.mind_plan import decide,MEMORY
from strategy_v2.feint_plan import step


def sample(n=32):
    g=np.random.default_rng(3)
    ctx=np.zeros((n,152),np.float32)
    ctx[:,34:36]=[1,.7]
    now=np.zeros((n,6),np.float32)
    now[:,1]=7.
    now[:,3]=.7
    future=g.random((n,6,3,5),dtype=np.float32)
    car=np.zeros((n,7),np.float32)
    car[:,:2]=[960.,960.]
    kin=np.zeros((n,8),np.float32)
    kin[:,:2]=[2360.,1000.]
    sums=np.zeros((n,6),np.float32)
    return [ctx,now,future,car,kin,sums,np.zeros(n,np.int64),np.zeros((n,16),np.float32)]


def test_history_mirrored_across_teams():
    ctx,now,_,car,k,sums,side,state=sample(2)
    side[1]=1
    car[1,0]=3000-car[0,0]
    k[1,0]=3000-k[0,0]
    k[:,2]=[320,-320]
    cmd=np.array([[.6,.2],[-.6,.2]],np.float32)
    x=features(np,27.,ctx,now,car,k,sums,side,np.zeros(2),cmd)
    assert x.shape==(2,WIDTH) and x.dtype==np.float32
    np.testing.assert_allclose(x[0],x[1])
    prime(np,np.array([2,2]),27.,car,k,side,state)
    np.testing.assert_array_equal(state[0],state[1])


def test_branch_labels_replay_and_network_gradients():
    hist=torch.randn(3,HISTORY,WIDTH)
    hist[:,-1,6]=1.
    d=dict(history=hist,initial=torch.zeros((3,7)),outcome=torch.zeros((3,7,3,9)),valid=torch.ones(3,7))
    d["outcome"][:,1,:,7]=.45
    d["outcome"][1,1,0,6]=1
    d["valid"][2,5]=0
    y,ok=labels(d)
    assert ok.tolist()==[True,False,False]
    assert y[0,1,0,7]==1 and y[0,-1,1,7]==0
    assert y[0,1,1,1]==1 and y[0,0,0,0]==1
    m=Reaction()
    loss(m(hist),y).backward()
    assert all(torch.isfinite(v.grad).all() for v in m.parameters())
    a,sd=Predict([m.eval()])(hist)
    assert a.shape==sd.shape==(3,6,3,13)
    assert torch.allclose(a[...,:5].sum(-1),torch.ones_like(a[...,0]))


def test_no_change_reference_matches_read_numpy_torch():
    args=sample()
    base=[a.copy() for a in args]
    g=np.random.default_rng(404)
    profile=np.arange(32,dtype=np.int32)%4
    pred=g.random((32,6,3,13),dtype=np.float32)
    sd=.02*pred
    mem=np.zeros((32,MEMORY),np.float32)
    ta=[torch.tensor(a) for a in args]
    tm=torch.tensor(mem)
    for i in range(24):
        t=25.+i*.15
        if i==7:
            for a in (base,args,ta):
                a[4][:,0]=1810.
        raw=step(np,profile*0+4,t,*base)
        native=decide(np,profile,t,*args,pred,sd,mem)
        sim=decide(torch,torch.tensor(profile),t,*ta,torch.tensor(pred),torch.tensor(sd),tm)
        for x,y in zip(native,sim):
            np.testing.assert_allclose(x,y.numpy(),atol=1e-5)
        for x,y in zip(native[:2],raw):
            np.testing.assert_array_equal(x[::4],y[::4])
        np.testing.assert_allclose(args[-1][::4],base[-1][::4])
        np.testing.assert_allclose(args[-1],ta[-1].numpy())
        np.testing.assert_allclose(mem,tm.numpy(),atol=1.e-6)


def test_gate_requires_better_real_option():
    pred=np.zeros((2,6,3,13),np.float32)
    pred[...,9]=.5
    pred[0,1,:,9]=.9
    pred[1,1,:,9]=.1
    mem=np.zeros((2,MEMORY),np.float32)
    m,f,u,choice=decide(np,np.ones(2,np.int32),28.,*sample(2),pred,0.*pred,mem)
    assert choice.tolist()==[1,-1]
    assert m.tolist()==[4,6]
    assert mem[:,1].tolist()==[1.,0.]
