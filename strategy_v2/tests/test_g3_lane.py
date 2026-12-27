import numpy as np
import torch
from types import SimpleNamespace

from strategy_v2.g3_race import WIDTH,lane,install


def fixture():
    side=np.asarray([0,1],np.int64)
    state=np.zeros((2,WIDTH),np.float32)
    kin=np.zeros((2,8),np.float32)
    kin[:,0]=-1
    car=np.zeros((2,7),np.float32)
    car[:,:2]=[[200,1800],[2800,200]]
    tracks=np.zeros((2,32,9),np.float32)
    tracks[:,0,:2]=[[1250,1150],[1750,850]]
    tracks[:,0,2]=side
    tracks[:,0,5]=.8
    return car,kin,tracks,side,state


def test_lane_mirror_and_arrival():
    car,kin,tracks,side,state=fixture()
    on,off,x,y=lane(np,0.,car,kin,tracks,side,state)
    assert on.all() and not off.any() and (state[:,0]==1).all()
    assert x[0]==1585 and x.sum()==3000 and y.sum()==2000
    car[:,0]=x
    car[:,1]=y
    a=lane(np,2.,car,kin,tracks,side,state)
    assert (state[:,0]==2).all() and a[3][0]<y[0]
    car[:,1]=[1200,800]
    a=lane(np,2.6,car,kin,tracks,side,state)
    assert (state[:,0]==3).all() and a[2][0]<x[0]
    car[:,0]=[400,2600]
    a=lane(np,4.5,car,kin,tracks,side,state)
    assert not a[0].any() and a[1].all() and (state[:,0]==4).all()


def test_lane_requires_own_color_and_freshness():
    car,kin,tracks,side,state=fixture()
    tracks[0,0,2]=1
    tracks[1,0,4]=1.2
    assert not lane(np,0.,car,kin,tracks,side,state)[0].any()
    assert not lane(np,1.,*fixture()[:-1],state)[0].any()


def test_lane_aborts_once_near_rival():
    car,kin,tracks,side,state=fixture()
    lane(np,0.,car,kin,tracks,side,state)
    kin[:,:2]=car[:,:2]+100
    a=lane(np,.3,car,kin,tracks,side,state)
    assert a[1].all()
    kin[:,0]=-1
    assert not lane(np,.6,car,kin,tracks,side,state)[0].any()


def test_lane_numpy_torch_same():
    car,kin,tracks,side,state=fixture()
    s=state.copy()
    for i in range(45):
        args=[torch.as_tensor(x) for x in (car,kin,tracks,side,s)]
        a=lane(np,.15*i,car,kin,tracks,side,state)
        b=lane(torch,.15*i,*args)
        assert np.allclose(state,s)
        for u,v in zip(a,b):
            np.testing.assert_allclose(u,v.numpy(),atol=.001)
        for j,target in enumerate(a[2:]):
            car[:,j]+=np.clip(target-car[:,j],-88,88)


def test_portable_adapter_rearms_and_releases():
    car,kin,tracks,side,state=fixture()
    b=SimpleNamespace(best_aff=np.zeros((12,6)),best_route=np.zeros((12,6,2)),
                      best_pphase=np.zeros(12),exec_meta=np.ones(6))
    bot=SimpleNamespace(tick_count=0,skills=b,side=0,belief=SimpleNamespace(tracks=tracks[0]))
    memory=install(SimpleNamespace(sprint=bot))
    def decision(t):
        return bot.action_filter(car[0],None,None,kin[0],t,4,False)
    assert decision(0.)==(10,True)
    bot.tick_count=1
    kin[0,:2]=car[0,:2]+200
    assert decision(.15)==(4,False) and b.exec_skill==-1 and b.exec_phase==6
    kin[0,0]=-1
    bot.tick_count=0
    assert decision(0.)==(10,True) and memory[0,3]==1.


def test_trial_replaces_only_candidate_lane_slots(monkeypatch):
    from strategy_v2 import g3_fast_eval as e
    monkeypatch.setattr(e.wp,"to_torch",lambda a:a)
    monkeypatch.setattr(e.torch.cuda,"synchronize",lambda:None)
    n=2*len(e.RIVALS_)*len(e.ARMS)*len(e.SENSORS)
    def zero(*shape,dtype=torch.float32):
        return torch.zeros(n,2,*shape,dtype=dtype)
    b=SimpleNamespace(best_aff=zero(12,6),best_route=zero(12,12),best_pphase=zero(12,dtype=torch.int32),
                      exec_meta=zero(6),exec_phase=zero(dtype=torch.int32),exec_skill=zero(dtype=torch.int32))
    car,kin,tracks,_,_=fixture()
    tr=torch.tensor(tracks)[None].repeat(n,1,1,1)
    r=SimpleNamespace(device="cpu",skills=b,belief=SimpleNamespace(tracks=tr),arena=SimpleNamespace(_controls=0))
    mask=zero(dtype=torch.int32)
    ch=mask.clone()
    def capture(*args):
        slots=torch.arange(n*2//3,n)
        assert (ch[slots,slots%2]==10).all()
        assert (ch[slots,1-slots%2]==0).all()
        assert not ch[:n*2//3].any()
        assert (b.best_route[slots,slots%2,10].abs()>0).all()
    b.execute=capture
    def replay(seeds,pairs,golden,lidar_opponent,dr_config,dr_seed):
        r.arena._lidar_mask=torch.tensor(lidar_opponent)
        b.execute(torch.tensor(car)[None].repeat(n,1,1),torch.tensor(kin)[None].repeat(n,1,1),
                  None,torch.ones(n),None,ch,mask,None)
        return dict(winner=np.zeros(n),gold_time=np.ones(n),valid=np.ones(n),health=np.zeros(n),
                    foul_counts=np.zeros((n,2,3)))
    r._run_period=replay
    assert e.trial(r,1,"standard")["lane_max_phase"]==[1]*(n//3)
