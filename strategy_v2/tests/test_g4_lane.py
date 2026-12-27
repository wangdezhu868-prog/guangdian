"""G4 domain-independent release timing and isolation tests."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from strategy_v2.g3_race import lane
from strategy_v2.g4_lane import NAMES,WIDTH,step,install
from strategy_v2.g4_report import choose
from strategy_v2.tests.test_g3_lane import fixture


def setup(name):
    car,kin,tr,side,_=fixture()
    state=np.zeros((2,WIDTH),np.float32)
    code=np.full(2,NAMES.index(name),np.int64)
    return car,kin,tr,side,state,code


def entered(name):
    args=setup(name)
    state=args[4]
    state[:,:3]=[2.,1585.,1150.]
    args[0][:,:2]=[[1585.,1170.],[1415.,830.]]
    return args


@pytest.mark.parametrize("name,n",[("entry",0),("push45",3),("push90",6),("push150",10),("progress",4)])
def test_push_until(name,n):
    args=entered(name)
    for i in range(n+1):
        on,off,*_=step(np,2.7+i*.15,*args)
        assert on.all()==(i<n)
        assert off.all()==(i==n)
    assert (args[4][:,5]==n).all()
    assert (args[4][:,9]==1.).all()
    assert not step(np,5.,*args)[0].any()


@pytest.mark.parametrize("name,t",[("cap450",4.5),("cap540",5.4)])
def test_deadline(name,t):
    args=entered(name)
    assert step(np,t-.15,*args)[0].all()
    assert step(np,t,*args)[1].all()


def test_stale_and_near_goal():
    args=entered("visible")
    args[2][:,:,4]=1.
    for i in range(3):
        assert step(np,2.7+.15*i,*args)[0].all()
    args[0][0,0]=628.
    args[0][1,0]=3000.-890.
    a=step(np,3.15,*args)
    assert a[0].tolist()==[True,False]


def test_alignment_mirrored_and_clamped():
    a=entered("align")
    a[2][:,0,1]=[1250,750]
    _,_,x,y=step(np,2.7,*a)
    assert x.sum()==3000 and y.tolist()==[1195.,805.]
    a[2][:,0,2]=1-a[3]
    assert step(np,2.85,*a)[3].tolist()==[1150.,850.]


@pytest.mark.parametrize("name",NAMES)
def test_torch_cpu_and_numpy(name):
    a=setup(name)
    b=list(a)
    b[4]=a[4].copy()
    state=a[4][:,:5].copy()
    for i in range(55):
        t=.15*i
        q=lane(np,t,*a[:4],state)
        u=step(np,t,*a)
        v=step(torch,t,*(torch.from_numpy(k) for k in b))
        np.testing.assert_allclose(a[4],b[4],atol=.001)
        for x,y in zip(u,v):
            np.testing.assert_allclose(x,y.numpy(),atol=.001)
        if name=="lane":
            for x,y in zip(q,u):
                np.testing.assert_allclose(x,y,atol=.001)
        if name=="ppo":
            assert not u[0].any() and not u[1].any()
        for j,target in enumerate(u[2:]):
            a[0][:,j]+=np.clip(target-a[0][:,j],-84.,84.)


def test_install_resets_on_next_gold():
    car,kin,tr,_,_,_=setup("push45")
    b=SimpleNamespace(best_aff=np.zeros((12,6)),best_route=np.zeros((12,6,2)),
                      best_pphase=np.zeros(12),exec_meta=np.ones(6))
    bot=SimpleNamespace(tick_count=0,skills=b,side=0,belief=SimpleNamespace(tracks=tr[0]))
    state=install(SimpleNamespace(sprint=bot),"push45")
    def act(t):
        return bot.action_filter(car[0],None,None,kin[0],t,4,False)
    assert act(0.)==(10,True)
    bot.tick_count=1
    kin[0,:2]=car[0,:2]+250
    assert act(.15)==(4,False) and b.exec_skill==-1 and b.exec_phase==6
    bot.tick_count=0
    kin[0,0]=-1
    assert act(0.)==(10,True) and state[0,3]==1.


def test_lock_rule_does_not_reselect_baselines():
    r={k:dict(wins=20,risky_games=2) for k in NAMES}
    r["ppo"]["wins"]=r["lane"]["wins"]=40
    assert choose(r)==NAMES[2]
    r["visible"]["risky_games"]=1
    assert choose(r)=="visible"
    r["progress"]["wins"]=21
    assert choose(r)=="progress"
