"""Synthetic local packets, no stored simulator truth or CUDA required."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from strategy_v2.g5_option import START,STOP,FEATURES,observe,eligible,route
from strategy_v2.g5_fit import OUT,load_policy,read
from strategy_v2.g5_probe import forecast
from strategy_v2.g5_live import install
from strategy_v2.tests.test_g3_lane import fixture


def sample():
    car,kin,tr,side,_=fixture()
    car[:,:2]=[[1500.,1180.],[1500.,820.]]
    kin[:,:2]=[[2100.,1280.],[900.,720.]]
    kin[:,2]=[45.,-45.]
    prev=np.array([[1620.,1175.],[1380.,825.]],np.float32)
    return car,kin,tr,side,prev,np.array([10,10]),np.zeros((2,6),np.float32)


def test_local_mirror_and_history():
    args=sample()
    x=observe(*args)
    assert x.shape==(2,len(FEATURES)) and eligible(x).all()
    np.testing.assert_array_equal(x[0],x[1])
    assert x[0,:8].tolist()==[1500.,180.,120.,5.,1.,1.,1.,0.]
    assert x[0,14]==45. and x[0,17]==1.


def test_observation_does_not_reuse_stale_or_unseen_targets():
    args=sample()
    args[1][:,4]=1.9
    args[2][:,:,4]=1.5
    x=observe(*args)
    args[1][:,:4]+=1800.
    args[2][:,:,:3]+=350.
    np.testing.assert_array_equal(x,observe(*args))
    assert (x[:,4:8]==0.).all() and not x[:,11].any()


def test_permutation_on_distinct_distances_and_opponent_color():
    args=sample()
    args[2][:,1,:]=args[2][:,0,:]
    args[2][:,1,2]=1-args[3]
    first=observe(*args)
    assert (first[:,7]==1).all()
    args[2][:,:2]=args[2][:,:2][:,::-1].copy()
    np.testing.assert_array_equal(first,observe(*args))


@pytest.mark.parametrize("release,expected",[("opponent",2),("near_home",3),("timeout",16)])
def test_option_route_duration_and_backend(release,expected):
    car,kin,_,side,*_=sample()
    mem=np.zeros((2,2),np.float32)
    other=torch.zeros(2,2)
    count=0
    for i in range(START,STOP+1):
        if i-START==expected:
            if release=="opponent":
                kin[:,:2]=car[:,:2]+20
            if release=="near_home":
                car[:,0]=[410,2590]
        if i-START>expected:
            kin[:,0]=-1.
        q=route(np,i,car,kin,side,mem,np.array([True,False]) if i==START else None)
        w=route(torch,i,torch.tensor(car),torch.tensor(kin),torch.tensor(side),other,
                torch.tensor([True,False]) if i==START else None)
        for a,b in zip(q,w):
            np.testing.assert_allclose(a,b.numpy(),atol=.0001)
        on,off,x,y=q
        count+=int(on[0])
        assert not on[1] and not off[1] and off[0]==(i-START==expected)
        assert x.sum()==3000. and y.sum()==2000.
    assert count==expected


def test_saved_forest_portable_and_finite():
    policy=load_policy()
    x=observe(*sample())
    y=policy(x)
    assert y.shape==(2,) and np.allclose(y[0],y[1])
    assert abs(y[0]-policy(x[:1])[0])<1e-9
    x[0,0]=np.nan
    with pytest.raises(ValueError):
        policy(x)


def test_probe_portable():
    model=read(OUT/"probe.json")
    for m in model["models"].values():
        for k in ("pose","motion","camera","full"):
            p=forecast(observe(*sample()),m[k])
            assert p.shape==(2,3) and (p>0.).all()
            np.testing.assert_allclose(p.sum(1),1.)
            np.testing.assert_allclose(p[0],p[1])


def test_only_sprint_once_and_release_on_bad_timing(monkeypatch):
    car,kin,tr,*_=sample()
    b=SimpleNamespace(exec_skill=0,exec_phase=0,exec_meta=np.zeros(6,np.float32),
        best_aff=np.zeros((12,6)),best_route=np.zeros((12,6,2)),best_pphase=np.zeros(12))
    sprint=SimpleNamespace(side=0,tick_count=0,opponent_source="camera",action_filter=None,
                           belief=SimpleNamespace(tracks=tr[0]),skills=b)
    bot=SimpleNamespace(sprint=sprint,regular=SimpleNamespace(action_filter=None))
    monkeypatch.setattr("strategy_v2.g5_live.load_policy",lambda path: lambda x:np.ones(len(x)))
    st=install(bot)
    assert bot.regular.action_filter is None
    with pytest.raises(ValueError):
        install(bot)
    def call(i,t=None):
        sprint.tick_count=i
        return sprint.action_filter(car[0],None,None,kin[0],.15*i if t is None else t,7,False)
    assert call(0)==call(START-4)==(7,False)
    assert call(START)==(10,True)
    assert call(START+1,4.2)==(7,False) and st["released"] and b.exec_skill==-1
    assert call(START+2)==(7,False) and st["steps"]==1
    call(0)
    assert call(START)==(7,False) and not st["committed"]


@pytest.mark.parametrize("team,sign",[("red",1),("white",-1)])
def test_onnx_runtime(team,sign):
    from strategy_v2.portable_runtime import PhaseLivePolicy
    onnx=str(OUT.parent/"ppo_generalist"/"policy_best.onnx")
    bot=PhaseLivePolicy(team,regular_model=onnx,golden_model=onnx)
    state=install(bot)
    piece=dict(team=team,x=1500.-250*sign,y=1000.+150*sign,value=3)
    packet=dict(units="mm",frame="field",pieces=[piece])
    for _ in range(2):
        bot.reset(golden=True)
        for i in range(STOP+2):
            r=bot.command(packet,own_xy=(1500.,1000.+sign*180.),elapsed_s=.15*i)
            assert np.hypot(r["vx_m_s"],r["vy_m_s"])<=.651
        assert state["considered"] and np.isfinite(state["margin"])
        assert state["steps"]<=STOP-START
        assert bot.command({},own_xy=(1500.,1000.),elapsed_s=60.)["action"]=="stop"
