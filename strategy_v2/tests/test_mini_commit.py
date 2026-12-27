import csv
from pathlib import Path
import numpy as np
import pytest
import warp as wp

from strategy_v2 import mini_commit as c,mini_commit_score as audit
from strategy_v2.mini_commit_kernel import gate,confirm

DATA=c.ROOT/"results/mini_commit"


def test_arrival_stop_boundary():
    for delay in (0,1):
        for a in range(30):
            profile=[1,a%2,a]+[12]*399
            for steps in range(1,31):
                assert c.final_delivery(delay*30+steps,delay,profile)==(a,a<steps)
    assert c.final_delivery(30,1,[1,0,1])==(30,False)


@pytest.mark.parametrize("s",[0,1])
@pytest.mark.parametrize("phase,usable,expected",[
    (2,False,{"now","twice","late","lost","save","any"}),
    (2,True,{"now","twice","late","save","any"}),
    (3,True,{"any"}),(5,False,{"any"})])
def test_independent_forwards_and_push_protection(s,phase,usable,expected):
    wp.init()
    with wp.ScopedDevice("cpu"):
        n=8
        seat=wp.full(n,s,dtype=int)
        active=wp.full(n,1,dtype=int)
        trace=wp.zeros((1,18,len(c.FIELDS)),dtype=float)
        stats=wp.zeros((n,8),dtype=int)
        memory=wp.zeros((n,3),dtype=float)
        car=wp.full((n,2,7),1000.,dtype=float)
        meta=np.zeros((n,2,6),np.float32)
        meta[:,:,0]=.15
        meta[:,:,1]=10.
        stall=wp.zeros((n,2,3),dtype=float)
        aff=np.zeros((n,2,12,6),np.float32)
        aff[:,:,0,0]=float(usable)
        aff[:,:,10,0]=1.
        route=np.full((n,2,6,2),1000.,np.float32)
        route[:,:,:,0]=1400.
        chosen=wp.full((n,2,12,12),1000.,dtype=float)
        skill=wp.zeros((n,2),dtype=int)
        k=wp.full((n,2),phase,dtype=int)
        push=wp.full((n,2),3,dtype=int)
        def step(t,q=10,native=False):
            switch=wp.full((n,2),int(native),dtype=int)
            ticks=wp.full(n,t*30,dtype=int)
            wp.launch(gate,n,[t,1,seat,active,car,ticks,chosen,wp.array(aff),skill,k,push,wp.array(route),
                      wp.array(meta),stall,wp.full((n,2),q,dtype=int),switch,stats,memory,trace])
            assert (switch.numpy()[:,1-s]==int(native)).all()
            return {c.ARMS[i] for i in np.flatnonzero(switch.numpy()[:,s])}
        early={"now"} if phase<3 else set()
        assert step(8)==early
        assert not step(9)
        assert step(10)==expected
        assert step(12)==expected|({"third"} if phase<3 else set())
        meta[:,:,0]=1.85
        assert step(14)==early
        assert not step(16,q=9)
        assert not stats.numpy()[:,7].any()


@pytest.mark.parametrize("sid",[-1,0,10])
def test_confirmation_rejects_false_first_commit(sid):
    wp.init()
    with wp.ScopedDevice("cpu"):
        stats=wp.zeros((1,8),dtype=int)
        stats.numpy()[0,6]=1
        wp.launch(confirm,1,[0,1,wp.zeros(1,dtype=int),wp.full(1,1,dtype=int),
                  wp.full((1,2),sid,dtype=int),wp.zeros((1,2,6),dtype=float),wp.zeros(1,dtype=int),
                  stats,wp.zeros((1,1,len(c.FIELDS)),dtype=float)])
        assert stats.numpy()[0,7]==int(sid!=10)


def test_bad_clock_and_streak():
    with (DATA/"fixed_82100000_events.csv").open(encoding="utf8",newline="") as f:
        row=next(csv.DictReader(f))
    assert len(audit.decode([row],dict(steps=12000)))==1
    for field,value in (("tick",1),("bits",9999),("count",12),("now",123),("phase",7)):
        with pytest.raises(ValueError):
            audit.decode([dict(row,**{field:value})],dict(steps=12000))


def test_paired_archive():
    z=audit.scores(DATA)
    assert z==c.read(DATA/"score.json")
    assert z["starts"]==960 and z["boards"]==120
    assert z["totals"]["lag"]["wire"]==0 and z["totals"]["lag"]["forced"]==0
    zz=z["totals"]
    assert zz["twice"]["interrupted"]<=zz["now"]["interrupted"]
    assert zz["twice"]["interrupted"]<=zz["any"]["interrupted"]
    for k in ("save","lost","late","third"):
        assert zz[k]["interrupted"]<=zz["twice"]["interrupted"]
