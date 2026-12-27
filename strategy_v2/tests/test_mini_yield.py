from copy import deepcopy

import numpy as np
import pytest
import warp as wp

from strategy_v2 import mini_yield as y
from strategy_v2 import mini_yield_score as score
from strategy_v2.mini_yield_kernel import on_obstacle


ROOT=y.ROOT/"results/mini_yield"


def test_common_clocks_new_boards():
    old={b for m in (y.s,y.g) for _,_,group in m.batches() for b,_,_ in group}
    boards=set()
    for domain,_,group in y.batches():
        assert len(group)==len(set(group))==120
        a=y.schedule(group).reshape(8,120,-1)
        assert (a[:4,:,0]==1).all() and (a[4:,:,0]==2).all()
        assert (a[:,:,1:]==a[0:1,:,1:]).all()
        for i,(b,_,_) in enumerate(group):
            beat,driver=y.g.phase(y.g.SEEDS[domain]+b-y.SEEDS[domain])
            assert a[0,i,1]==((driver+4999)//5000)%2
            assert (a[0,i,2:]==(y.g.timeline(y.g.costs(b),beat,driver,True)+4999)//5000).all()
            boards.add(b)
    assert len(boards)==120 and boards.isdisjoint(old)


@pytest.mark.parametrize("case",["oncoming","stale","missing","clear","no_control","mismatch"])
def test_obstacle_actions_both_seats(case):
    wp.init()
    n=16
    idx=np.arange(n)
    seat=(idx%2).astype(np.int32)
    cars=np.zeros((n,2,7),np.float32)
    kin=np.zeros((n,2,5),np.float32)
    route=np.zeros((n,2,6,2),np.float32)
    meta=np.full((n,2,2),.45,np.float32)
    cmd=np.full((n,4),.12,np.float32)
    mask=np.ones((n,2),np.int32)
    for w,s in enumerate(seat):
        cars[w,s,[0,1,6]]=[1000+1000*s,1000,s]
        kin[w,s,:2]=[1400+200*s,1000]
        route[w,s,0]=[1900-800*s,1000]
        cmd[w,s*2:s*2+2]=[0,.38*(1-2*s)]
    if case=="stale":
        kin[:,:,4]=1.5
    if case=="missing":
        kin[:,:,0]=-1
    if case=="clear":
        kin[:,:,1]=1600
    if case=="no_control":
        mask.fill(0)
    if case=="mismatch":
        cmd.fill(0)
    data=[seat,cars,kin,np.zeros(n,np.int32),np.ones(n,np.int32),mask,
          np.full((n,2),10,np.int32),np.zeros((n,2),np.int32),route,meta,cmd,np.zeros((n,5),np.int32)]
    with wp.ScopedDevice("cpu"):
        inputs=[wp.array(arr,copy=True) for arr in data]
        wp.launch(on_obstacle,n,[7,2,*inputs])
        deadlines,vel,logs=[x.numpy() for x in inputs[-3:]]
    if case!="oncoming":
        np.testing.assert_array_equal(vel,cmd)
        np.testing.assert_array_equal(deadlines,meta)
        assert not logs[:,:4].any() and (logs[:,4]==int(case=="mismatch")).all()
        return
    for w,s in enumerate(seat):
        mode=w//2%4
        assert logs[w].tolist()==[1,7,10,s,0]
        if mode==1:
            cmd[w,s*2:s*2+2]=0
        elif mode==2:
            cmd[w,s*2:s*2+2]=[(1-2*s)*.072/.28,0]
        elif mode==3:
            meta[w,s,1]=0
    np.testing.assert_allclose(vel,cmd,atol=1.e-6)
    np.testing.assert_array_equal(deadlines,meta)


def test_recount_and_matched_first_events():
    result=score.scores(ROOT)
    assert result==y.read(ROOT/"score.json")
    assert (result["boards"],result["starts"],result["invalid"])==(120,960,0)
    for k in y.ARMS:
        totals=result["totals"][k]
        for dim in ("domain","role"):
            for key in ("wins","press600","risk","triggered","wins_without_alert"):
                assert sum(r[k][key] for r in result[dim].values())==totals[key]
    for a,b in y.PAIRS:
        diff=result["paired"][a+"_vs_"+b]
        assert diff["added"]-diff["lost"]==result["totals"][a]["wins"]-result["totals"][b]["wins"]


def test_invalid_triggers_fail():
    d,b,group=next(y.batches())
    games=score.load_batch(ROOT/f"{d}_{b}.csv",d,group,y.ARMS)
    for k in ("late","zero_approach"):
        hit=next(r for r in games if r[k]["events"])
        for key,value in (("trigger",-1),("skill_trigger",12),("visible_trigger",2),
                          ("events",0),("events",401)):
            bad=deepcopy(hit)
            bad[k][key]=value
            with pytest.raises(ValueError):
                score.validate(bad)
        bad=deepcopy(next(r for r in games if not r[k]["events"]))
        bad[k]["changes"]+=1
        with pytest.raises(ValueError,match="untriggered"):
            score.validate(bad)


def test_full_camera_replication_excludes_discovery_batch():
    from strategy_v2.mini_replication import results
    data=results()
    repeats,all_rounds=data["replications"],data["all_rounds"]
    assert (repeats["starts"],all_rounds["starts"])==(1920,2880)
    assert repeats["win"]["zero"]-repeats["win"]["stock"]==13+41
    assert all_rounds["win"]["zero"]-all_rounds["win"]["stock"]==63+13+41
    for result in (all_rounds,repeats):
        for metric in ("win","clean_win","alerts","risk","press600"):
            z=result[metric]
            assert z["added"]-z["lost"]==z["zero"]-z["stock"]
