import csv
import numpy as np
import pytest
import warp as wp

from strategy_v2 import mini_fork as f,mini_fork_score as score
from strategy_v2.mini_fork_kernel import select,shadow_switch

ROOT=f.ROOT/"results/mini_fork"


@pytest.mark.parametrize("side",[0,1])
@pytest.mark.parametrize("t,old_age,k,reverse,names",[
    (10,100,2,False,"now late empty recent glide rescue"),
    (8,100,2,True,"now empty recent"),
    (10,100,3,False,"now"),
    (10,0.,2,False,"now occupied glide"),
    (10,.3,2,True,"now occupied"),
    (10,.45,2,True,"now recent occupied")])
def test_fork_execution(side,t,old_age,k,reverse,names):
    wp.init()
    with wp.ScopedDevice("cpu"):
        n=len(f.ARMS)
        seat=wp.full(n,side,dtype=int)
        log=wp.zeros((n,12,len(f.FIELDS)),dtype=float)
        log.numpy()[:,t,3]=3
        log.numpy()[:,t,14]=4
        switch=wp.zeros((n,2),dtype=int)
        wp.launch(shadow_switch,n,[t,seat,log,switch])
        assert switch.numpy()[:,side].all() and not switch.numpy()[:,1-side].any()
        switch.zero_()
        tracks=np.zeros((n,2,32,9),np.float32)
        way=np.zeros((n,2,6,2),np.float32)
        way[:,side,2]=[1285. if side else 1715.,800.]
        way[:,side,3]=[2586.5 if side else 413.5,800.]
        tracks[:,side,0,:2]=[1500.,800.]
        tracks[:,side,1,:2]=[1500.,1200.]
        tracks[:,side,:2,5]=1.
        tracks[:,side,:2,7]=1.
        tracks[:,side,0,4]=old_age if old_age<100 else -1
        tracks[:,side,1,4]=.3
        new=way.copy()
        new[:,side,2:4,1]=1200.
        wire=np.zeros((n,3,2),np.float32)
        wire[:,0,1]=10
        wire[:,2,1]=-1 if reverse else 0
        stats=wp.zeros((n,8),dtype=int)
        wp.launch(select,n,[t,1,seat,wp.array(tracks),wp.array(way),wp.array(new),
                  wp.full((n,2),k,dtype=int),wp.full((n,2),2,dtype=int),wp.array(wire),switch,stats,log])
        observed={f.ARMS[i] for i in np.flatnonzero(switch.numpy()[:,side])}
        expected=set(names.split())
        assert observed==expected
        assert not switch.numpy()[:,1-side].any()
        assert np.all(stats.numpy()[:,6]==switch.numpy()[:,side]*(t+1))
        assert np.all(log.numpy()[:,t,18]==np.float32(old_age))
        e=dict(allowed={"now"},pp=3,old_k=k,old_age=float(np.float32(old_age)),
               new_age=float(np.float32(.3)),tick=t,new_turn=reverse)
        assert score.allowed(e)==expected


def test_reference_both_arms():
    with (f.REFERENCE/"noise_82200000.csv").open(encoding="utf8",newline="") as file:
        rows=list(csv.DictReader(file))
    assert f.verify(rows)==240
    next(r for r in rows if r["arm"]=="now")["first"]="-2"
    with pytest.raises(ValueError,match="reference"):
        f.verify(rows)


def test_reject_invalid_shadow():
    with (ROOT/"fixed_84100000_events.csv").open(encoding="utf8",newline="") as file:
        row=next(csv.DictReader(file))
    assert score.decode([row],dict(steps=12000))[0]["fork"]==0
    for key,value in (("old_age","nan"),("fork",4),("old_x",12),("new_k",7)):
        with pytest.raises(ValueError):
            score.decode([dict(row,**{key:value})],dict(steps=12000))


def test_match_archive():
    result=score.scores(ROOT)
    assert result==f.read(ROOT/"score.json")
    assert result["boards"]==120 and result["invalid"]==0 and result["starts"]==960
    data=result["totals"]
    assert data["lag"]["wire"]==0 and data["lag"]["interrupted"]==0
    assert data["rescue"]["interrupted"]<=data["empty"]["interrupted"]<=data["now"]["interrupted"]
    p=result["proposals"]
    assert p["eligible"]==sum(p["counts"][k] for k in ("post_push","non_strip","occupied","empty"))
    for group in ("first","turns"):
        assert sum(x["n"] for x in p[group].values())==data["now"]["interrupted"]
        assert sum(x["changed"] for x in p[group].values())==data["now"]["immediate"]
        assert sum(x["added"]-x["lost"] for x in p[group].values())==data["now"]["wins"]-data["lag"]["wins"]


def test_independent_boards_and_all_arms_replay():
    from strategy_v2 import mini_fork_verify as verify
    root=f.ROOT/"results/mini_witness"
    assert verify.design()==f.read(root/"design.json")
    with (ROOT/"fixed_84100000.csv").open(encoding="utf8",newline="") as games, (
        ROOT/"fixed_84100000_events.csv").open(encoding="utf8",newline="") as stream:
        rows=list(csv.DictReader(games))
        events=list(csv.DictReader(stream))
    assert verify.match_archive(rows,events)==f.read(root/"replay.json")
    events[0]["tick"]="2"
    with pytest.raises(ValueError,match="CUDA replay"):
        verify.match_archive(rows,events)
    used={s for _,_,group in f.batches() for s,*_ in group}
    with verify.new_boards():
        other={s for _,_,group in f.batches() for s,*_ in group}
    assert not used&other and len(used)==len(other)==120
    assert f.SEEDS==verify.FIRST
    data=verify.confirm(root/"matches")
    assert data==f.read(root/"matches/score.json")
    assert data["boards"]==120 and data["starts"]==960 and data["invalid"]==0
