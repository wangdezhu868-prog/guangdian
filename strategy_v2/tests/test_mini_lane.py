"""Portable, CPU-only replay of the observed lane choice and shared golden periods."""
import csv
import copy

import numpy as np
import pytest

from strategy_v2 import mini_gmr, mini_lane as p, mini_lane_motion as drive
from strategy_v2 import mini_lane_score as reg, mini_lane_match as m, mini_lane_gold as extra


def first():
    path=reg.DEST/f"fixed_{p.START['fixed']}.csv"
    with path.open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    obs=reg.read(path.with_suffix(".json"))["observations"][0]
    group={r["arm"]:reg.parse(r) for r in rows[::len(p.keys(0))]}
    return group,obs


def packet(archive):
    return tuple(np.array([archive[k]],np.float32) for k in ("car","cmd","frame"))


def test_first_replays_but_signed_and_own_have_different_preferences():
    group,obs=first()
    reg.validate_pair(group,obs)
    assert group["signed"]["lane"]=="-2" and group["own"]["lane"]=="0"
    assert group["own"]["own"]==0 and group["signed"]["own"]==7
    # Changing a non-duplicated lane in the input CSV should fail even if its score remains.
    group["signed"]["lane"]="8"
    with pytest.raises(ValueError,match="replay"):
        reg.validate_pair(group,obs)


def test_equal_controls_and_healthy_steps_are_checked():
    group,obs=first()
    group["center"]["turns"]+=1
    with pytest.raises(ValueError,match="identical lanes"):
        reg.validate_pair(group,obs)
    group["center"]["steps"]-=1
    with pytest.raises(ValueError,match="coverage"):
        reg.validate_pair(group,obs)


def test_mirror_only_x_and_labels_not_y():
    _,obs=first()
    car,cmd,frame=packet(obs)
    ok,mask=p.eligible(car,cmd,frame,np.array([0]))
    q=p.recommend(car[0,0],0,frame[0,mask[0]])
    car[:,[0,2]]=3000.-car[:,[0,2]]
    car[:,4]*=-1
    cmd[:,0]*=-1
    frame[:,:,0]=np.where(frame[:,:,0]>=0,3000.-frame[:,:,0],-1.)
    frame[:,:,2]=np.where(frame[:,:,2]>=0,1-frame[:,:,2],-1.)
    good,mirror=p.eligible(car,cmd,frame,np.array([1]))
    assert ok[0] and good[0] and np.array_equal(mask,mirror)
    assert p.recommend(car[0,0],1,frame[0,mirror[0]])==q
    car[0,6]=0
    assert not p.eligible(car,cmd,frame,np.array([1]))[0][0]


def test_one_shot_blind_and_no_intervention_after_reacquisition():
    group,obs=first()
    car,cmd,frame=packet(obs)
    push=p.Push(["own"],[0])
    assert not np.array_equal(push.step(0,car,cmd,frame),cmd)
    car[0,6]=0
    assert not p.fresh(1)
    for t in (1,2):
        assert not np.array_equal(push.step(t,car,cmd,frame),cmd)
    assert np.array_equal(push.step(3,car,cmd,frame),cmd)
    assert push.log[0]["end"]=="blind" and not push.active
    car[0,6]=1
    for t in range(4,10):
        assert np.array_equal(push.step(t,car,cmd,frame),cmd)
    assert push.log[0]["start"]==0 and push.log[0]["controls"]==3
    with pytest.raises(ValueError,match="lane clock"):
        push.step(12,car,cmd,frame)


def test_gates_and_symmetric_request():
    a=p.steer([1600,1000],0,1000,False,(0,2400,1000,0,0),0)
    b=p.steer([1400,1000],1,1000,False,(0,600,1000,0,0),0)
    assert a==((-.65,0.),"active",True) and b==((.65,0.),"active",True)
    assert p.steer([1600,1000],0,1000,True,(0,1100,1000,0,0),0)[1]=="rival"
    assert p.steer([1600,1000],0,1000,True,(0,1000,1000,600,0),0)[1]=="rival"
    assert p.steer([2470,1000],1,1000,False,(0,2900,1000,0,0),0)[1]=="done"


def test_first_and_second_minutes_use_same_phase():
    from strategy_v2 import mini_pulse
    for domain,start in p.START.items():
        s=start+17
        x=drive.clocks([s,s],domain)
        assert x.shape==(2,802) and np.array_equal(x[0],x[1]) and x[0,0]==1
        beat,mcu=mini_gmr.phase(mini_gmr.SEEDS[domain]+s%60)
        for i in (0,1):
            wire=mini_pulse.compile_clock(mini_gmr.costs(s+i*1000000),beat,mcu,True)
            active=np.flatnonzero((wire!=mini_pulse.HOLD)&(wire!=0))
            head=active[np.r_[True,np.diff(wire[active])!=0]]
            assert np.array_equal(head-np.arange(400)*30,x[0,2+400*i:402+400*i])


def test_shared_rerack_only_for_draws():
    tie=dict(winner=-1,side=1,ram=0,pin=0,resets=0)
    gold=dict(winner=1,side=1,alerts=1)
    r=m.resolve(tie,gold)
    assert r["gold_win"]==r["win"]==r["flagged"]==1 and not r["weigh"]
    r=m.resolve(dict(tie,winner=0),gold)
    assert r["loss"] and not r["gold"] and not r["flagged"]
    assert m.resolve(tie,dict(gold,winner=-1))["weigh"]==1
    with pytest.raises(ValueError,match="unresolved"):
        m.validate(dict(gold,valid=1,health=0,seconds=0.,steps=12000,press=1,turns=1))


def test_discard_invalid_golden_only_when_needed_by_any_policy():
    g,_=first()
    for r in g.values():
        r["winner"]=0
    k=("fixed",0,"ppo",0)
    h=("fixed",1,"ppo",0)
    pairs={k:g,h:copy.deepcopy(g)}
    pairs[h]["whole"]["winner"]=-1
    invalid={i:dict(valid=0,winner=-1,health=1,side=0,alerts=0) for i in extra.OFFSETS}
    r=m.combine(pairs,{k:invalid,h:invalid})
    assert r["common"]==1 and r["excluded"]==[list(h)]
    assert r["compare"]["own-whole"]["win_pp"]==dict(mean=0.,ci95=[0.,0.])


def test_weight_still_unresolved_and_replica_required():
    a=dict(arm="lag",winner=-1,side=0,valid=1,health=0,seconds=0.,steps=12000,press=1,turns=1,alerts=0)
    m.validate(a)
    extra.same([a,dict(a,arm="late")])
    with pytest.raises(ValueError,match="replica"):
        extra.same([a,dict(a,arm="late",winner=1)])


def test_forest_grouping_and_candidate_deduplication():
    from strategy_v2 import mini_lane_learn as forest
    for domain,first_seed in p.START.items():
        for k in p.keys(first_seed+39,2):
            assert forest.held((domain,*k))==(k[0]==first_seed+40)
    group,obs=first()
    candidates=forest.options(obs,0)
    assert len(candidates)==3
    assert all(s==group[arm]["lane"] and np.isfinite(f).all() for arm,(s,f) in candidates.items())
    assert forest.decision(None,{})==("whole",None)
    unseen=("noise",p.START["noise"]+40,"raid",0)
    with pytest.raises(ValueError,match="training leakage"):
        forest.train({unseen:{}},{})


def test_low_advantage_abstains_and_future_labels_are_not_features():
    from strategy_v2 import mini_lane_learn as forest
    import types
    _,obs=first()
    x=forest.options(obs,0)
    y=forest.options(dict(obs,after=45,winner=1,role="br2",press=999,first=0),0)
    for arm in x:
        assert np.array_equal(x[arm][1],y[arm][1])
    def choose(score):
        model=types.SimpleNamespace(predict=lambda a:np.full(len(a),score))
        return forest.decision(model,x)[0]
    assert choose(.04)=="whole" and choose(.06)=="own"


def test_portable_advisor_refuses_early_stale_or_unavailable():
    from strategy_v2 import mini_lane_advisor as advisor
    model=advisor.load()
    _,obs=first()
    for case in (None,dict(obs,tick=1),dict(obs,tick=p.END),
                 dict(obs,car=obs["car"][:6]+[0.]),dict(obs,frame=[[-1.]*4]*32)):
        assert advisor.suggest(model,case,0)==dict(arm="whole",lane="pass",advantage=None)
    with pytest.raises(ValueError,match="invalid packet"):
        advisor.suggest(model,dict(obs,cmd=[float("nan"),0.]),0)
    a=advisor.suggest(model,obs,0)
    assert a==advisor.suggest(model,dict(obs,role="raid",winner=1,seed=0),0)
    assert set(a)=={"arm","lane","advantage"}


def test_portable_held_out_and_bad_node():
    from strategy_v2 import mini_lane_advisor as advisor
    assert advisor.audit()==(318,105)
    data=reg.read(advisor.HERE/"advisor.json")
    data["trees"][0][0][0]=0
    with pytest.raises(ValueError,match="invalid node"):
        advisor.Forest(data)
