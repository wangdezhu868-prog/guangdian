"""G11 inference, replay parity, blinding and motion pass-through."""
import numpy as np
import pytest
from strategy_v2.g11_policy import Driver,OUT,pick,route
from strategy_v2.g11_check import run
from strategy_v2.g11_watch import install
from strategy_v2.g11_data import encode,readings,FT
from strategy_v2.g11_audit import audit,evaluation
from strategy_v2.g11_report import verify


def frame(ns,on=0,age=7):
    names=("front","left","rear","right")
    return dict(valid=True,faces=[dict(name=name,pressed=j==on,age_ms=age,quality=.8,valid=True,
                         sample_ns=ns-int(age*1.e6)) for j,name in enumerate(names)])


def test_prefix_only():
    verify()
    z,_=audit("main")
    before=encode(z)
    for k in ("local","tracks"):
        z[k][:,:,FT+1:]=0.
    for k in ("cmd","pressure"):
        z[k][:,:,FT:]=0.
    z["cmd"][:,:,:,1]=0.
    z["state"][:,:,1]=0.
    for k in ("winner","contact","score","active","foul_counts","qpos","colors","dr"):
        del z[k]
    after=encode(z)
    for k in ("hist","tr","st"):
        np.testing.assert_array_equal(before[k][:,0],after[k][:,0])
    np.testing.assert_array_equal(readings(before)[:,0],readings(after)[:,0])


def test_guard():
    assert pick(np.array([.08,.09,.1,.2]),np.array([1,1,0,1],bool),
                np.array([0,0,0,1],bool)).tolist()==[False,True,False,False]
    a=np.array([[0.,.3],[.5,.3],[.4,0.],[0.,0.]])
    assert route(a,a>=0,a<0).tolist()==[3,2,2,0]
    d=Driver()
    d.observe(20,None,None,None,0,None)
    assert d.last["advice"]=="ppo"
    with pytest.raises(ValueError):
        d.observe(20,None,None,None,0,None)
    d.observe(24,None,None,None,0,None)
    assert d.stage is None
    run()


def test_archived_match():
    d,_=evaluation()
    bits=readings(d)
    with np.load(OUT/"predictions.npz") as f:
        act=f["fused"]
        scores=f["adv"]
    driver=Driver()
    for i in np.flatnonzero(d["keep"]):
        driver.reset()
        action=0
        for j,t in enumerate((20,24)):
            if not d["active"][i,j] or driver.stage is None:
                break
            q=driver.observe(t,d["hist"][i,j],d["tr"][i,j],d["st"][i,j],int(d["side"][i]),bits[i,j])
            assert abs(q["estimate"]-scores[i,j])<=1.e-6
            action={"ppo":0,"early":2,"late":3}[q["advice"]]
        assert action==act[i]


@pytest.mark.parametrize("team",["red","white"])
def test_read_only_controller(team):
    from strategy_v2.portable_runtime import PhaseLivePolicy
    path=str(OUT.parent/"ppo_generalist"/"policy_best.onnx")
    policy=PhaseLivePolicy(team,regular_model=path,golden_model=path)
    observation=dict(units="mm",frame="field",pieces=[dict(team=team,x=1050.,y=860.,value=3)])
    def trace(w=None,missing=()):
        policy.reset(golden=True)
        cmds=[]
        for i in range(30):
            now=5_000_000_000+150_000_000*i
            kw=dict(own_xy=(1450.,960.),elapsed_s=i*.15)
            r=(w.command(observation,touch=None if i in missing else frame(now,i%4),now_ns=now,**kw)
                if w else policy.command(observation,**kw))
            cmds.append(tuple(r[k] for k in ("action","skill","vx_m_s","vy_m_s")))
        return cmds
    baseline=trace()
    w=install(policy)
    with pytest.raises(ValueError):
        install(policy)
    assert trace(w)==baseline and w.error is None
    assert 20 in w.readings and "estimate" in w.readings[20]
    assert trace(w,range(30))==baseline and w.readings[24]["reason"]=="touch_unavailable"
    assert trace(w,{19})==baseline and w.readings[20]["reason"]=="touch_unavailable"
    assert w.readings[24]["reason"]=="touch_unavailable"
    assert trace(w,{18})==baseline and w.readings[20]["reason"]=="touch_unavailable"
    assert 24 in w.readings and "estimate" in w.readings[24]
