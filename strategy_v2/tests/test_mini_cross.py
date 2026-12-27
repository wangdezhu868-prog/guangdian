import numpy as np
import pytest

from strategy_v2 import mini_corridor as geo,mini_cross as c,mini_cross_score as audit


def test_grouped_phases_and_new_seeds():
    old={s for plan in (c.y,c.y.s,c.g) for _,_,batch in plan.batches() for s,_,_ in batch}
    cases=set()
    for domain,start,group in c.batches():
        table=c.schedule(group).reshape(8,120,402)
        assert np.all(table==table[0]) and np.all(table[:,:,0]==1)
        for i,(s,role,side) in enumerate(group):
            assert s not in old and (s,role,side) not in cases
            cases.add((s,role,side))
            beat,driver=c.g.phase(c.g.SEEDS[domain]+s-c.SEEDS[domain])
            assert np.array_equal(table[0,i,2:],(c.g.timeline(c.g.costs(s),beat,driver,True)+4999)//5000)
    assert len(cases)==960


@pytest.mark.parametrize("axis,sign",[(0,1),(0,-1),(1,1),(1,-1)])
def test_motion_changes_clearance_after_waypoint(axis,sign):
    def v(x,y):
        return (sign*x,y) if axis==0 else (y,sign*x)
    origin=v(0,0)
    direct=v(600.,0.)
    anchor=v(400.,370.)
    assert not geo.static(origin,anchor,direct,.15)
    # The rival starts crossing AFTER reaching the short waypoint.
    velocity=v(0.,-200.)
    assert geo.moving(origin,anchor,direct,.15,velocity)
    d=geo.decisions(origin,anchor,velocity,direct,.15,0.)
    assert d["latest"] and d["predict"] and not d["relative"] and not d["guard"]
    assert geo.decisions(origin,anchor,v(0.,200),direct,.15,0.)["guard"]
    assert not geo.decisions(origin,anchor,v(0.,200),direct,.15,.45)["guard"]
    assert not geo.decisions(origin,anchor,v(0.,200),direct,.15,.6)["relative"]
    assert geo.crosses(v(328.,-100.),v(328.,100.))


def test_real_future_not_extrapolated_past_goal():
    params=((0.,0.),(380.,400.),(380.,310.))
    assert geo.audit_segment(*params,None,(650.,0.),.28,294.) is None
    assert geo.audit_segment(*params,(380.,240.),(650.,0.),.28,294.)
    assert not geo.audit_segment(*params,(380.,380.),(650.,0.),.28,294.)
    with pytest.raises(ValueError):
        geo.decisions((1.,2.),(1.,2.),(1.,2.),(np.nan,1.),.28,.15)


def example():
    return dict(tick=5,age_plus_one=2,visible=1,kin_age=0.,bits=0,tau=.28,
        mx=1000.,my=1000.,fx=1400.,fy=1000.,ax=1400.,ay=1000.,vx=0.,vy=0.,dx=650.,dy=0.,
        x=1000.,y=1000.,op_x=1400.,op_y=1390.,op_anchor_x=1400.,op_anchor_y=1200.,
        op_150_x=1400.,op_150_y=1450.,op_300_x=1400.,op_300_y=1510.)


def test_consumed_frame_differs_from_visible_cache():
    game=dict(first_fix=2,steps=260)
    e=audit.classify(example(),game)
    assert e["phase"]=="held" and e["underaged"] and e["vacated"] and e["clear"]
    z=example()
    z.update(op_150_y=1230.,op_300_y=1210.)
    assert audit.classify(z,game)["contact"]
    assert audit.tally([e,audit.classify(z,game)])["return_risk"]==1
    z.update(op_300_x=-1.,op_300_y=-1.)
    assert audit.classify(z,dict(game,steps=210))["unknown"]
    for change in (dict(bits=16),dict(visible=0),dict(kin_age=.15),dict(op_x=float("nan")),
                   dict(tick=6),dict(age_plus_one=5)):
        with pytest.raises(ValueError):
            audit.classify(dict(example(),**change),game)


def test_warp_hold_only_updates_one_observer():
    import warp as wp
    from strategy_v2.mini_cross_kernel import once
    wp.init()
    with wp.ScopedDevice("cpu"):
        seat=np.arange(16,dtype="i4")%2
        raw=np.arange(16*2*7,dtype="f4").reshape(16,2,7)
        src=wp.array(raw)
        out=wp.empty_like(src)
        for tick in (0,30,60,90,120,150,180):
            wp.launch(once,(16,2),[2,wp.array(seat),wp.full(16,tick,dtype=int),src,out])
            expect=raw.copy()
            if tick in (30,150):
                expect[[4,5],[0,1],2:]=[-1.,-1.,0.,0.,0.]
            np.testing.assert_array_equal(out.numpy(),expect)
            np.testing.assert_array_equal(src.numpy(),raw)


@pytest.mark.parametrize("age",[0,1,2,3,4])
def test_warp_choice_matches_independent_geometry(age):
    import warp as wp
    from strategy_v2.mini_cross_kernel import act
    wp.init()
    rng=np.random.default_rng(538)
    n=128
    total=8*n
    def tile(array):
        return np.concatenate([array]*8,axis=0)
    s=np.arange(total,dtype="i4")%2
    idx=np.arange(total)
    cars=np.zeros((total,2,7),dtype="f4")
    cars[:,:,:2]=[1500.,1000.]
    cars[:,:,6]=float(age==0)
    route=np.zeros((total,2,6,2),dtype="f4")
    route[:,:,0,:]=[2300.,1000.]
    anchors=tile(rng.uniform([1750,400,-800,-800],[2120,1600,800,800],(n,4)).astype("f4"))
    cars[idx,s,2:6]=anchors
    t=16
    last=np.column_stack((np.full(total,t-age+1,dtype="f4"),anchors))
    cmd=np.zeros((total,4),dtype="f4")
    cmd[idx,2*s+1]=.38
    stock=np.zeros((total,5),dtype="i4")
    stock[:,0]=1
    with wp.ScopedDevice("cpu"):
        inputs=[wp.array(a) for a in (s,np.full(total,t*30,"i4"),np.ones(total,"i4"),cars,
            np.zeros((total,2,8),"f4"),np.zeros((total,2),"i4"),route,stock,cmd,last,
            np.zeros((total,6),"i4"),np.zeros((n,t+1,len(c.FIELDS)),"f4"))]
        wp.launch(act,total,[t,n,*inputs])
        actual=inputs[8].numpy()
        actions=inputs[-2].numpy()[:,4]
    for i in range(total):
        choices=geo.decisions((1500.,1000.),anchors[i,:2].tolist(),anchors[i,2:].tolist(),(650.,0.),.28,age*.15)
        key=c.ARMS[i//n]
        change=choices.get(key,key=="late" and age!=0)
        assert actions[i]==int(change)
        if change:
            cmd[i,2*s[i]:2*s[i]+2]=[0. if key=="late" else .65,0.]
    np.testing.assert_allclose(actual,cmd,atol=1.e-6)


def test_recount_if_archived():
    root=c.ROOT/"results/mini_cross"
    if not (root/"score.json").exists():
        pytest.skip("optional real GPU archive")
    result=audit.scores(root)
    assert result==c.read(root/"score.json")
    assert result["boards"]==120 and result["invalid"]==0
    for k in c.ARMS:
        z=result["totals"][k]
        for split in ("domain","role"):
            for key in ("wins","wire","alerts","risk","press600","clean","actions"):
                assert sum(r[k][key] for r in result[split].values())==z[key]
        if k!="lag":
            r=result["paired"][k]
            assert r["added"]-r["lost"]==z["wins"]-result["totals"]["lag"]["wins"]
