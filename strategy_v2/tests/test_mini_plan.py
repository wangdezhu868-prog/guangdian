"""The specialized policy must use only believed positions, in both seats."""
import csv
import numpy as np
import pytest
import warp as wp

from strategy_v2 import mini_plan as c, mini_plan_score as audit
from strategy_v2.mini_plan_kernel import merge,reconsider
from strategy_v2.mini_plan_warp import plans
from strategy_v2.portable.belief import BELIEF_DIM,BELIEF_SLOTS,SUMMARY_DIM
from strategy_v2.skills import SkillLibraryGPU

DATA=c.ROOT/"results/mini_routes"


def test_generated_sources_and_schedule():
    assert c.gen.generated()==c.gen.TARGET.read_text(encoding="utf8")
    for _,_,group in c.batches():
        t=c.schedule(group).reshape(len(c.ARMS),len(group),-1)
        assert t.shape==(8,120,402)
        assert (t==t[:1]).all() and (t[:,:,0]==1).all()
        assert (t[:,:,2:]%2==t[:,:,1:2]).all()


@pytest.mark.parametrize("side",[0,1])
@pytest.mark.parametrize("me,piece,opp,age,expected",[
    ((2200,1000),(1500,1000),(850,1000),0.,{"push","open","window","rolling"}),
    ((2100,1000),(1500,1000),(1300,1000),0.,{"push","open"}),
    ((2500,1000),(1500,1000),(2100,1000),0.,{"entry","open"}),
    ((2200,1000),(1500,1000),(850,1000),1.801,set(c.ARMS)),
    ((1450,1000),(190,700),None,99.,{"edge"}),
    ((1450,1000),(190,1300),None,99.,{"edge"}),
    ((1450,1000),(190,674),None,99.,set(c.ARMS))])
def test_vetoes(side,me,piece,opp,age,expected):
    def xy(p):
        if p is None:
            return -1.,-1.
        return (3000-p[0],p[1]) if side else p
    car=np.array([*xy(me),*xy(opp),0.,0.,float(opp is not None)],np.float32)
    kin=np.array([*xy(opp),0.,0.,age,0.,0.,0.],np.float32)
    tr=np.zeros((BELIEF_SLOTS,BELIEF_DIM),np.float32)
    tr[:,4]=-1.
    tr[7]=[*xy(piece),side,1.,0.,1.,0.,1.,0.]
    summary=np.zeros(SUMMARY_DIM,np.float32)
    n=len(c.ARMS)
    wp.init()
    with wp.ScopedDevice("cpu"):
        cars,tracks,sums,kin=[wp.array(np.tile(x,(n,2)+(1,)*x.ndim),dtype=float)
                              for x in (car,tr,summary,kin)]
        seats=wp.full(n,side,dtype=int)
        active=wp.full(n,1,dtype=int)
        ticks=wp.zeros(n,dtype=int)
        scores=wp.zeros((n,64),dtype=float)
        routes=wp.zeros((n,64,12),dtype=float)
        features=wp.zeros((n,64,6),dtype=float)
        pp=wp.zeros((n,64),dtype=int)
        stats=wp.zeros((n,8),dtype=int)
        trace=wp.zeros((1,1,len(c.FIELDS)),dtype=float)
        ref=SkillLibraryGPU(n,device="cpu")
        ref.evaluate(cars,tracks,sums,kin,ticks,active,golden=True)
        wp.launch(plans,(n,64),[1,seats,cars,tracks,sums,kin,ticks,active,scores,routes,features,pp])
        wp.launch(merge,n,[0,1,seats,active,cars,kin,ref.cand_score,scores,routes,features,
                  ref.best_score,ref.best_aff,ref.best_route,ref.best_pphase,stats,trace])
        assert not stats.numpy()[:,0].any()
        valid=ref.best_aff.numpy()[:,side,10,0]>.5
        assert {a for a,v in zip(c.ARMS,valid) if v}==expected
        assert np.ptp(ref.best_aff.numpy()[:,1-side,10,0])==0
        if "open" in expected and "lag" not in expected:
            row=dict(zip(c.FIELDS,trace.numpy()[0,0]))
            assert audit.classify(dict(row,tick=0),dict(steps=30,first_fix=0))["alone"]
        if expected=={"edge"}:
            p=ref.best_route.numpy()[-1,side,10]
            assert p[4]==p[6] and abs(p[5]-p[7])>50.


@pytest.mark.parametrize("tick,phase,delta,renew",[
    (8,1,250.,False),(9,1,250.,True),(12,3,450.,False),(12,2,180.,False)])
def test_only_shorten_before_push(tick,phase,delta,renew):
    wp.init()
    n=len(c.ARMS)
    with wp.ScopedDevice("cpu"):
        seat=wp.zeros(n,dtype=int)
        active=wp.full(n,1,dtype=int)
        cars=wp.full((n,2,7),1000.,dtype=float)
        ticks=wp.full(n,30*tick,dtype=int)
        selected=wp.full((n,2,12,12),1000.,dtype=float)
        aff=wp.full((n,2,12,6),1.,dtype=float)
        skill=wp.full((n,2),10,dtype=int)
        phases=wp.full((n,2),phase,dtype=int)
        route=np.full((n,2,6,2),1000.,np.float32)
        route[:,:,:,0]+=delta
        meta=np.zeros((n,2,2),np.float32)
        meta[:,:,1]=8.
        switch=wp.zeros((n,2),dtype=int)
        stats=wp.zeros((n,8),dtype=int)
        trace=wp.zeros((1,tick+1,len(c.FIELDS)),dtype=float)
        wp.launch(reconsider,n,[tick,1,seat,active,cars,ticks,selected,aff,skill,phases,
                    wp.array(route),wp.array(meta),wp.zeros((n,2,3),dtype=float),skill,switch,stats,trace])
        assert not switch.numpy()[:,1].any()
        assert switch.numpy()[:,0].tolist()==[int(renew and a in ("late","rolling")) for a in c.ARMS]
        assert (stats.numpy()[:,6]==int(renew)).all()


def test_archive():
    data=audit.scores(DATA)
    assert data==c.read(DATA/"score.json")
    assert data["boards"]==120 and data["starts"]==960
    assert data["planning"]["ticks"]["blocked"]<=data["planning"]["ticks"]["improved"]
    assert data["totals"]["lag"]["wire"]==0
    for name in ("clock","stage"):
        z=data["planning"]
        for count in ("lost","blocked","alone","carried_with_loss"):
            assert sum(v[count][0] for v in z[name].values())==z["ticks"][count]


def test_review():
    from strategy_v2.mini_plan_view import page
    html=page(DATA)
    assert html==(DATA/"view.html").read_text(encoding="utf8")
    assert "/*events*/" not in html and "https://" not in html


def test_corrupt_event():
    path=DATA/"fixed_80100000_events.csv"
    with path.open(encoding="utf8",newline="") as f:
        row=next(r for r in csv.DictReader(f) if float(r["lost"])>=0)
    game=dict(steps=12000,first_fix=0)
    assert audit.classify(row,game)["lost"]
    for k,v in (("eta",99),("risk",-1),("reason",0),("age",2),("tick",400)):
        with pytest.raises(ValueError):
            audit.classify(dict(row,**{k:v}),game)
