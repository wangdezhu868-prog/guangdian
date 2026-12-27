import json
from pathlib import Path
import pytest
from strategy_v2 import mini_reach as r


@pytest.mark.parametrize("error",[0.,12.,24.])
def test_outer_interval_contains_bounded_reversals(error):
    for initial in (-650.,-120.,0.,250.,640.):
        for accel in (-2070.,0.,2070.):
            # Constant past velocity, unknown independent errors at either end.
            gap=.15
            for sign in (-1.,1.):
                x,y=-initial*gap+sign*error,-sign*error
                for i in range(0,116,3):
                    t=i*.005
                    lo,hi=r.interval(x,y,gap,t,t+.005,error)
                    for offset in (0.,.0025,.005):
                        p=r.position(0.,initial,accel,t+offset)
                        assert lo-1.e-6<=p<=hi+1.e-6


def test_impossible_measurement_rejects_release():
    args=((0.,0.),(650.,0.),.28)
    assert not r.permit(*args,None,(460,800),.15,.15)
    assert not r.permit(*args,(460,600),(460,800),.15,.15)
    assert not r.permit(*args,(460,800),(460,800),.15,.5)
    assert not r.permit(*args,(460,800),(460,800),.15,float("nan"))
    assert r.permit(*args,(460,760),(460,800),.15,.15)
    with pytest.raises(ValueError):
        r.interval(0.,300.,.15,0.,.28,0.)


@pytest.mark.parametrize("fn,name",[(r.study,"reach"),(r.rescan,"rescan")])
def test_reach_recount(fn,name):
    file=Path(__file__).parents[1]/"results"/"mini_corridor"/(name+".json")
    data=fn()
    assert json.loads(json.dumps(data,allow_nan=False))==json.loads(file.read_text(encoding="utf8"))
    for result in data.values():
        assert result["branches"]==355
        if fn==r.study:
            assert result["mixed"]>0 and result["policies"]["relative"]["overlap"]>0
            assert result["policies"]["reach_12"]["released"]==0
        else:
            policies=result["policies"]
            assert 0<policies["24"]["released"]<=policies["12"]["released"]<=policies["0"]["released"]
            assert all(not z["overlap"] and z["clear"]==z["released"] for z in policies.values())


def test_gmr_wait_limits():
    from strategy_v2.mini_cross_stop import brake,overlap_before
    for entry in (150,300,450,648):
        short,vs=brake(entry,160,150,1.)
        assert short[-1]==pytest.approx(.15*entry)
        assert vs==pytest.approx(entry)
        fast,vf=brake(entry,10,150,1.)
        assert vs>vf>=0. and fast[-1]<short[-1]
        for path in (fast,short):
            assert all(0<=a<=b for a,b in zip(path,path[1:]))
    assert not overlap_before((0.,2.),330.,0.,0.,0.,0.,294.)
    assert overlap_before((0.,2.),296.,0.,0.,0.,0.,294.)
    assert not overlap_before((0.,2.),296.,400.,0.,0.,0.,294.)


def test_stop_archive():
    from strategy_v2.mini_cross_stop import report
    file=Path(__file__).parents[1]/"results"/"mini_corridor"/"stop.json"
    groups=report()
    assert groups==json.loads(file.read_text(encoding="utf8"))
    for g in groups.values():
        assert len(g["rows"])==24 and g["branches"]==355
        for z in g["rows"]:
            assert 0<=z["already_overlap"]<=z["before_294"]<=z["before_328"]<=355
            assert 0<=z["restored_clear"]<=z["allowed"]<=355
