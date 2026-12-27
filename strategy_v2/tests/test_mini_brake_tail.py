"""Offline verification of the crossing probe and its right-censored continuation."""
import json
from pathlib import Path

import pytest

from strategy_v2 import mini_brake_tail as tail
from strategy_v2 import mini_cross_stop as old


@pytest.mark.parametrize("missing",[False,True])
def test_velocity_prefix_and_rival_schedule(missing):
    original=None
    for entry in tail.ENTRIES:
        rows=tail.prefix(entry,missing,240,600)
        xs=[p[0] for p,_,_ in rows]
        assert min(xs)>147. and xs[-1]==(1530. if missing else 1515.)
        for a,b in zip(xs,xs[1:]):
            assert (b-a)/.15==pytest.approx(entry)
        rival=[(fresh,fix) for _,fresh,fix in rows]
        if original is not None:
            assert rival==original
        original=rival
        assert rival[8]==(True,(1938.,1240.))
        assert rival[-1]==(missing,None)
    with pytest.raises(ValueError):
        tail.prefix(900,missing,240,600)


def test_same_wait_samples_then_continue_to_quantization_threshold():
    for entry in tail.ENTRIES:
        for arrival in (10,160):
            for scale in (.8,1.,1.15):
                p=tail.drive(entry,arrival,scale)
                for wait in (150,300):
                    path,v=old.brake(entry,arrival,wait,scale)
                    assert p.x[:len(path)]==pytest.approx(path,abs=1.e-8)
                    assert p.speed[wait//5]==pytest.approx(v,abs=1.e-8)
                assert all(y==0 for y in p.y)
                assert p.speed[p.rest]<=tail.REST<p.speed[p.rest-1]
                assert p.x[-1]-p.x[p.rest]<=tail.REST*(.035-.005)+1.e-8
                assert all(a<=b for a,b in zip(p.x,p.x[1:]))


def test_150_ms_sidestep_and_reflection():
    for arrival in (10,160):
        a=tail.drive(300,arrival,1.,380)
        b=tail.drive(300,arrival,1.,-380)
        stop=tail.drive(300,arrival,1.)
        k=arrival//5
        assert a.x==b.x and a.y==tuple(-v for v in b.y)
        assert a.x[:k+1]==stop.x[:k+1]
        assert a.y[k]==0 and a.y[k+1]>0
        assert a.rest>k+30 and a.speed[a.rest]<=tail.REST
        assert a.y[-1]-a.y[a.rest]<=tail.REST*(.035-.005)+1.e-8


def test_first_contact_immediately_after_wait():
    p=tail.drive(450,160,1.15)
    assert p.x[60]<114.<p.x[61]
    ages=(408.,240.,150.,-1035.,.30)
    assert not tail.overlaps(p,*ages,.30)
    assert tail.overlaps(p,*ages,.305)
    assert tail.classify(p,*ages,.52,.30)=="unknown"
    assert tail.classify(p,*ages,.52,.305)=="hit"
    assert tail.classify(p,*ages,.30,.30)=="clear"
    row=dict(age_s=.30,car=[1530.,1000.],direct=[650.,0.],tau=tail.r.H)
    sample=tail.evaluate([(row,240.,150.,-380,False)],True,450,160,1.15)
    assert sample["counts"]["denied_tail_hit"]>0
    assert sample["counts"]["denied_prior_hit"]==0


def test_interior_turn_and_record_support():
    # Relative Y is outside at both endpoints but briefly touches inside a
    # 5 ms step. Using rival speed zero instead of relative speed misses it.
    p=tail.Pathway((0.,2.),(0.,-.5),(0.,0.),1)
    args=(294.,294.005,-105.175,2070.,0.)
    assert not tail.overlaps(p,*args,0.)
    assert tail.r.position(args[1],args[2],args[3],.005)+.5>294.
    assert tail.overlaps(p,*args,.005)
    assert tail.wall_time(390.,600.,0.,.88)==pytest.approx((853.-390.)/600.)
    assert tail.wall_time(390.,600.,-2070.,.88) is None
    with pytest.raises(ValueError):
        tail.wall_time(900.,600.,0.,.88)
    with pytest.raises(ValueError):
        tail.overlaps(p,*args,.010)


def test_recount_and_partition():
    path=Path(__file__).parents[1]/"results"/"mini_corridor"/"tail.json"
    report=tail.report()
    assert report==json.loads(path.read_text(encoding="utf8"))
    for groups in report["groups"].values():
        assert len(groups)==4
        for g in groups:
            assert 0<=g["earlier_avoid"]<=g["triggered"]<=g["attempted"]==110
            assert len(g["rows"])==6
            for row in g["rows"]:
                c=row["counts"]
                assert c["branches"]==5*g["triggered"]==c["allowed"]+c["denied"]
                assert c["wait_hit"]==c["allowed_prior_hit"]+c["denied_prior_hit"]
                assert c["denied"]==sum(v for k,v in c.items() if k.startswith("denied_"))
                assert sum(row["paired"].values())==c["branches"]
