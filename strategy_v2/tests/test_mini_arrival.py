"""Independent timeline checks for the old, whole-period arrival counter."""
from itertools import product
import json

import pytest
from strategy_v2 import mini_arrival as a


def test_every_last_substep_and_sample():
    # A sample at absolute 5 ms step k acts before the physics of step k.
    for dr,k,played in product((0,1),range(30),range(1,31)):
        slots=[19,k,(k+2)%30]
        total=(1+dr)*30+played
        physical=[(dr+t)*30+offset for t,offset in enumerate(slots)]
        row=a.correct(total,dr,2,1,slots)
        assert row["source"]==1 and row["arrival"]==k
        assert row["period_steps"]==played
        assert row["arrivals"]==sum(step<total for step in physical)
        assert row["post_goal"]==int(k+1>played)
        assert row["reversals_min"]==row["reversals_max"]==int(k<played)


def test_delayed_first_and_full_period():
    row=a.correct(30,1,0,0,[25])
    assert row["source"]==-1 and row["arrival"] is None
    assert row["arrivals"]==row["post_goal"]==0
    assert a.correct(60,1,1,0,[29,0])["arrivals"]==1
    assert a.correct(31,1,1,0,[29,0])["arrivals"]==0
    assert a.correct(12000,0,400,399,[29]*400)["reversals_min"]==399


def test_reversal_envelope_by_explicit_history():
    # Single-axis sign histories witness both extrema, including zero commands.
    samples=[6,2,12,18]
    possible={}
    for values in product((-1,0,1),repeat=4):
        events=[(i*30+k,x) for i,(k,x) in enumerate(zip(samples,values,strict=True))]
        def flips(until):
            previous=count=0
            for step,x in events:
                if step>=until:
                    break
                count+=int(previous*x<0)
                previous=x
            return count
        possible.setdefault(flips(120),set()).add(flips(100))
    for old,truth in possible.items():
        row=a.correct(100,0,4,old,samples)
        assert (row["reversals_min"],row["reversals_max"])==(min(truth),max(truth))
    assert a.correct(109,0,4,3,samples)["reversals_min"]==3


@pytest.mark.parametrize("args",[
    (0,0,0,0,[0]),(31,0,1,0,[0]),(1,2,0,0,[0]),(1,0,1,1,[0]),
    (1,0,0,0,[0]),(1,0,1,0,[30]),(1,0,1,0,[-1]),(1,0,1,0,[1.5]),
])
def test_reject_bad_counters(args):
    with pytest.raises(ValueError):
        a.correct(*args)


def test_frozen_archives():
    original=dict(a.mini_plan.SEEDS)
    report,rows=a.audit()
    assert original==a.mini_plan.SEEDS
    json.dumps(report,allow_nan=False)
    assert report==a.read(a.ROOT/"results"/"mini_arrival.json")
    example=report["example"]
    assert (example["steps"],example["period_steps"],example["old_changes"])==(905,5,31)
    assert example["arrival"]==14 and example["arrivals"]==30
    assert (example["old_reversals"],example["reversals_min"],example["reversals_max"])==(2,1,2)
    archives=report["archives"]
    assert len(archives)==6 and {"mini_routes",a.REPLICATION}<=archives.keys()
    for name,expected in (("mini_routes",(1167,449979,74688,75855)),
                          (a.REPLICATION,(1170,455984,77773,78943))):
        z=archives[name]["totals"]
        assert (z["post_goal"],z["arrivals"],z["reversals_min"],z["reversals_max"])==expected
    assert len(rows)==sum(d["totals"]["post_goal"] for d in archives.values())
    assert len({tuple(r[k] for k in a.KEYS) for r in rows})==len(rows)
    for group in archives.values():
        assert group["starts"]==960 and group["totals"]["records"]==7680
        for key,total in group["totals"].items():
            assert total==sum(x[key] for x in group["arms"].values())
        for z in group["arms"].values():
            assert z["old_changes"]-z["arrivals"]==z["post_goal"]
            assert z["reversals_min"]<=z["reversals_max"]<=z["old_reversals"]
            assert z["reversals_max"]-z["reversals_min"]==z["ambiguous_reversals"]
            assert z["ambiguous_reversals"]<=z["post_goal"]<=z["records"]
            assert 0<=z["reversal_games_min"]<=z["reversal_games_max"]<=z["records"]
