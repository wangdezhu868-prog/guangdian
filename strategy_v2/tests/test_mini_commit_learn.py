import numpy as np
import pytest

from strategy_v2 import mini_commit as c,mini_commit_learn as ml


DATA=c.ROOT/"results/mini_interrupt"


def test_disjoint_boards_and_locked_model():
    before={k[0] for _,_,layout in c.batches() for k in layout}
    with ml.unseen():
        after={k[0] for _,_,layout in c.batches() for k in layout}
    assert not before.intersection(after)
    assert len(before)==len(after)==120
    model=ml.check(DATA)
    assert set(model)==set(ml.ACTIONS[1:]) and "any" not in ml.ACTIONS
    assert c.read(DATA/"design.json")["n"]==340


def test_features_ignore_outcomes_and_future():
    e=dict(allowed={"now"},pushing=False,now=1.5,birth=.5,expiry=2.,current=0,phase=1,pp=3,
           incumbent=1,seen=0,remaining=1600.,replacement=1200.)
    np.testing.assert_array_equal(ml.features(e),ml.features(dict(e,role="ppo",winner=1,wire=25)))
    assert ml.features(e)[-1]==400.
    with pytest.raises(ValueError):
        ml.features(dict(e,pushing=True))
    with pytest.raises(ValueError):
        ml.estimate(ml.check(DATA),np.full((1,len(ml.INPUTS)),np.nan))


def test_heldout_archive_and_causal_selection():
    result=ml.evaluate(DATA)
    assert c.read(DATA/"selection.json")==result
    z=result["result"]
    assert z["summary"]["n"]==960
    assert sum(z["choices"].values())==len(result["decisions"])==z["opportunities"]
    with ml.unseen():
        keys,groups,ticks,x=ml.samples(DATA/"matches")
    assert len(keys)==len(groups)==len(x)==len(ticks)
    for d in result["decisions"]:
        i=keys.index(tuple(d["key"]))
        assert d["choice"]==ml.ACTIONS[np.argmax(d["gains"])] and d["gains"][0]==0
        assert d["tick"]==ticks[i]==groups[i]["now"]["first"]>=0
        arm=groups[i][d["choice"]]
        assert arm["wire"]<0 or arm["wire"]>=arm["first"]>=ticks[i]
