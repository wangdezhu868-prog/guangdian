"""Secondary G7 skill/command telemetry and independent NumPy diagnostic checks."""
from copy import deepcopy
import numpy as np
import pytest
from strategy_v2.g7_intent import Intent,forecast
from strategy_v2.g7_data import OUT,read,digest,load
from strategy_v2.g7_skill_data import labels
from strategy_v2.g7_check import run
from strategy_v2.g7_report import check_fit


def test_numpy_and_fixtures():
    run()
    assert digest(OUT/"g7_cpu.zip")==read(OUT/"package.json")["sha256"]
    skill=Intent()
    fixtures=read(OUT/"fixture.json")
    batch=np.asarray([f["frames"] for f in fixtures])
    q,s,r=forecast(batch,skill.params)
    for prob in (q,s,r):
        np.testing.assert_allclose(prob.sum(-1),1.,atol=2.e-6)
    with pytest.raises(ValueError):
        skill.predict(np.zeros((4,28)))
    with pytest.raises(ValueError):
        skill.predict(np.full((3,28),np.nan))


def test_opponent_target_isolated():
    _,d=check_fit()
    before=d["x"].copy()
    k=d["eligible"]&d["keep"]
    old_now,old,old_delta=labels(d,"train")
    old_f=forecast(d["frames"][k][:5],Intent().params)
    d["skill"][:]=11
    d["cmd"][:]=2
    now,after,delta=labels(d,"train")
    assert np.array_equal(now,old_now)
    assert not np.array_equal(old,after)
    assert not np.array_equal(old_delta,delta)
    assert np.array_equal(d["x"],before)
    new_f=forecast(d["frames"][k][:5],Intent().params)
    for first,second in zip(old_f,new_f):
        np.testing.assert_array_equal(first,second)


def test_joint_skill_change_counts():
    if not (OUT/"intent_report.json").exists():
        pytest.skip("Requires independent test")
    first=read(OUT/"report.json")
    second=read(OUT/"intent_report.json")
    assert second["n"]==first["policy"]["counts"]["eligible"]
    for t in ("5.40","5.70","6.00","6.30"):
        for action in ("repeat","escape","relane"):
            a=first["response"][t][action]["both_playing"]
            b=second[t][action]["both_playing"]
            for key in ("n","command_changed","skill_changed"):
                assert a[key]==b[key]
            mat=np.array(b["joint_command_skill"])
            assert int(mat.sum())==a["n"]
            assert int(mat[1].sum())==a["command_changed"]
            assert int(mat[:,1].sum())==a["skill_changed"]
