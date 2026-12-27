import json
from pathlib import Path
import numpy as np
import pytest
from . import interrupt_policy as ip
from strategy_v2 import mini_commit_learn as ml


def test_all_decisions_match_scalar_forest():
    model=ml.check(ip.DIR)
    with ml.unseen():
        keys,_,ticks,x=ml.samples(ip.DIR/"matches")
    data=ml.c.read(ip.DIR/"selection.json")["decisions"]
    for d in data:
        i=keys.index(tuple(d["key"]))
        assert ticks[i]==d["tick"]
        action,gains=ip.predict(model,x[i])
        assert action==d["choice"]
        np.testing.assert_array_equal(gains,d["gains"])
    assert {d["choice"] for d in data}==set(ml.ACTIONS)


@pytest.mark.parametrize("team",["red","white"])
def test_inference_camera_and_selector(team):
    import cv2
    from . import closed_loop as loop
    cv2.setNumThreads(1)
    archive=Path(__file__).resolve().parent/"results/consumption/interrupt.json"
    with loop.models() as root:
        z=ip.demo(root,team)
    assert z==next(r for r in json.loads(archive.read_text(encoding="utf8")) if r["team"]==team)
    assert z["sent_frames"]==0 and z["rule"]==("lag" if team=="white" else None)
    features=[r for r in z["rows"] if "inputs" in r["event"]]
    assert len(features)==int(team=="white")
    assert not z["forced"] and z["changed"]==dict(active=0,request=0)
    if features:
        event=features[0]["event"]
        _,predictions=ml.estimate(ml.check(ip.DIR),np.asarray([event["inputs"]],np.float32))
        np.testing.assert_array_equal(event["gains"],predictions[0])


@pytest.mark.parametrize("arm",["lag","now","twice","lost","third","save"])
def test_persistent_rule_and_phase_protection(arm):
    from types import SimpleNamespace
    skills=SimpleNamespace(exec_route=np.zeros((6,2),np.float32),exec_phase=0,
                           best_route=np.zeros((12,6,2),np.float32),best_aff=np.zeros((12,6),np.float32),
                           exec_skill=0)
    skills.exec_route[:,0]=400.
    s=ip.Selector(None)
    s.rule=arm
    e=dict(denied=True,pushing=False,count=2,call=6)
    assert s(e,skills,[0,0],.9)["forced"]==(arm in ("now","twice","lost","save"))
    assert not s(dict(e,pushing=True),skills,[0,0],.9)["forced"]
    assert not s(dict(e,denied=False),skills,[0,0],.9)["forced"]
