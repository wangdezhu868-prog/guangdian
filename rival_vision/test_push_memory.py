"""Causality, matching, missing measurements and archived post-contact scores."""
import json
import numpy as np
import pytest
from . import push_memory as pm


def sensor(t=50, xy=1500., end=1500., x=1200.):
    return dict(ms=t, decision=t+100, start=[xy,1000.], end=[end,1000.],
                pieces=[dict(x=x, y=1000., team="red", kind="rook")],
                regions=[[[1000,800],[1400,800],[1400,1200],[1000,1200]]])


def test_one_to_one_can_skip_and_is_global():
    pair = np.array([[0., 0.], [32., 0.]])
    r,c = pm.assign(pair, np.array([[15., 0.], [-16., 0.], [100.,0.]]))
    assert r.tolist() == [0,1] and c.tolist() == [1,0]
    r,c = pm.assign(pair, np.array([[15.,0.], [66.,0.]]))
    assert r.tolist() == c.tolist() == [0]
    assert not len(pm.assign(pair, np.zeros((0,2)))[0])


def test_contact_moves_only_the_disk_in_front():
    r = sensor(x=1319.5, end=1475.)
    r["pieces"].append(dict(x=1319.5, y=1400., team="white", kind="pawn"))
    q = pm.PushMemory()
    pred, n = q.update(r)
    assert n == 0 and pred[0]["x"] < 1305.
    assert pred[1]["x"] == pytest.approx(1319.5)
    assert pred[0]["kind"] == "rook" and pred[1]["team"] == "white"


def test_measurement_and_partial_disc():
    q = pm.PushMemory()
    r = sensor()
    q.update(r)
    r = sensor(200, x=1210.)
    r["pieces"][0]["kind"] = "pawn"
    pred,n = q.update(r)
    assert n == 1 and pred[0]["x"] == pytest.approx(1210.) and pred[0]["kind"] == "rook"
    r = sensor(350, x=1200.)
    r["regions"] = [[[1180,800],[1400,800],[1400,1200],[1180,1200]]]
    pred,n = q.update(r)
    assert n == 0 and pred[0]["x"] == pytest.approx(1210.)
    assert q.update(dict(sensor(500), pieces=[]))[1] == 0


def test_unknown_initial_cohort_fails_closed():
    q = pm.PushMemory()
    assert q.update(dict(sensor(), pieces=[])) == ([],0)
    assert q.update(sensor(200)) == ([],0)
    with pytest.raises(ValueError, match="cohort"):
        pm.PushMemory().update(dict(sensor(), pieces=sensor()["pieces"]*33))


def test_reject_time_and_sensor_corruption():
    q = pm.PushMemory()
    q.update(sensor())
    with pytest.raises(ValueError, match="odometry"):
        q.update(sensor(50))
    with pytest.raises(ValueError, match="latency"):
        q.update(dict(sensor(200), decision=301))
    with pytest.raises(ValueError, match="odometry"):
        q.update(sensor(200, end=float("nan")))
    with pytest.raises(ValueError, match="unpaired"):
        list(pm.inputs([sensor()], [dict(exposure=dict(sensor_ns=50_000_000)),
                                    dict(motion={})], [0,151_000_000]))


def test_sensor_only_prefix_without_truth_or_actions():
    data = json.loads((pm.ROOT/"contact_red.json").read_bytes())
    rec = data["record"]
    n = 9
    samples = [dict(exposure=a["exposure"], motion=dict(odom_mm=a["motion"]["odom_mm"]))
               for a in rec["moving_samples"][:n+1]]
    del samples[-1]["exposure"]
    times = [r["tick_ns"] for r in rec["rows"][:n+1]]
    instrument = list(pm.inputs(data["packets"][:n], samples, times))
    early = list(pm.forecast(instrument))
    for frame, full in zip(early, pm.replay(data)[:n], strict=True):
        del full["positions"]["stock"]
        assert full == frame


def test_archive_scores_after_contact():
    result = pm.evaluate((pm.ROOT/"contact_red.json").read_bytes())
    assert result == json.loads((pm.ROOT/"push_memory.json").read_bytes())
    assert result["source"] == "synthetic" and result["sent_frames"] == 0
    s = result["scores"]
    assert len(result["frames"]) == 17
    assert s["stock"]["after"]["covered"]["hits"] == 6
    assert s["stock"]["after"]["first"]["hits"] == 7
    for method in s:
        after = s[method]["after"]
        assert [after[k]["n"] for k in ("all","covered","first")] == [168,45,60]
        if method in pm.TRIALS:
            assert after["all"]["hits"]+after["all"]["extra"] == 168
