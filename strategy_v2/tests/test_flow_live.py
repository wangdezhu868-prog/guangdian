"""Check live arbitration, sensor outages and recurrent memory without CUDA."""
import json

import numpy as np
import pytest

from strategy_v2 import flow_live as live


EMPTY = {"frame": "field", "units": "mm", "pieces": []}
OBS = dict(EMPTY, pieces=[dict(x=760., y=1000., value=5., team="red")])
TRACK = (2650., 600.)


class FakeSession:
    def __init__(self, path, sess_options, providers):
        assert path == "flow_test.onnx" and providers == ["CPUExecutionProvider"]
        self.feeds = []
        self.bad = False

    def run(self, names, feed):
        assert names == ["now", "future", "memory"]
        expected = dict(pieces=(1, 32, 14), context=(1, 152), hidden=(1, 1, 96))
        assert set(feed) == set(expected)
        for k, v in feed.items():
            assert v.shape == expected[k] and v.dtype == np.float32
            assert np.isfinite(v).all()
        self.feeds.append({k:v.copy() for k, v in feed.items()})
        now = np.array([[7., 2., .7, .15, .8, -.4]], np.float32)
        if self.bad:
            now[0,0] = np.nan
        return now, np.zeros((1, 6, 3, 5), np.float32), feed["hidden"] + 1.


def make(monkeypatch, team="red", **kwargs):
    monkeypatch.setattr(live.ort, "InferenceSession", FakeSession)
    return live.FlowLivePolicy(team, regular_model="v2_hysteresis", golden_model="v2_hysteresis",
                               flow_model="flow_test.onnx", **kwargs)


def force(monkeypatch, *modes):
    seq = iter(modes)
    calls = []

    def decide(xp, profile, t, ctx, now, future, car, kin, sums, prev, age, side):
        assert xp is np and profile == "balanced"
        assert ctx.shape == (1, 152) and car.shape == (1, 7)
        assert future.shape == (1, 6, 3, 5) and kin.shape == (1, 8)
        assert prev.shape == age.shape == side.shape == (1,)
        calls.append((t, int(prev[0]), float(age[0]), float(kin[0,4])))
        action = next(seq)
        utility = np.eye(6, dtype=np.float32)[[action]]
        return np.array([action], np.int32), utility

    monkeypatch.setattr(live, "decide", decide)
    return calls


def act(bot, t, radar=TRACK, packet=OBS, fresh=True):
    return bot.command(packet, own_xy=(420.,1000.), elapsed_s=t, new_cam=fresh,
                       tracker_opponent_xy=radar)


@pytest.mark.parametrize("team, x", [("red", 2400.), ("white", 600.)])
def test_prediction_fields_and_odd_tick_decisions(monkeypatch, team, x):
    bot = make(monkeypatch, team)
    history = force(monkeypatch, 3, 1, 2, 2)
    packet = dict(OBS, time_s=0.)
    out = act(bot, 0., packet=packet)
    assert out["intent_id"] == 3 and out["intent_changed"]
    assert out["score_estimate"] == [7., 2.]
    assert out["lead_probability"] == pytest.approx(.7)
    assert out["behind_probability"] == pytest.approx(.15)
    assert out["rival_prediction_mm"] == pytest.approx([x, 600.])
    assert out["utilities"] == dict(zip(live.NAMES, [0,0,0,1,0,0]))
    json.dumps(out, allow_nan=False)
    hold = act(bot, .15, packet=packet)
    assert hold["prediction_time_s"] == 0. and hold["previous_intent"] == live.NAMES[3]
    assert hold["action"] == "hold_goal" and hold["vx_m_s"] == hold["vy_m_s"] == 0.
    assert np.all(bot.cmd == 0.) and bot.regular.skills.exec_skill == -1
    act(bot, .30, packet=packet)
    same = act(bot, .45, packet=packet)
    assert same["intent_id"] == 2 and not same["intent_changed"]
    np.testing.assert_allclose(history, [[0.,0,0,0],[.15,3,.15,0],[.30,1,.15,0],[.45,2,.15,0]])
    first, second = bot.session.feeds
    assert first["pieces"][0,:,13].sum() == 1
    assert first["context"][0,147] == 1. and second["context"][0,147] == 0.
    assert np.all(first["hidden"] == 0.) and np.all(second["hidden"] == 1.)
    assert np.all(second["context"][0,145:147] == 0.)
    assert second["context"][0,139] == 1.


def test_tracking_gap_and_recovery_waits_for_fresh_inference(monkeypatch):
    bot = make(monkeypatch)
    history = force(monkeypatch, 4, 4, 4, 3)
    act(bot, 0.)
    assert act(bot, .15, None)["intent_id"] == 4
    assert act(bot, .30, None)["intent_id"] == 4
    assert history[2][-1] == pytest.approx(.30)
    stop = act(bot, .45, None)
    assert stop["action"] == "stop" and stop["decision_reason"] == "tracker_timeout"
    assert stop["vx_m_s"] == stop["vy_m_s"] == 0. and "score_estimate" not in stop
    assert np.all(bot.hidden == 0.)
    assert act(bot, .60)["intent_id"] == 3
    assert np.all(bot.session.feeds[-1]["hidden"] == 0.)


def test_camera_loss_and_bad_prediction_do_not_replay_old_commands(monkeypatch):
    bot = make(monkeypatch)
    force(monkeypatch, 4, 4, 4, 4, 2)
    act(bot, 0.)
    for t in (.15, .30, .45):
        act(bot, t, fresh=False)
    stale = act(bot, .60, fresh=False)
    assert stale["action"] == "stop" and stale["decision_reason"] == "camera_timeout"
    assert act(bot, .75)["decision_reason"] == "awaiting_forecast"
    bot.session.bad = True
    bad = act(bot, .90)
    assert bad["action"] == "stop" and bad["decision_reason"] == "invalid_forecast"
    assert "utilities" not in bad and "rival_prediction_mm" not in bad
    bot.session.bad = False
    assert act(bot, 1.05)["action"] == "stop"
    assert act(bot, 1.20)["intent_id"] == 2


def test_real_planner_api_reset_gold_and_buzzer(monkeypatch):
    bot = make(monkeypatch)
    assert act(bot, 0., None)["action"] == "stop"
    bot.reset()
    assert not bot.regular.new_cam
    out = act(bot, 0.)
    assert len(out["utilities"]) == 6
    assert out["intent"] in live.NAMES
    stop = bot.command(None, own_xy=None, elapsed_s=120.)
    assert stop["action"] == "stop" and "utilities" not in stop
    assert act(bot, 1.)["action"] == "stop"
    calls = len(bot.session.feeds)
    bot.reset(golden=True)
    assert not bot.age.any() and not bot.cmd.any() and not bot.hidden.any()
    gold = bot.command(OBS, own_xy=(420.,1000.), elapsed_s=0., camera_opponent_xy=TRACK)
    assert gold["phase"] == "golden" and "intent" not in gold
    assert calls == len(bot.session.feeds)
    with pytest.raises(ValueError):
        make(monkeypatch, profile="bad")
