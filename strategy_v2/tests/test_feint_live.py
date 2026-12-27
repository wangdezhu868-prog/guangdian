"""Portable staged tactics, sensor failsafe and six-class encoder consistency."""
import json

import numpy as np
import pytest

from strategy_v2 import feint_live as live
from strategy_v2 import flow_live
from strategy_v2.flow_stream import SensorLoop

PACKET = {"frame": "field", "units": "mm", "pieces": []}


class FakeFlow:
    def __init__(self, path, sess_options, providers):
        assert path == "flow_test.onnx"
        self.feeds = []
        self.broken = False

    def run(self, outputs, feed):
        self.feeds.append({k: v.copy() for k, v in feed.items()})
        pred = np.array([[0., 6., .1, .8, .8, 0.]], np.float32)
        if self.broken:
            pred[0, 0] = np.nan
        return pred, np.zeros((1, 6, 3, 5), np.float32), feed["hidden"] + 1.


def make(monkeypatch, team="red", **kwargs):
    monkeypatch.setattr(flow_live.ort, "InferenceSession", FakeFlow)
    return live.FeintLivePolicy(team, regular_model="v2_hysteresis", golden_model="v2_hysteresis",
                                flow_model="flow_test.onnx", **kwargs)


def act(bot, t, depth=2700., *, camera=True):
    x = lambda d: d if bot.side[0] == 0 else 3000. - d
    return bot.command(PACKET, own_xy=(2100., 1000.) if bot.side[0] == 0 else (900., 1000.),
                       elapsed_s=t, new_cam=camera,
                       tracker_opponent_xy=None if depth is None else (x(depth), 1000.))


@pytest.mark.parametrize("team", ["red", "white"])
def test_draw_then_reverse_on_rival_response(monkeypatch, team):
    bot = make(monkeypatch, team)
    show = act(bot, 30.)
    assert show["profile"] == "read" and show["stage"] == "show" and show["intent_id"] == 6
    pull = act(bot, 30.15)
    assert pull["intent_id"] == 7 and pull["previous_stage"] == show["stage"]
    turn = act(bot, 30.30, 1800.)
    assert turn["intent_id"] == 8 and turn["flank"] == -pull["flank"]
    assert turn["previous_intent"] == live.NAMES[7]
    assert turn["rival_prediction_mm"] == pytest.approx([2400. if team=="red" else 600., 1000.])
    assert bot.session.feeds[-1]["context"][0,138:144].tolist() == [0., 0., 0., 0., 1., 0.]
    json.dumps(turn, allow_nan=False)
    bot.reset(golden=True)
    assert not bot.state.any() and not bot.hidden.any() and not bot.prev.any()
    calls = len(bot.session.feeds)
    gold = bot.command(PACKET, own_xy=(1000., 900.), elapsed_s=0.)
    assert gold["phase"] == "golden" and "stage" not in gold
    assert len(bot.session.feeds) == calls
    bot.reset()
    assert act(bot, 0.)["stage_id"] == 0


@pytest.mark.parametrize("mode,slot", [(6, 4), (7, 4), (8, 4), (9, 2)])
def test_only_forecast_maps_maneuvers(monkeypatch, mode, slot):
    bot = make(monkeypatch)
    bot.prev[0] = mode
    result = act(bot, 0.)
    assert result["previous_intent"] == live.NAMES[mode]
    assert bot.session.feeds[-1]["context"][0,138:144].tolist() == np.eye(6)[slot].tolist()


def test_tracker_camera_and_forecast_loss_cancel_plan(monkeypatch):
    bot = make(monkeypatch)
    act(bot, 30.)
    for t in (30.15, 30.30):
        act(bot, t, None)
    gap = act(bot, 30.45, None)
    assert gap["action"] == "stop" and gap["decision_reason"] == "tracker_timeout"
    assert gap["vx_m_s"] == gap["vy_m_s"] == 0. and not bot.state.any()
    assert not bot.hidden.any() and "score_estimate" not in gap
    assert act(bot, 30.60)["previous_stage"] == live.STAGES[0]
    for t in (30.75, 30.90, 31.05):
        act(bot, t, camera=False)
    stale = act(bot, 31.20, camera=False)
    assert stale["action"] == "stop" and stale["decision_reason"] == "camera_timeout"
    assert act(bot, 31.35)["decision_reason"] == "awaiting_forecast"
    bot.session.broken = True
    bad = act(bot, 31.50)
    assert bad["action"] == "stop" and bad["decision_reason"] == "invalid_forecast"
    assert bot.regular.skills.exec_skill == -1 and not bot.state.any()
    assert bot.command(None, own_xy=None, elapsed_s=120.)["action"] == "stop"


def test_stream_recovery_and_profile_validation(monkeypatch):
    for unknown in ("bank", "returner", "garbage"):
        with pytest.raises(ValueError):
            make(monkeypatch, profile=unknown)
    bot = make(monkeypatch, profile="draw")
    loop = SensorLoop(bot)
    for t in (30., 30.45):
        loop.pose(t, (2100., 1000.))
        loop.camera(t, PACKET)
        loop.radar(t, (2700., 1000.))
        assert loop.tick(t)["stage"] == "show"
        assert bot.session.feeds[-1]["hidden"].sum() == 0.
        assert loop.tick(t+.30)["decision_reason"] == "pose_timeout"
