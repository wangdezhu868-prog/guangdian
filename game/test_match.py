"""Referee, rigid body, local AI and network state invariants."""
from collections import Counter
import json
import math

import pytest

from game.match import Match, DT, POLICY_INTERVAL, SUBSTEPS


STOP = [[0., 0.], [0., 0.]]


def manual(**kwargs):
    return Match(dict(seed=147, red="human", white="human", **kwargs))


def place(game, side, x, y, glyph=None):
    i = next(i for i, (s, g, _) in enumerate(game.labels)
             if s == side and (glyph is None or glyph == g))
    game._discs[i, :2] = x / 1000., y / 1000.
    return i


def last_frame(game):
    game.ticks = game.limit - SUBSTEPS
    game.step(STOP)
    return game.state()


def gold(game):
    state = last_frame(game)
    assert state["phase"] == "gold" and state["remaining"] == 60.
    return state


def test_legal_deterministic_layout():
    state = manual().state()
    assert state == manual().state()
    assert json.loads(json.dumps(state, allow_nan=False)) == state
    assert state["cars"] == [[200., 1800., 0., 0.], [2800., 200., 0., 0.]]
    assert len(state["pieces"]) == 32
    for side, glyphs in enumerate(("帅车车马马炮炮相相仕仕兵兵兵兵兵", "将车车马马炮炮象象士士卒卒卒卒卒")):
        rows = [r for r in state["pieces"] if r[3] == side]
        assert Counter(r[4] for r in rows) == Counter(glyphs)
        assert sum(r[5] for r in rows) == 45
    for i, (x, y, *_) in enumerate(state["pieces"]):
        assert 1233.5 <= x <= 1766.5 and 733.5 <= y <= 1266.5
        for old in state["pieces"][:i]:
            assert math.hypot(x-old[0], y-old[1]) >= 67.-.0002


@pytest.mark.parametrize("mass", (0, -1, 2500, float("nan")))
def test_mass_limits(mass):
    with pytest.raises(ValueError):
        manual(redMass=mass)


def test_goals_only_score_own_colour_strictly_inside_and_can_be_cleared():
    g = manual()
    place(g, 0, 366.5, 1000., "帅")
    place(g, 1, 260., 1000., "将")
    assert g.state()["score"] == [0, 0]
    place(g, 0, 366.49, 1000., "帅")
    place(g, 1, 2633.5, 1000., "将")
    assert g.state()["score"] == [10, 0]
    place(g, 0, 200., 733.5, "帅")
    place(g, 1, 2633.51, 1000., "将")
    assert g.state()["score"] == [0, 10]
    place(g, 1, 2800., 1266.5, "将")
    assert g.state()["score"] == [0, 0]


def test_horn_pins_both_cars_and_counts_coasting_disks():
    g = manual()
    i = place(g, 0, 376., 1000., "帅")
    g._disc_velocity[i, 0] = -.35
    g._velocity[0, 0] = .1
    assert g.state()["score"] == [0, 0]
    result = last_frame(g)
    assert result["winner"] == 0 and result["regulationScore"] == [10, 0]
    assert result["cars"][0][0] < 202.
    assert result["remaining"] == 0
    assert not g.judge("reset")
    g.step([[1., 0.], [0., 0.]])
    assert g.state() == result


def test_golden_goal_stops_on_first_substep_and_resets_penalties():
    g = manual()
    initial = g.state()
    g.judge("penalty", 0)
    g.judge("penalty", 1)
    new = gold(g)
    assert initial["pieces"] != new["pieces"]
    assert new["regulationScore"] == [-5, -5]
    assert new["penalties"] == new["score"] == [0, 0]
    place(g, 1, 2700., 1000., "卒")
    g.step(STOP)
    state = g.state()
    assert state["winner"] == 1 and state["remaining"] == 60. - DT
    assert state["score"] == [0, 1]


@pytest.mark.parametrize("simultaneous", (True, False))
def test_weight_tiebreak_or_repeat(simultaneous):
    for red_mass, expected in ((2100, 0), (2200, None), (2300, 1)):
        g = manual(redMass=red_mass, whiteMass=2200)
        first = gold(g)
        if simultaneous:
            # First-entrant tie overrides differing point values.
            place(g, 0, 200., 1000., "兵")
            place(g, 1, 2800., 1000., "将")
            g.step(STOP)
        else:
            last_frame(g)
        state = g.state()
        assert state["winner"] == expected
        if expected is None:
            assert state["round"] == 2 and state["phase"] == "gold"
            assert state["periodSeed"] != first["periodSeed"] and state["score"] == [0, 0]
        else:
            assert state["phase"] == "finished"


def test_judge_and_manual_reset_do_not_move_disks_or_spend_time():
    g = manual()
    for _ in range(15):
        g.step([[1., 0.], [-1., 0.]])
    before = g.state()
    assert g.judge("reset")
    assert g.state()["pieces"] == before["pieces"]
    assert g.state()["remaining"] == before["remaining"] == 119.7
    place(g, 0, 200., 1800.)
    assert not g.judge("reset") and g.state()["resetBlocked"]
    assert g.judge("warning", 0)
    assert g.state()["penalties"] == [0, 0]
    assert g.judge("warning", 0)
    assert g.state()["penalties"] == [5, 0]
    assert g.judge("loss", 1) and g.state()["winner"] == 0


def test_mutual_only_jam_restart():
    g = manual()
    for _ in range(150):
        g.step([[-1., 0.], [0., 0.]])
    assert g.reset_count == 0
    g._positions[:] = [[1.35, .40], [1.65, .40]]
    g._velocity.fill(0)
    for _ in range(150):
        g.step([[1., 0.], [-1., 0.]])
        if g.reset_count:
            break
    assert g.reset_count == 1
    assert g.state()["cars"] == manual().state()["cars"]


def test_two_disks_are_swept_as_a_strip_and_diagonal_is_limited():
    g = manual()
    a = place(g, 0, 500., 1740.)
    b = place(g, 1, 500., 1860.)
    for _ in range(40):
        g.step([[1., 0.], [-1., 1.]])
    s = g.state()
    assert min(s["pieces"][i][0] for i in (a, b)) > 650.
    assert 640 < math.hypot(*s["cars"][1][2:]) < 650.01
    assert s["remaining"] == 119.2


@pytest.mark.parametrize("mode", ("br2", "tree", "trail", "raid", "ppo"))
def test_real_ai_uses_local_observations_and_resets_for_gold(mode):
    g = Match(dict(seed=340, red=mode, white="human"))
    g.step(STOP)
    ai = g.bots[0]
    assert len(ai.camera.tracker.snapshot(0.)["pieces"]) < 32
    assert ai.controller.regular.tick_count == 1
    assert g.state()["actions"][0] not in ("ready", "human", "stop")
    while g.ticks < POLICY_INTERVAL:
        g.step(STOP)
    assert ai.controller.regular.tick_count == 2
    assert g.state()["cars"][0][:2] != [200., 1800.]
    gold(g)
    assert ai.controller.sprint.tick_count == ai.controller.regular.tick_count == 0
    g.step(STOP)
    assert ai.controller.sprint.tick_count == 1
