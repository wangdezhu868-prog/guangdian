import json
from math import hypot

import pytest

from strategy_v2 import mini_cross_demo as demo


def test_held_frame_reweights_same_measurement_and_resets_stock_age():
    rows = demo.replay("cross")
    assert [r["ms"] for r in rows] == list(range(0, 1800, 150))
    assert [r["i"] for r in rows if not r["new_frame"]] == [1, 5, 9]
    assert [r["age_s"] for r in rows[:3]] == [None, None, 0.]
    assert rows[2]["car"][4:6] == [0., 0.]
    assert rows[3]["car"][5] == pytest.approx(.55 * 600.)
    for i in (5, 9):
        prev, held = rows[i - 1:i + 1]
        assert held["phase"] == "held" and held["car"][6] == 1.
        assert held["car"][:2] != prev["car"][:2]
        assert held["car"][2:] == prev["car"][2:]
        assert held["age_s"] == .15 and held["kin"][4] == 0.
        assert held["once_kin"][4] == pytest.approx(.15)
        assert held["once_kin"][:4] == prev["once_kin"][:4]
        assert held["kin"][1] != prev["kin"][1]
        assert held["kin"][1] == pytest.approx(.65 * held["car"][3] + .35 * prev["kin"][1])
        assert held["kin"][3] == pytest.approx(.55 * held["car"][5] + .45 * prev["kin"][3])


def test_fresh_miss_invalidates_cached_position_but_not_filter():
    lost, brake = demo.replay("lost"), demo.replay("brake")
    assert lost[:10] == brake[:10]
    assert lost[10]["new_frame"] and lost[10]["phase"] == "missing"
    assert lost[10]["car"][2:] == [-1., -1., 0., 0., 0.]
    assert lost[10]["kin"][:4] == lost[9]["kin"][:4]
    assert lost[11]["kin"][4] == pytest.approx(.30)
    assert lost[11]["once_kin"][4] == pytest.approx(.45)
    assert lost[11]["age_s"] == pytest.approx(.45)
    assert lost[11]["choices"]["expire"] and lost[11]["audit"]["overlap_294"]
    assert not brake[11]["choices"]["expire"]


@pytest.mark.parametrize("team", ["red", "white"])
@pytest.mark.parametrize("axis", ["+x", "-x", "+y", "-y"])
def test_same_observations_until_branch_have_opposite_swept_outcomes(team, axis):
    dx, dy = demo.FORWARD[axis]
    for left, right, i in demo.PAIRS:
        a, b = demo.replay(left, team, axis), demo.replay(right, team, axis)
        for p, q in zip(a[:i + 1], b[:i + 1], strict=True):
            assert p["car"] == q["car"] and p["kin"] == q["kin"]
            assert p["choices"] == q["choices"] and p["cmd"] == q["cmd"]
        event = a[i]
        assert event["avoid"] and event["audit"]["clear_now"]
        assert event["direct"] == [650 * dx, 650 * dy]
        assert event["tau"] == .28 and hypot(*event["cmd"]) == 380.
        assert dx * event["cmd"][0] + dy * event["cmd"][1] == 0.
        assert event["choices"]["relative"] and event["choices"]["predict"]
        assert event["choices"]["guard"] == (i == 8)
        assert event["audit"]["clear_328"] and not event["audit"]["overlap_294"]
        assert b[i]["audit"]["overlap_294"] and not b[i]["audit"]["clear_328"]
        if right.endswith("turn"):
            assert event["audit"]["lateral_mm"] == b[i]["audit"]["lateral_mm"]
            assert b[i]["audit"]["clear_now"]


def test_only_stock_sidestep_ticks_enter_candidate_counts(capsys):
    data = demo.report()
    json.dumps(data, allow_nan=False)
    assert len(data["runs"]) == 2 * 4 * len(demo.CASES)
    assert len(data["pairs"]) == 2 * 4 * len(demo.PAIRS)
    rows = [r for run in data["runs"] for r in run["rows"]]
    assert all(bool(r["choices"]) == r["avoid"] for r in rows)
    assert data["events"] == sum(r["avoid"] for r in rows)
    for key, totals in data["candidates"].items():
        selected = [r for r in rows if r["choices"].get(key)]
        assert totals["released"] == len(selected)
        assert totals["clear_328"] == sum(r["audit"]["clear_328"] for r in selected)
        assert totals["overlap_294"] == sum(r["audit"]["overlap_294"] for r in selected)
    demo._display(data)
    output = capsys.readouterr().out
    assert "held" in output and "wide_turn" in output
