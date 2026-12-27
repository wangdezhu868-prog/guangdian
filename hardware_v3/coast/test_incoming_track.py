from hashlib import sha256
from itertools import product
import json

import numpy as np
import pytest

from hardware_v3.coast import incoming_track as tr


def archive(name):
    return json.loads((tr.c.ROOT / (name + ".json")).read_bytes())


@pytest.mark.parametrize("side", [-1, 1])
def test_only_two_delivered_positions_decide_and_no_future_can_change_the_choice(side):
    fix = tr.obs.Fix
    a = fix(80, 80, 900., 1000. + side * 320.)
    b = fix(120, 120, 830., 1000. + side * 290.)
    assert tr.decision([a], "fast", "a5")["side"] == 0
    z = tr.decision([a, b], "fast", "a5")
    assert z["side"] == side and z["first_direction_ms"] == 120
    for y in (400., 1600.):
        future = fix(160, 160, 780., y)
        assert tr.decision([a, b, future], "fast", "a5") == z
    out = fix(120, 120, 830., 1000. + side * 350.)
    later = fix(160, 160, 760., 1000. + side * 290.)
    assert tr.decision([a, out, later], "fast", "a5")["side"] == 0
    with pytest.raises(ValueError):
        tr.decision([fix(40, 40, 900., 700., (-100., 100., 5.))], "fast", "a5")


@pytest.mark.parametrize("prefix", [0, 150])
def test_waypoint_starts_at_next_return_command_and_resets(prefix):
    skills = tr.sim.SkillLibraryCPU(0)
    loop = tr.TrackingLoop(prefix, prefix + 41, -1)

    def act(ms):
        return loop.command(skills, np.array([.75, 1.]), np.zeros(2), 750, ms * .001, .65)

    assert not act(40).any()
    assert act(80)[1] < 0 and loop.first == prefix + 80
    assert act(80 + tr.HOLD_MS - 40)[1] < 0
    assert not act(80 + tr.HOLD_MS).any() and loop.end == loop.first + tr.HOLD_MS


def test_archived_all_cases_control_and_sensor_clocks():
    report = archive("incoming_track")
    raw = (tr.c.ROOT / "deflect.json").read_bytes()
    assert report["source_sha256"] == sha256(raw).hexdigest()
    assert report["summaries"] == tr.summarize(report["rows"])
    expected = set(product(tr.c.CASES, tr.d.LANES, tr.d.DEPTHS, tr.d.DUE, tr.d.ARMS))
    ref = {(r["case"], r["lane"], r["stop_x"], r["due_ms"]): r
           for r in json.loads(raw)["rows"]}
    for row in report["rows"]:
        key = row["case"], row["lane"], row["stop_x"], row["due_ms"]
        expected.remove((*key, row["arm"]))
        baseline = ref[key][row["arm"]]
        assert row["prefix_verified"] and row["spawn_ms"] == baseline["spawn_ms"]
        for name in ("return_ms", "clean", "hits_ms", "incoming", "own", "car_final_mm"):
            assert row["runs"]["base"][name] == baseline[name]
        for clock, err in product(tr.obs.CLOCKS, tr.obs.ERRORS):
            z = row["decisions"][clock][err]
            action = row["runs"][z["run"]]
            assert action["return_ms"] == baseline["return_ms"]
            assert action["clean"] == (action["primary"] and action["incoming"]["status"] == "never_in"
                                       and action["own"]["status"] == "rested_in")
            if z["direction"] is not None:
                ts = z["first_direction_ms"]
                assert ts % tr.obs.CLOCKS[clock][2] == 0
                a, b = (tr.obs.Fix(**v) for v in z["fixes"])
                assert row["spawn_ms"] <= a.capture_ms < b.capture_ms <= b.ready_ms <= ts
                assert a.velocity is b.velocity is None
                assert tr.obs.select([a, b], ts, tr.obs.ERRORS[err][0]) == z["direction"]
            if z["side"]:
                assert z["direction"] == "in" and (b.y - 1000.) * z["side"] > 0
                tick = action["first_waypoint_ms"]
                assert ts <= tick < max(ts, action["return_ms"]) + 40
                assert (tick - action["return_ms"]) % 40 == 0
                if tick + tr.HOLD_MS < tr.c.HORIZON:
                    assert action["resume_ms"] == tick + tr.HOLD_MS
            else:
                assert z["run"] == "base"
    assert not expected
    for arm, clock, error in product(tr.d.ARMS, tr.obs.CLOCKS, tr.obs.ERRORS):
        table = report["summaries"][arm][clock][error]
        assert table["late_in"]["total"] == 12 and table["late_in"]["before"] == 0
        scores = table["all"]
        assert scores["total"] == 48 and scores["before"] == 24
        assert scores["before"] + scores["gained"] - scores["lost"] == scores["after"]


@pytest.mark.parametrize("arm", tr.d.ARMS)
def test_replay_late_inbound_with_original_controller(arm):
    ref, result = archive("deflect"), archive("incoming_track")
    def match(z):
        return z["case"] == "center" and z["lane"] == "in_top" and z["stop_x"] == 280
    base, = (z for z in ref["rows"] if match(z) and z["due_ms"] == 2100)
    path, = (z for z in ref["controls"] if match(z))
    row, = (z for z in result["rows"] if match(z) and z["due_ms"] == 2100 and z["arm"] == arm)
    assert tr.compare(tr.sim.field(), base, arm, path) == row
