from hashlib import sha256
from itertools import product
import json

import numpy as np
import pytest

from hardware_v3.coast import station_wait as sw


def archive():
    return json.loads((sw.c.ROOT / "station_wait.json").read_bytes())


def test_stable_pose_is_distinct_from_permission_and_confirmation():
    hist = np.zeros((sw.sim.STEPS + 1, 14))
    hist[:, :4] = .640, 1., .310, 1.
    z = sw.timing(hist[30:], 30, 750, 1050)
    assert (z["stable_ms"], z["usable_ms"], z["confirmed_ms"]) == (150, 750, 850)
    assert z["ready_at_due"]
    # A late disturbance invalidates that deadline but cannot undo an
    # earlier observed full 100 ms window.
    hist[210, 6] = .031
    z = sw.timing(hist[30:], 30, 750, 1050)
    assert z["stable_ms"] == z["usable_ms"] == 1055
    assert not z["ready_at_due"] and z["confirmed_ms"] == 850
    hist[-1, 8] = .001
    assert sw.timing(hist, 0, 0, 1050)["stable_ms"] is None
    hist[:, 2] = .370
    assert sw.timing(hist, 0, 0, 1050)["confirmed_ms"] is None
    with pytest.raises(ValueError):
        sw.timing(hist[30:], 30, 100, 1050)


def test_previous_replay_and_absolute_opponent_clock():
    data = archive()
    raw = (sw.c.ROOT / "station_probe.json").read_bytes()
    assert data["source_sha256"] == sha256(raw).hexdigest()
    base = json.loads(raw)
    def key(r):
        return r["case"], r["lane"], r["start_sign"], r["stop_sign"]
    controls = {key(z): z for z in base["controls"]}
    ref = {(key(r), r["due_ms"], r["arm"]): r for r in base["rows"]}
    assert data["waits_ms"] == list(sw.WAITS) and data["station_mm"] == 640
    assert [z["case"] for z in data["isolated"]] == list(sw.c.CASES)
    assert data["summaries"] == sw.summarize(data["rows"], data["isolated"])
    expected = set(product(controls, sw.probe.DUE))
    for r in data["rows"]:
        k, due = key(r), r["due_ms"]
        expected.remove((k, due))
        sw.check_baseline(ref[k, due, "fixed"], r["fixed"])
        sw.check_baseline(ref[k, due, "release"], r["release"]["0"])
        assert r["fixed"]["setup_ms"] == 0 and r["fixed"]["wait_ms"] is None
        assert set(r["release"]) == set(map(str, sw.WAITS))
        for label, z in r["release"].items():
            assert z["setup_ms"] == 150 and z["wait_ms"] == int(label)
            assert z["resume_ms"] == 150 + ((int(label) + 39) // 40) * 40
            assert z["first_request_ms"] is None or z["first_request_ms"] >= z["resume_ms"]
        for z in (r["fixed"], *r["release"].values()):
            assert z["spawn_ms"] + controls[k]["gate_step"] * 5 == due
            assert z["clean"] == (z["primary"] and z["incoming"]["status"] == "never_in"
                                  and z["own"]["status"] == "rested_in")
            plate = z["hits_ms"]["plate"]
            assert z["hit_before_permission"] == (z["primary"] and plate[0] < z["resume_ms"])
            assert z["ready_at_due"] == sw.c.covered(z["usable_spans_ms"], due)
            assert z["usable_ms"] == sw.c.sustained(z["usable_spans_ms"])
            if z["usable_ms"] is not None:
                assert z["usable_ms"] == max(z["stable_ms"], z["resume_ms"])
            if z["confirmed_ms"] is not None:
                assert z["confirmed_ms"] >= z["resume_ms"] + 100
    assert not expected
    for label, report in data["summaries"].items():
        z = report["all"]
        assert z["total"] == 96 and z["fixed"] == 54
        assert z["release"] == z["fixed"] + z["net"]
        assert z["net"] == z["gained"] - z["lost"]
        assert z["wait_interceptions"] <= z["release"]
        for field in ("gained", "lost", "release", "fixed", "wait_interceptions"):
            assert z[field] == sum(v[field] for k, v in report.items() if k.startswith(("in_", "out_")))
        if label == "0":
            assert (z["release"], z["gained"], z["lost"]) == (56, 12, 10)
            assert z["wait_interceptions"] == 0


def test_independent_states_hold_collision_and_replay():
    control = next(z for z in json.loads((sw.c.ROOT / "station_probe.json").read_bytes())["controls"]
                   if z["case"] == "center" and z["lane"] == "out_top"
                   and z["start_sign"] == z["stop_sign"] == -1)
    row = next(r for r in archive()["rows"] if r["case"] == control["case"]
               and r["lane"] == control["lane"] and r["start_sign"] == r["stop_sign"] == -1
               and r["due_ms"] == 1050)
    model = sw.sim.field()
    # Deliberately reverse the order and interleave a fixed board. Reusing
    # the model is allowed, carrying over plant or simulation state is not.
    for w in (1500, None, 600, 0, 1500):
        expected = row["fixed"] if w is None else row["release"][str(w)]
        assert sw.run(model, "center", w, control, 1050) == expected
    with pytest.raises(ValueError):
        sw.run(model, "center", 500, control, 1050)
    with pytest.raises(ValueError):
        sw.run(model, "center", 0, control, 1200)
