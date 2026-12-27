from hashlib import sha256
from itertools import product
import json

import numpy as np
import pytest

from hardware_v3.coast import deflect as d


def test_strict_entry_including_between_samples():
    assert d.crossing([[500, 1000], [320, 1000]])
    assert d.crossing([[350, 700], [380, 800]])  # both endpoints outside
    assert not d.crossing([[366.5, 740], [366.5, 800]])
    assert not d.crossing([[500, 733.5], [300, 733.5]])
    assert not d.crossing([[500, 1000], [366.5, 1000]])
    with pytest.raises(ValueError):
        d.crossing([[300, 1000], [np.nan, 0]])


def test_final_position_does_not_erase_transient_entry():
    xy = np.tile([.45, 1.], (30, 1))
    vel = np.zeros((30, 3))
    assert d.outcome(xy, vel, 50)["status"] == "never_in"
    xy[4, 0] = .30
    result = d.outcome(xy, vel, 50)
    assert result["status"] == "entered_then_out" and result["sampled_in_ms"] == 70
    xy[5:, 0] = .35
    assert d.outcome(xy, vel, 50)["status"] == "rested_in"
    vel[-1, 2] = .04
    assert d.outcome(xy, vel, 50)["status"] == "unresolved"


@pytest.mark.parametrize("lane", d.LANES)
def test_free_input_on_same_geometric_ray(lane):
    y0, y1 = d.geo.LANES[lane]
    xy, v = d.state_for_control(lane, 280, .32)
    assert xy[0] == 1. and v[0] < 0.
    y_line = xy[1] + (.4 - xy[0]) * v[1] / v[0]
    assert xy[1] == pytest.approx(1. + y0 * .001)
    assert y_line == pytest.approx(1. + y1 * .001)
    with pytest.raises(ValueError):
        d.state_for_control(lane, 300, .32)


def archive(name):
    return json.loads((d.c.ROOT / (name + ".json")).read_text(encoding="utf8"))


def test_controls_and_pairing():
    data = archive("deflect")
    for name in ("cover", "intercept"):
        raw = (d.c.ROOT / (name + ".json")).read_bytes()
        assert data["source_sha256"][name] == sha256(raw).hexdigest()
    assert data["summary"] == d.summarize(data["rows"])
    controls = {}
    for z in data["controls"]:
        key = z["case"], z["lane"], z["stop_x"]
        assert key not in controls and z["status"] == "rested_in"
        assert z["entered"] and z["final_margin_mm"] > 0.
        assert z["final_mm"][0] == pytest.approx(z["stop_x"], abs=.01)
        assert z["gate_step"] * d.c.STEP_MS < z["sampled_in_ms"]
        controls[key] = z
    assert set(controls) == set(product(d.c.CASES, d.LANES, d.DEPTHS))
    expected = set(product(d.c.CASES, d.LANES, d.DEPTHS, d.DUE))
    for row in data["rows"]:
        key = row["case"], row["lane"], row["stop_x"]
        due = row["due_ms"]
        expected.remove((*key, due))
        for name in d.ARMS:
            arm = row[name]
            assert arm["prefix_verified"]
            assert arm["spawn_ms"] + controls[key]["gate_step"] * d.c.STEP_MS == due
            assert arm["spawn_ms"] > d.sim.SETUP_MS
            impact = arm["impact"]
            hits = arm["hits_ms"]
            assert bool(hits["plate"]) == (impact is not None)
            assert all(arm["spawn_ms"] <= t < d.c.HORIZON for v in hits.values() for t in v)
            if impact is not None:
                assert impact["at_ms"] == hits["plate"][0]
                assert impact["primary"] == all(impact["at_ms"] < t
                                               for t in hits["piece"] + hits["wall"])
                assert impact["face"] in {"corner", "-Y", "+Y", "-X", "+X"}
                if impact["primary"]:
                    assert arm["free_sweep_ms"] is not None
                    assert arm["free_sweep_ms"] <= impact["at_ms"] + 1.e-6
                if impact["positive_vx"]:
                    assert impact["primary"] and impact["before_m_s"][0] < 0.
                    assert impact["peak_vx_before_other_m_s"] > .001
            assert arm["clean"] == (impact is not None and impact["primary"]
                                    and arm["incoming"]["status"] == "never_in"
                                    and arm["own"]["status"] == "rested_in")
            if arm["clean"]:
                assert not arm["incoming"]["entered"]
    assert not expected
    total = data["summary"]["all"]
    assert total["pairs"] == sum(total[k] for k in
                                 ("fixed_only", "release_only", "both", "neither", "unresolved"))
    for arm in d.ARMS:
        sub = total[arm]
        assert sub["clean"] <= sub["contacts"] - sub["touched_entered"]
        assert total["pairs"] == sum(sub[k] for k in
                                     ("never_in", "rested_in", "entered_then_out", "unresolved"))


@pytest.mark.parametrize("lane", ["out_top", "in_top"])
def test_replay_post_contact_against_archive(lane):
    data = archive("deflect")

    def pick(rows):
        return next(r for r in rows if r["case"] == "center" and r["phase_ms"] == d.PHASE
                    and r["mode"] == d.MODE)

    ref = pick(archive("cover")["rows"])
    old = pick(r for r in archive("intercept")["rows"] if r["lane"] == lane and r["due_ms"] == 1200)
    model = d.sim.field()
    free = d.free_run(model, "center", lane, 280)
    row = next(r for r in data["rows"] if r["case"] == "center" and r["lane"] == lane
               and r["due_ms"] == 1200 and r["stop_x"] == 280)
    for arm in d.ARMS:
        release = arm == "release"
        trace = d.geo.restore(model, ref, 0 if release else None)
        past = old[arm]["0"] if release else old[arm]
        assert d.defended(model, "center", 1200, release, free, trace, past) == row[arm]
