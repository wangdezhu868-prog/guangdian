from hashlib import sha256
from itertools import product
import json

import pytest

from hardware_v3.coast import station_probe as p


def archive():
    return json.loads((p.c.ROOT / "station_probe.json").read_bytes())


def test_frozen_design_distinct_from_smaller_grid():
    assert p.STATIONS == (750, 640) and p.DUE == (1050, 1950) and p.STOP == 310
    assert set(p.DUE).isdisjoint(p.d.DUE) and p.STOP not in p.d.DEPTHS
    for direction, a, b in product(("out", "in"), p.DELTAS, p.DELTAS):
        upper = direction + "_top"
        y0, y1 = p.d.geo.LANES[upper]
        start, end = p.path(upper, a, b)
        assert p.path(direction + "_bottom", a, b) == (-start, -end)
        assert start == y0 - 33.5 * a
        assert end == pytest.approx(y0 + (y1 - y0) * 1.15 - 8.375 * b)
        assert -266.5 < end < 0
        assert (abs(end) > abs(start)) == (direction == "out")
    with pytest.raises(ValueError):
        p.path("out_top", 0, 1)


def test_all_unopposed_paths_score_and_are_reused_in_each_arm():
    data = archive()
    raw = (p.c.ROOT / "incoming_station.json").read_bytes()
    assert data["source_sha256"] == sha256(raw).hexdigest()
    assert data["stations_mm"] == [750, 640] and data["summaries"] == p.summarize(data["rows"])
    assert len(data["controls"]) == 48 and len(data["rows"]) == 192
    expected = set(product(p.c.CASES, p.d.LANES, p.DELTAS, p.DELTAS))
    def key(r):
        return r["case"], r["lane"], r["start_sign"], r["stop_sign"]
    controls = {key(r): r for r in data["controls"]}
    assert set(controls) == expected
    for z in controls.values():
        assert z["status"] == "rested_in" and z["entered"] and z["final_margin_mm"] > 0
        assert z["final_mm"] == pytest.approx([310., 1000. + z["stop_y_offset_mm"]])
        assert z["start_velocity_m_s"][0] < 0
    pairs = set(product(expected, p.DUE, p.d.ARMS))
    for row in data["rows"]:
        pairs.remove((key(row), row["due_ms"], row["arm"]))
        z = controls[key(row)]
        assert row["spawn_ms"] + z["gate_step"] * p.c.STEP_MS == row["due_ms"]
        assert row["spawn_ms"] > p.sim.SETUP_MS and row["delivery_verified"]
        pair = row["stations"]
        assert set(pair) == {"750", "640"} and pair["750"]["return_ms"] == pair["640"]["return_ms"]
        for y in pair.values():
            assert y["peak_return_request_m_s"] <= .65 and y["peak_applied_target_m_s"] <= .65
            assert y["clean"] == (y["primary"] and y["incoming"]["status"] == "never_in"
                                  and y["own"]["status"] == "rested_in")
    assert not pairs
    for stats in data["summaries"].values():
        assert stats["all"]["total"] == 96
        for z in stats.values():
            assert z["candidate"] == z["baseline"] + z["net"] == z["both"] + z["gained"]
            assert z["baseline"] == z["both"] + z["lost"]
            assert z["total"] == z["both"] + z["lost"] + z["gained"] + z["neither"]
        for col in ("gained", "lost", "candidate", "baseline", "both", "neither", "total"):
            assert sum(v[col] for k, v in stats.items() if k.startswith("shift_")) == stats["all"][col]
            assert sum(v[col] for k, v in stats.items() if k.startswith(("in_", "out_"))) == stats["all"][col]


@pytest.mark.parametrize("lane,due", [("in_bottom", 1950), ("out_top", 1050)])
def test_replay_new_control_and_both_deliveries(lane, due):
    data = archive()
    model = p.sim.field()
    z = p.control(model, "center", lane, 1, -1)
    assert z in data["controls"]
    for arm in p.d.ARMS:
        assert p.pair(model, z, due, arm) in data["rows"]
