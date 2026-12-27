from hashlib import sha256
from itertools import product
import json

import pytest

from hardware_v3.coast import incoming_station as st


def archive(name):
    return json.loads((st.c.ROOT / (name + ".json")).read_bytes())


@pytest.mark.parametrize("x", st.STATIONS)
def test_projected_static_geometry_matches_independent_segment_solver(x):
    for lane in st.d.LANES:
        y0, y1 = st.d.geo.LANES[lane]
        hit = st.d.geo.segment_hit((1000. - x, y0), (400. - x, y1))
        assert (st.line_margin(lane, x) >= 0) == (hit is not None)
    assert st.line_margin("in_top", x) == st.line_margin("in_bottom", x)
    assert st.line_margin("out_top", x) == st.line_margin("out_bottom", x)


def test_nominal_centre_and_both_boundaries():
    assert all(st.line_margin(lane, 640) > 0. for lane in st.d.LANES)
    assert 0. < st.line_margin("out_top", 610) < 1.
    assert -1. < st.line_margin("in_top", 680) < 0.
    assert st.line_margin("in_top", 750) < 0.
    with pytest.raises(ValueError):
        st.StationLoop(900)


def test_reference_results_are_conditioned_on_the_original_lanes():
    stats = archive("incoming_station")["summaries"]
    for arm, counts in (("fixed", (24, 36, 36, 24)), ("release", (24, 48, 48, 32))):
        table = stats[arm]
        assert tuple(table[str(x)]["all"]["clean"] for x in st.STATIONS) == counts
        assert table["640"]["in_2100"]["clean"] == 12
        for values in table.values():
            overall = values["all"]
            assert overall["lost"] == overall["touched_entered"] == overall["unresolved"] == 0
            assert overall["own_retained"] == overall["end_station"] == 48


def test_all_stations_start_from_the_same_delivery_and_keep_budget():
    report = archive("incoming_station")
    raw = (st.c.ROOT / "deflect.json").read_bytes()
    assert report["source_sha256"] == sha256(raw).hexdigest()
    assert report["summaries"] == st.summarize(report["rows"])
    expected = set(product(st.c.CASES, st.d.LANES, st.d.DEPTHS, st.d.DUE, st.d.ARMS))
    ref = {(r["case"], r["lane"], r["stop_x"], r["due_ms"]): r
           for r in json.loads(raw)["rows"]}
    for row in report["rows"]:
        key = row["case"], row["lane"], row["stop_x"], row["due_ms"]
        expected.remove((*key, row["arm"]))
        baseline = ref[key][row["arm"]]
        assert row["delivery_verified"] and row["spawn_ms"] == baseline["spawn_ms"]
        assert set(row["stations"]) == set(map(str, st.STATIONS))
        for key in ("return_ms", "hits_ms", "clean", "incoming", "own", "car_final_mm"):
            assert row["stations"][str(st.REFERENCE)][key] == baseline[key]
        for z in row["stations"].values():
            assert z["return_ms"] == baseline["return_ms"]
            assert 0 <= z["peak_return_request_m_s"] <= .65
            assert 0 <= z["peak_applied_target_m_s"] <= .65
            hits = z["hits_ms"]
            assert bool(hits["plate"]) == (z["impact"] is not None)
            if z["impact"] is not None:
                assert row["spawn_ms"] <= z["impact"]["ms"] == hits["plate"][0]
            assert z["clean"] == (z["primary"] and z["incoming"]["status"] == "never_in"
                                  and z["own"]["status"] == "rested_in")
    assert not expected
    for arm, value in report["summaries"].items():
        assert value[str(st.REFERENCE)]["all"]["clean"] == 24
        for group in value.values():
            all_rows = group["all"]
            assert all_rows["total"] == 48
            assert all_rows["clean"] == 24 + all_rows["gained"] - all_rows["lost"]
            assert all_rows["clean"] <= all_rows["contacts"] - all_rows["touched_entered"]
            for key, count in all_rows.items():
                assert sum(z[key] for name, z in group.items() if name != "all") == count


@pytest.mark.parametrize("arm", st.d.ARMS)
@pytest.mark.parametrize("lane", ["out_top", "in_bottom"])
def test_full_motion_replay(arm, lane):
    ref, result = archive("deflect"), archive("incoming_station")
    def match(z):
        return z["case"] == "center" and z["lane"] == lane and z["stop_x"] == 280
    base, = (z for z in ref["rows"] if match(z) and z["due_ms"] == 2100)
    path, = (z for z in ref["controls"] if match(z))
    row, = (z for z in result["rows"] if match(z) and z["due_ms"] == 2100 and z["arm"] == arm)
    assert st.compare(st.sim.field(), base, arm, path) == row
