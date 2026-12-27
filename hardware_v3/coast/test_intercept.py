from hashlib import sha256
from itertools import product
import json
import math

import numpy as np
import pytest

from hardware_v3.coast import intercept as i


@pytest.mark.parametrize("axis,sign", [(0, 1), (0, -1), (1, 1), (1, -1)])
def test_continuous_first_incident_on_each_face(axis, sign):
    # Both sampled endpoints are clear. A discrete test would miss this pass.
    relative = np.zeros((2, 2))
    relative[:, axis] = [200 * sign, -200 * sign]
    t = i.sweep([0, 5], relative)
    assert t == pytest.approx(5 * (200 - 180.5) / 400)
    assert i.segment_hit((181, 0), (181, 0)) is None
    assert i.segment_hit((180.5, 0), (181, 0)) == 0.
    assert i.segment_hit((0, 0), (0, 0)) == 0.


def test_broad_square_is_not_a_round_corner_and_glancing_hit_is_continuous():
    assert i.segment_hit((181, 180), (174, 180)) is None
    assert i.segment_hit((190, 190), (150, 150)) == pytest.approx((43 - 33.5 / math.sqrt(2)) / 40)
    # Touches the vertex circle at its diagonal tangent. Both endpoints miss.
    p = 147 + 33.5 / math.sqrt(2)
    assert i.segment_hit((p + 10, p - 10), (p - 10, p + 10)) == pytest.approx(.5, abs=1e-6)
    assert i.segment_hit((190, 180.5), (130, 180.5)) == pytest.approx(43 / 60)
    assert i.segment_hit((100, 0), (0, 0), 0., 67.) == pytest.approx(.33)
    with pytest.raises(ValueError):
        i.sweep([1, 1], [[0, 0], [1, 2]])
    with pytest.raises(ValueError):
        i.segment_hit((1, float("nan")), (0, 0))


def test_moving_plate_and_arrival_thresholds():
    t = np.array([0., 5., 10.])
    disc = np.array([[200., 0.], [195., 0.], [190., 0.]])
    plate = np.array([[0., 0.], [10., 0.], [20., 0.]])
    assert i.sweep(t, disc) is None
    assert i.sweep(t, disc - plate) == pytest.approx(6.5)
    for lane, due in product(i.LANES, i.DUE):
        times, xy = i.incoming(lane, due)
        assert times[0] == due - 1200 and times[-1] == due + 67
        assert xy[0, 0] == 1000.
        np.testing.assert_allclose(xy[np.isin(times, [due - 67, due, due + 67]), 0],
                                   [433.5, 400., 366.5])
        assert abs(xy[-1, 1] - 1000.) < 266.5
    event = dict(kind="plate", ms=1133., outward_before=False)
    assert not i.label(event, 1200, "edge")
    assert i.label(event, 1200, "center")
    assert not i.label(event, 1200, "whole", require_return=True)
    assert not i.label(dict(event, ms=1267.), 1200, "whole")


def test_disc_interference_censors_only_the_remaining_future():
    def pose(x):
        return np.tile([x, 1000.], (601, 1))

    old = dict(spans_ms=dict(plate=[[0, 3000]]), resume_ms=100, outward_30_ms=140)
    direct = i.encounter((pose(750.), pose(240.), old), "center", 1200)
    assert direct["ms"] == 139. and direct["face"] == "+X"
    assert direct["request_before"] and not direct["outward_before"]
    early = i.encounter((pose(600.), pose(920.), old), "center", 1200)
    assert early == dict(kind="piece_first_or_tie", ms=26.)
    assert i.label(early, 1200, "edge") is None
    assert i.tally([(1200, direct, early)])["unknown"] == 1
    late = dict(kind="piece_first_or_tie", ms=1199.)
    assert i.label(late, 1200, "edge") is False
    assert i.label(late, 1200, "center") is None


def test_archived_geometry_and_paired_counts():
    raw = (i.c.ROOT / "cover.json").read_bytes()
    data = json.loads((i.c.ROOT / "intercept.json").read_text(encoding="utf8"))
    assert sha256(raw).hexdigest() == data["cover_sha256"]
    assert data["summary"] == i.summarize(data["rows"])
    assert data["lanes_mm"] == {k: list(v) for k, v in i.LANES.items()}
    assert data["cuts_ms"] == i.CUTS and data["due_ms"] == list(i.DUE)
    expected = set(product(i.c.MODES, (5, 10), i.c.CASES, i.LANES, i.DUE))
    for row in data["rows"]:
        due = row["due_ms"]
        expected.remove((row["mode"], row["phase_ms"], row["case"], row["lane"], due))
        assert set(row["release"]) == set(map(str, i.c.WAITS))
        for e in [row["fixed"], *row["release"].values()]:
            if e["kind"] == "none":
                assert e["ms"] is None
                continue
            assert due - 1200 <= e["ms"] <= due + 67
            if e["kind"] == "piece_first_or_tie":
                continue
            assert e["kind"] == "plate"
            assert e["request_before"] or not e["outward_before"]
            point = np.array(e["incoming_mm"])
            offset = np.maximum(0., np.abs(point - e["car_mm"]) - 147.)
            assert np.linalg.norm(offset) == pytest.approx(33.5, abs=3.e-6)
            y0, y1 = i.LANES[row["lane"]]
            np.testing.assert_allclose(point, [400. + .5 * (due - e["ms"]),
                1000. + y1 + (y1 - y0) * (e["ms"] - due) / 1200], rtol=0., atol=1.e-6)
    assert not expected
    for mode, wait in product(i.c.MODES, i.c.WAITS):
        item = data["summary"][mode][str(wait)]
        assert sum(item["edge"].values()) == 6 * len(i.LANES) * len(i.DUE)
        for k, n in item["edge"].items():
            assert n == sum(p[k] for p in item["lanes"].values())
            assert n == sum(p[k] for p in item["due"].values())
        for arm in ("release", "fixed"):
            z = item[arm]
            assert z["hits"] == z["held"] + z["regained"] + z["gap"]
            assert z["hits"] >= z["after_outward"]


def test_replay_one_real_cover_trajectory_in_both_arms():
    inputs = json.loads((i.c.ROOT / "cover.json").read_text(encoding="utf8"))
    outputs = json.loads((i.c.ROOT / "intercept.json").read_text(encoding="utf8"))
    ref = inputs["rows"][0]
    model = i.c.sim.field()
    for wait in (None, 600):
        restored = i.restore(model, ref, wait)
        for row in outputs["rows"][:len(i.LANES) * len(i.DUE)]:
            old = row["fixed"] if wait is None else row["release"][str(wait)]
            assert i.encounter(restored, row["lane"], row["due_ms"]) == old
