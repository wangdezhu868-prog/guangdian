from hashlib import sha256
from itertools import product
import json

import pytest

from hardware_v3.coast import incoming_choice as q


def test_one_frame_does_not_create_velocity_or_look_ahead():
    p = q.Fix(0, 0, 940., 860.)
    assert q.select([], 0, 0.) == "missing"
    assert q.select([p], 0, 0.) == "no_velocity"
    for y in (820., 920.):
        later = q.Fix(40, 45, 890., y)
        assert q.select([p, later], 44, 5.) == "no_velocity"
        assert q.select([p, later], 45, 5.) == ("out" if y < p.y else "in")
        assert q.select([p, later], 191, 5.) == "stale_or_late"
    assert q.select([p, p], 150, 0.) == "no_baseline"
    assert q.select([p, q.Fix(301, 301, 550., 740.)], 301, 0.) == "no_baseline"


@pytest.mark.parametrize("side", (-1, 1))
@pytest.mark.parametrize("direction", (-1, 1))
def test_opposite_ends_of_bounded_position_errors(side, direction):
    expected = "out" if direction == 1 else "in"
    for a, b, c, d in product((-5, 5), repeat=4):
        p = q.Fix(-40, -35, 940. + a, 1000. + side * 160. + b)
        r = q.Fix(0, 0, 890. + c, 1000. + side * (160. + direction * 30.) + d)
        assert q.select([p, r], 0, 5.) == expected
    tracked = q.Fix(0, 0, 890., 1000. + side * 160., (-600., side * direction * 80., 20.))
    assert q.select([tracked], 0, 5.) == expected
    result = q.read_stream([tracked], "fast", "a5")
    assert result["branch"] == ("release" if direction == 1 else "fixed")


def test_uncertain_or_late_input_cannot_pick_release():
    p = q.Fix(0, 0, 940., 860.)
    for r in (q.Fix(40, 40, 880., 850.), q.Fix(40, 40, 930., 800.),
              q.Fix(40, 40, 880., 1005.), q.Fix(40, 40, 880., 800., (-100., -5., 5.))):
        assert q.select([p, r], 40, 5.) == "ambiguous"
    assert q.select([p, q.Fix(40, 40, q.FRONT + 5., 800.)], 40, 5.) == "stale_or_late"
    with pytest.raises(ValueError):
        q.select([q.Fix(50, 40, 940., 860.)], 40, 0.)
    with pytest.raises(ValueError):
        q.select([q.Fix(40, 40, 940., 860., (1., 1., -1.))], 40, 0.)


def test_delivery_and_control_boundaries_freeze_the_choice():
    for lag, clock, first, tick in ((0, "fast", 40, 80), (75, "lagged", 120, 300)):
        frames = [q.Fix(first, first + lag, 900., 840.),
                  q.Fix(first + 40, first + 40 + lag, 830., 810.)]
        result = q.read_stream(frames, clock, "a5")
        assert result["first_direction_ms"] == tick and result["direction"] == "out"
        assert result["branch"] == "fixed"
    path = [(900., 840.)] * (q.d.sim.STEPS + 1)
    exposures = q.exposures(path, 0, "arena", "exact")
    assert [r.capture_ms for r in exposures[:5]] == [0, 300, 450, 600, 900]
    assert q.read_stream([], "arena", "exact")["branch"] == "fixed"


def test_replay_without_post_contact_or_future_decisions():
    root = q.d.c.ROOT
    data = json.loads((root / "incoming_choice.json").read_bytes())
    assert data["source_sha256"] == sha256((root / "deflect.json").read_bytes()).hexdigest()
    assert data == json.loads(json.dumps(q.study(), allow_nan=False))
    assert len(data["rows"]) == 48 * len(q.CLOCKS) * len(q.ERRORS)
    for r in data["rows"]:
        assert r["branch"] == "fixed" and r["spawn_ms"] > 0
        seen, ready = r["first_seen_ms"], r["first_direction_ms"]
        if seen is not None:
            assert r["spawn_ms"] <= seen < r["common_cutoff_ms"]
        if ready is None:
            assert r["correct"] is None and r["direction"] is None
        else:
            assert seen <= ready < r["common_cutoff_ms"] and r["correct"]
    for values in data["summary"].values():
        for z in values.values():
            assert z["available_at_zero"] == z["picked_release"] == z["wrong"] == 0
            assert z["clean"] == 24 and z["hindsight_any"] == 36 and z["total"] == 48
