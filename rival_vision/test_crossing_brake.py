"""No inference or devices. Validate the archived open-loop pulse sensitivity grid."""
import json

import numpy as np
import pytest

from . import crossing_brake as b


def trace(name, *, limit=.65, start="rest", delay=10, spec="nominal"):
    return b.trace(name,limit,start,delay,spec,[.65,0.],[0.,-.38])


def test_zero_target_does_not_imply_zero_velocity():
    held = trace("one")
    assert held["clear"] == 160 and held["before"] == [0,0] and held["pulse"] == [648,0]
    assert (held["targets"][:2] == 0.).all()
    assert held["targets"][2,0] == pytest.approx(.01)
    assert held["targets"][31,0] == pytest.approx(.15)
    assert (held["targets"][32:] == 0.).all()
    assert held["velocity"][32,0] > held["velocity"][33,0] > 0
    observed = b.free_motion(held)
    assert observed["clear_ms"] == 760 < observed["rest_ms"]
    assert observed["post_clear_mm"][0] > 0.
    low = trace("one",limit=.30)
    assert low["pulse"] == [298,0]
    np.testing.assert_array_equal(low["mm"], held["mm"])
    moved = trace("sidestep")
    assert moved["pulse"] == [0,380] and moved["mm"][-1,1] < 0
    with pytest.raises(ValueError):
        trace("one",delay=5)


def test_reference_step_and_rolling_stop():
    fast = trace("one",start="cruise",delay=0)
    weak = trace("one",start="cruise",delay=0,spec="brake80")
    assert fast["mm"][30,0] == pytest.approx(.648*150,abs=.0001)
    np.testing.assert_array_equal(fast["mm"][:31],weak["mm"][:31])
    assert weak["mm"][-1,0] > fast["mm"][-1,0] > 181.
    assert b.free_motion(weak)["rest_ms"] > b.free_motion(fast)["rest_ms"]
    assert b.free_motion(trace("keep"))["clear_ms"] is None


def test_swept_square_and_censoring():
    mm = np.zeros((b.N+1,2))
    op = np.tile(np.array(b.crossing.OWN)+[330.,280.],(b.N+1,1))
    op[1:] = np.array(b.crossing.OWN)+[280.,330.]
    # 328 mm intersects between two samples whose endpoints both lie outside.
    guard = b.interaction(mm,op)
    assert guard["entry_328_by_ms"] == 605 and guard["entry_294_by_ms"] is None
    op[1:] = np.array(b.crossing.OWN)+[250.,250.]
    hit = b.interaction(mm,op)
    assert hit["entry_294_by_ms"] == 605 and hit["progress_mm"] is None


def test_archived_grid_and_unavailable_progress():
    saved = json.loads((b.ROOT/"brake.json").read_bytes())
    assert b.report() == saved and saved["source"] == "synthetic_open_loop" and saved["sent_frames"] == 0
    assert len(saved["cases"]) == 24
    for row in saved["cases"]:
        runs = row["trials"]
        assert set(runs) == set(b.PULSES)
        assert all(q["risk"]["continue"]["entry_328_by_ms"] is None for q in runs.values())
        assert runs["keep"]["risk"]["return"]["entry_294_by_ms"] is not None
        if row["initial"] == "rest" or row["budget"] == .30:
            assert runs["one"]["risk"]["return"]["entry_328_by_ms"] is None
            assert runs["two"]["risk"]["return"]["entry_328_by_ms"] is None
            assert runs["one"]["risk"]["return"]["gain_over_sidestep_mm"] > 0.
        else:
            assert runs["one"]["risk"]["return"]["entry_294_by_ms"] == 1210
            assert runs["two"]["risk"]["return"]["entry_294_by_ms"] == 1210
        for trial in runs.values():
            for metrics in trial["risk"].values():
                if metrics["entry_294_by_ms"] is not None:
                    assert metrics["entry_328_by_ms"] <= metrics["entry_294_by_ms"]
                    assert metrics["gain_over_sidestep_mm"] is metrics["progress_mm"] is None
                else:
                    assert metrics["progress_mm"] <= b.GOAL_MM


def test_stopping_before_rival_returns_can_still_leave_a_blocked_route():
    cases = json.loads((b.ROOT/"brake.json").read_bytes())["cases"]
    runs = {(c["profile"],c["initial"],c["budget"]):c["trials"] for c in cases if c["delay_ms"] == 10}
    fast = runs["nominal","cruise",.65]["one"]
    hit = fast["risk"]["return"]
    assert fast["free"]["post_clear_mm"] == [115.965,0.]
    assert fast["free"]["clear_ms"] == 760
    assert hit["entry_328_by_ms"] == 1150 < fast["free"]["rest_ms"] == 1170 < hit["entry_294_by_ms"]
    assert hit["gain_over_sidestep_mm"] is None and fast["risk"]["continue"]["progress_mm"] == 219.645
    low = runs["nominal","cruise",.30]["one"]
    assert low["risk"]["return"]["gain_over_sidestep_mm"] == 42.9509
    for limit in (.30,.65):
        assert runs["nominal","rest",limit]["one"]["free"]["at1800_mm"] == [13.1403,0.]
    side = runs["brake80","cruise",.65]["sidestep"]
    assert side["risk"]["return"]["entry_328_by_ms"] == 1165
    assert side["risk"]["return"]["entry_294_by_ms"] is None
