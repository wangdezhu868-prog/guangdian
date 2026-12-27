from hashlib import sha256
import json

import numpy as np
import pytest

from hardware_v3.coast import cover as c


def test_absolute_time_windows_capture_exit_and_reentry():
    n = 1 + c.HORIZON // c.STEP_MS
    xy = np.tile([.68, 1.], (n, 1))
    vel = np.zeros_like(xy)
    xy[21:40, 0] = .54
    xy[40:, 0] = .75
    vel[40:65, 0] = .28
    inside = np.arange(n) >= 42
    rest = np.arange(n) >= 55
    spans = c.windows(xy, vel, inside, rest)
    assert spans["plate"] == [[0, 100], [200, 3000]]
    assert spans["near"] == [[200, 3000]]
    assert spans["plate_goal"] == spans["near_goal"] == [[275, 3000]]
    assert spans["station"] == spans["both"] == [[325, 3000]]
    assert c.covered(spans["plate"], 100) and not c.covered(spans["plate"], 105)
    assert not c.covered(spans["near_goal"], 370) and c.covered(spans["near_goal"], 375)
    assert c.sustained(spans["plate"]) == 200
    assert c.sustained([[2905, 3000]]) is None
    assert c.sustained([[2900, 3000]]) == 2900
    assert not c.covered([], 300)
    assert c.runs(np.zeros(4, bool)) == []
    with pytest.raises(ValueError):
        c.covered([], 302)


def test_earlier_deadlines_ignore_later_exits():
    prefix = [[0, 300]]
    assert c.covered(prefix, 300) and c.covered(prefix + [[305, 3000]], 300)
    assert not c.covered([[0, 295], [305, 3000]], 300)
    assert c.sustained(prefix) is None


def test_closed_loop_release_waits_without_freezing_the_piece():
    key = c.gmr.name("skill40", "zero", 1)
    archive = json.loads((c.ROOT / "gmr_return.json").read_text(encoding="utf8"))
    reference = archive["cases"][key][c.servo.PARAMS.index(c.CASES["center"])]
    model = c.sim.field()
    sample = (model, "center", "zero", 1)
    fixed = c.trial(*sample, False, 0, reference["fixed"])
    free = c.trial(*sample, True, 0, reference["release"])
    waited = c.trial(*sample, True, 600, reference["release"])
    assert fixed["archive_match"] and free["archive_match"]
    assert fixed["resume_ms"] == reference["fixed"]["reverse"]["switch_ms"]
    assert waited["resume_ms"] == c.sim.SETUP_MS + 600
    assert waited["first_positive_target_ms"] == waited["resume_ms"] + 5
    assert waited["first_in_ms"] == free["first_in_ms"] < waited["resume_ms"]
    assert waited["sustained_ms"]["near"] > free["sustained_ms"]["near"]
    assert len(fixed["spans_ms"]["plate"]) >= 2
    assert waited["spans_ms"]["plate"] == [[0, 3000]]
    with pytest.raises(ValueError):
        c.trial(*sample, False, 600, reference["fixed"])
    with pytest.raises(ValueError):
        c.trial(*sample, True, 0, {})


def test_cover_archive():
    data = json.loads((c.ROOT / "cover.json").read_text(encoding="utf8"))
    assert data["reference_sha256"] == sha256((c.ROOT / "gmr_return.json").read_bytes()).hexdigest()
    assert data["summary"] == c.compare(data["rows"])
    assert data["cases"] == {k: list(v) for k, v in c.CASES.items()}
    seen = set()
    for r in data["rows"]:
        key = r["mode"], r["phase_ms"], r["case"]
        assert key not in seen and key[0] in c.MODES and key[1] in (5, 10) and key[2] in c.CASES
        seen.add(key)
        assert r["fixed"]["setup_ms"] == 0 and r["fixed"]["archive_match"]
        assert set(r["release"]) == set(map(str, c.WAITS))
        for k, trial in r["release"].items():
            wait = int(k)
            assert trial["archive_match"] == (wait == 0)
            assert trial["setup_ms"] == 150 and trial["wait_ms"] == wait
            assert trial["resume_ms"] == 150 + ((wait + 39) // 40) * 40
        for trial in [r["fixed"], *r["release"].values()]:
            assert trial["observer_match"]
            masks = {}
            for metric in c.METRICS:
                spans = trial["spans_ms"][metric]
                values = np.zeros(601, bool)
                for a, b in spans:
                    values[a // 5:b // 5 + 1] = True
                assert c.runs(values) == spans
                masks[metric] = values
                assert trial["sustained_ms"][metric] == c.sustained(spans)
            assert np.all(masks["plate"] >= masks["near"])
            assert np.all(masks["near"] >= masks["station"])
            for joint, parent in (("plate_goal", "plate"), ("near_goal", "near"), ("both", "station")):
                np.testing.assert_array_equal(masks[joint], masks[parent] & masks["goal_rest"])
    assert len(seen) == 2 * 2 * 3
