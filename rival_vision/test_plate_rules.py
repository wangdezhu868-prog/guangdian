from copy import deepcopy
from hashlib import sha256
import json

import pytest

from . import plate_rules as r


def test_white_and_unknown_do_not_deduct_or_refresh_a_departed_pawn():
    labels = ["red_pawn", "white_king", "red_horse", "red_cannon", "unknown_unknown"]
    assert r.snapshot(labels, [0, 1]) == dict(score=1, white_count=1, ignored_white_value=10, unknown=0)
    assert r.snapshot(labels, [1])["score"] == 0
    assert r.snapshot(labels, [2, 3])["score"] == 6
    assert r.snapshot(labels, [0, 1, 4], truth=False)["score"] == 1
    for bad in ([0, 0], [-1], [4], [5], [True]):
        with pytest.raises(ValueError):
            r.snapshot(labels, bad)


def test_lane_tie_order_pass_and_empty_lookup_are_fixed():
    scores = dict.fromkeys(reversed(r.LANES), 0)
    assert r.best(scores) == "pass"
    scores["-4"] = scores["4"] = scores["8"] = 3
    assert r.best(scores) == "-4"
    scores["0"] = 3
    assert r.best(scores) == "0"
    assert r.red_lookup([], [])["lane"] == "pass"
    del scores["0"]
    with pytest.raises(ValueError):
        r.best(scores)


def test_white_disk_still_participates_in_template_matching():
    import numpy as np
    hits = [dict(x=500., y=900., view="rear", team="white", kind="king"),
            dict(x=590., y=900., view="rear", team="red", kind="pawn")]
    matrix = np.zeros((len(r.LANES), 2), int)
    matrix[0, 0] = 1
    matrix[1, :] = 1
    bank = [("fixture", r.p.memory.points(hits), matrix)]
    before = deepcopy(hits)
    old = r.lookup.query(bank, hits)
    corrected = r.red_lookup(bank, hits)
    assert hits == before and old["matched"] == corrected["matched"] == 2
    assert old["lane"] == "pass" and old["values"][:2] == [-10, -9]
    assert corrected["lane"] == "-2" and corrected["values"][:2] == [0, 1]


def test_deployed_decisions_cannot_see_the_judges_labels():
    name, path = next(r.p.sources())
    archive = r.read(r.p.OUT)["cases"][name]
    raw = r.read(path, archive["sha256"])
    packet, bank = raw["packets"][0], r.lookup.library()
    plan = r.select(packet, archive["estimated"], bank, name)
    frozen = deepcopy(plan)
    labels = raw["reference"]["labels"]
    out = r.grade(plan, archive["scored"], labels)
    assert plan == frozen and set(plan["lanes"]).isdisjoint({"oracle", "old_oracle_tiebreak"})
    assert all(out["lanes"][k] == v for k, v in frozen["lanes"].items())
    assert out["templates"]["removed"]["red"]["layout"] != name
    bad = deepcopy(archive["scored"])
    bad["0"]["known"] += 1
    with pytest.raises(ValueError):
        r.grade(plan, bad, labels)
    assert plan == frozen


def test_all_red_goal_snapshots_and_both_sets_of_nine_candidates():
    actual = r.report()
    assert actual == json.loads(r.OUT.read_bytes())
    assert actual["white_in_red"] == actual["unknown_prediction"] == actual["sent_frames"] == 0
    for path, digest in actual["source_sha256"].items():
        assert digest == sha256((r.ROOT / path).read_bytes()).hexdigest()
    source = r.read(r.ROOT / "net.json")
    assert len(actual["closed"]["cases"]) == 4 and actual["closed"]["end_ms"] == 4050
    for name, arms in actual["closed"]["cases"].items():
        assert set(arms) == {"stock", "xy", "cohort"}
        for arm, data in arms.items():
            old = source["cases"][name][arm]
            assert [e["score"] for e in data["events"]] == [e["red"] for e in old["events"]]
            assert data["final_score"] == old["events"][-1]["red"]
            assert data["first_white_ms"] < (data["first_red_ms"] or 4051)
            assert all(e["score"] >= 0 for e in data["events"])
    for group, n in (("original", 13), ("shuffle", 52)):
        z = actual[group]
        assert z["count"] == len(z["cases"]) == n
        for case in z["cases"].values():
            earned, goals = case["earned"], case["actual_red"]
            assert set(goals) == {*r.LANES, "pass"} and goals["pass"] == 0
            assert earned["oracle"] == max(goals.values()) and min(earned.values()) >= 0
            assert earned["straight"] == goals["0"] and earned["pulse4"] == goals["-4"]
            assert case["lanes"]["physics"] == r.best(case["physics_red"])
            for mode in ("lookup", "removed"):
                query = case["templates"][mode]
                assert query["old"]["layout"] == query["red"]["layout"]
                assert query["old"]["matched"] == query["red"]["matched"]
                assert query["red"]["lane"] == case["lanes"][mode]
                assert min(query["red"]["values"]) >= 0
            assert case["templates"]["removed"]["red"]["layout"] != case["family"]
            assert {k: goals[lane] for k, lane in case["lanes"].items()} == earned
            lo, hi = case["old_oracle_red_range"]
            assert lo <= earned["old_oracle_tiebreak"] <= hi <= earned["oracle"]
        for k, v in z["totals"].items():
            assert v["positive"] + v["zero"] == v["better"] + v["tied"] + v["worse"] == n
            assert v["total"] == sum(row["earned"][k] for row in z["cases"].values())
            assert v["total"] - z["totals"]["straight"]["total"] == v["net_vs_straight"]
        for k, v in z["reselected"].items():
            assert v["changed"] >= v["better"] + v["worse"]
            assert v["change_in_score"] == z["totals"][k]["total"] - z["totals"][v["previous"]]["total"]
