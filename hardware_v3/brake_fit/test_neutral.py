"""Synthetic host writes, D feedback and roof markers. No hardware."""
import csv
import json
from copy import deepcopy

import pytest

from hardware_v3.electronics.chassis_link import ZERO
from hardware_v3.stop.dryrun import T0, wire
from . import grip, neutral
from .test_grip import example


def _body(path, rows):
    rows[-1]["events"] = len(rows)-2
    path.write_text("".join(json.dumps(w)+"\n" for w in rows), encoding="utf8")


def trial(root, profile="neutral", face="L"):
    # Both trials share one *synthetic trajectory* and the same decision
    # anchor. Adding the intermediate write must not move that anchor.
    row = example(root/profile, face=face, profile="reverse")
    row.update(profile=profile, layout="empty", piece_set="empty", witness="",
               encoder_scale=str(60/72))
    for key in grip.PATHS:
        row[key] = str((root/profile/row[key]).relative_to(root))
    if profile == "neutral":
        row["run_id"] += "-neutral"
        path = root/row["body"]
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        rows[0]["run_id"] = row["run_id"]
        i = next(i for i,v in enumerate(rows) if v.get("sent_ns") == T0+1000*neutral.MS)
        rows.insert(i, dict(rows[i], sent_ns=T0+998*neutral.MS, wire=ZERO.hex()))
        _body(path, rows)
        for key in ("log", "settings"):
            path = root/row[key]
            path.write_text(json.dumps(dict(grip.read(path), run_id=row["run_id"])))
    return row


def test_sheet(tmp_path):
    path = tmp_path/"pairs.csv"
    neutral.template(path, "silicone", "R", 2)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == grip.FIELDS
    assert [r["profile"] for r in rows] == ["reverse", "neutral", "neutral", "reverse"]
    assert len({r["pair"] for r in rows}) == 2
    assert len({r["run_id"] for r in rows}) == 4
    assert all(r["wheel"] == "silicone" and r["face"] == "R" and not r["fixed_checked"] for r in rows)
    with pytest.raises(FileExistsError):
        neutral.template(path, "silicone", "R", 2)


@pytest.mark.parametrize("face", list("FBLR"))
def test_pair_from_recordings(tmp_path, face):
    sheet = tmp_path/"pairs.csv"
    with sheet.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, grip.FIELDS)
        w.writeheader()
        for profile in neutral.PROFILES:
            w.writerow(trial(tmp_path, profile, face))
    with pytest.raises(ValueError, match="wrong source"):
        neutral.batch(sheet, .2, 10., 5.)
    result = neutral.batch(sheet, .2, 10., 5., synthetic=True)
    json.dumps(result, allow_nan=False)
    assert result["evidence"] == "synthetic_only" and not result["motion_authorized"]
    a, b = [r["metrics"] for r in result["runs"]]
    assert a["host"]["commands_mm_s"] == [-60, 60, 0]
    assert b["host"]["commands_mm_s"] == [-60, 0, 60, 0]
    assert b["host"]["write_gap_ms"] == 2
    assert b["host"]["decision_to_reverse_ms"] == 5
    assert b["feedback"]["first_positive_received_ns"] == T0+1000*neutral.MS
    assert b["feedback"]["zero_before_positive_received_ns"] is None
    assert b["mcu_received_ns"] is b["mcu_sampled_zero"] is None
    assert b["advance_after_reverse_write"]["minimum_mm"] > 0
    item, = result["comparisons"]
    assert not item["excluded"]
    diffs = item["neutral_minus_reverse"]
    assert diffs["interpolated_from_decision"]["signed_mm_300"] == pytest.approx(0., abs=.001)
    assert diffs["interpolated_from_event"]["signed_mm_300"] == pytest.approx(-.24, abs=.01)
    assert a["interpolated_from_event"]["signed_mm_150"] == pytest.approx(9., abs=.01)


def test_zero_feedback_not_sampling_proof(tmp_path):
    row = trial(tmp_path)
    path = tmp_path/row["body"]
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    i = next(i for i,r in enumerate(rows) if r.get("received_ns") == T0+1000*neutral.MS)
    rows.insert(i, dict(rows[i], received_ns=T0+999*neutral.MS, wire=wire(bytes([0x7b])+bytes(19)+b"\x2e\xe0").hex()))
    _body(path, rows)
    m = neutral.analyze(tmp_path, row, synthetic=True)["metrics"]
    assert m["feedback"]["zero_before_positive_received_ns"] == T0+999*neutral.MS
    assert m["mcu_sampled_zero"] is None
    with pytest.raises(ValueError, match="expected one-step"):
        grip.analyze(tmp_path, dict(row, profile="reverse"))


@pytest.mark.parametrize("change,reason", [
    ("no_zero","stages"), ("direct_has_zero","stages"), ("extra_stage","stages"),
    ("another_decision","fresh decision"), ("brake_tag","terminal brake"),
    ("stale","old motion"), ("wrong_clock","shared clock"), ("hand","stationary"),
    ("needs_raw","raw.y8"), ("loaded","empty trial"), ("missing_feedback","heartbeat"),
])
def test_bad_evidence(tmp_path, change, reason):
    row = trial(tmp_path)
    path = tmp_path/row["body"]
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    i = next(i for i,v in enumerate(rows) if v.get("sent_ns") == T0+998*neutral.MS)
    if change == "no_zero":
        rows.pop(i)
    elif change == "direct_has_zero":
        row["profile"] = "reverse"
    elif change == "extra_stage":
        rows.insert(i+2, dict(rows[i], sent_ns=T0+1001*neutral.MS))
    elif change == "another_decision":
        rows[i]["decision_ns"] -= 1
    elif change == "brake_tag":
        rows[i]["brake"] = True
    elif change == "stale":
        for w in rows:
            if w["kind"] == "tx":
                w["decision_ns"] -= 220*neutral.MS
    elif change in ("wrong_clock","needs_raw"):
        top = tmp_path/row["log"]
        change_top = {"boot":"other"} if change == "wrong_clock" else {"kind":"stop_luma"}
        top.write_text(json.dumps(dict(grip.read(top), **change_top)))
    elif change == "hand":
        rows[0]["stationary"] = True
    elif change == "loaded":
        row["pieces"] = "1"
    elif change == "missing_feedback":
        rows = [w for w in rows if w.get("received_ns") != T0+1000*neutral.MS]
    _body(path, rows)
    with pytest.raises(ValueError, match=reason):
        neutral.analyze(tmp_path, row, synthetic=True)


def test_plateau_disagreement_and_identity(tmp_path):
    runs = [neutral.analyze(tmp_path, dict(trial(tmp_path, p), encoder_scale="1"), synthetic=True)
            for p in neutral.PROFILES]
    item, = neutral.compare(runs, .2, 10, 5)["comparisons"]
    assert "neutral.encoder_disagreement" in item["excluded"] and not item["neutral_minus_reverse"]
    a,b = runs
    with pytest.raises(ValueError, match="duplicate"):
        neutral.compare([a,a], .2, 10, 5)
    with pytest.raises(ValueError, match="missing paired"):
        neutral.compare([a], .2, 10, 5)
    with pytest.raises(ValueError, match="trial conditions"):
        neutral.compare([a,dict(b,wheel="silicone")], .2, 10, 5)
    other = deepcopy(b)
    other["metrics"]["host"]["commands_mm_s"][-2] = 61
    with pytest.raises(ValueError, match="commanded speeds"):
        neutral.compare([a,other], .2, 10, 5)
    with pytest.raises(ValueError, match="overlapping"):
        neutral.compare([dict(r,source="pi") for r in runs], .2, 10, 5)


def test_unknown_response_is_retained(tmp_path):
    a = neutral.analyze(tmp_path, trial(tmp_path,"reverse"), synthetic=True)
    row = trial(tmp_path)
    path = tmp_path/row["log"]
    top = grip.read(path)
    center = None
    for r in top["events"]:
        if r["sensor_ns"]+500_000 >= T0+1000*neutral.MS:
            if center is None:
                center = r["corners"]["4"]
            r["corners"]["4"] = center
    path.write_text(json.dumps(top))
    b = neutral.analyze(tmp_path, row, synthetic=True)
    item, = neutral.compare([a,b], .2, 10, 5)["comparisons"]
    assert item["advance_observed"] == {"reverse":True, "neutral":False}
    assert item["neutral_minus_reverse"]["interpolated_from_decision"]["signed_mm_300"] < -17


def test_disjoint_exposures_and_positive_margin():
    assert neutral._advance([.1, .12], [0, 14], .02, 1) is None
    assert neutral._advance([.1, .2], [0, 2], .02, 1) is None
    d = neutral._advance([.1, .12, .2], [0, -1, 2], .02, 1)
    assert d["interval_ms"] == pytest.approx([100., 220.])
    assert d["minimum_mm"] == 1


def test_repeated_zeros_are_one_stage():
    def event(ts, u, origin, brake=False):
        return dict(sent_ns=ts*neutral.MS, body_mm_s=(0,-u,0), brake=brake,
                    decision_ns=origin*neutral.MS, frame_seq=None)
    rows = [event(0,0,0), event(50,-100,40), event(90,0,80), event(100,0,80),
            event(130,120,80), event(430,0,420,True)]
    result = neutral._protocol(rows, "R", "neutral")
    assert result["neutral_sent_ns"] == [90*neutral.MS,100*neutral.MS]
    assert result["write_gap_ms"] == 40
    rows[-1]["sent_ns"] -= 1
    with pytest.raises(ValueError, match="300 ms"):
        neutral._protocol(rows, "R", "neutral")
