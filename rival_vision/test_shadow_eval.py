"""Contract fixtures. No camera hardware or inference."""
import csv
from copy import deepcopy
import json

import pytest

from . import shadow_eval as ev

MS = ev.MS
START = 13_000_000_000_000


def fixture():
    rows = []
    for t in (100,250,850):
        exposure = START + t*MS
        fix = dict(cameras=["front"], time_s=t/1000, xy=[500+t,1000], velocity=[1000,0])
        obs = dict(exposure_ns=dict(front=exposure, rear=exposure+25*MS), fix=fix,
                   ready_ns=exposure+90*MS)
        rows.append(dict(tick_ns=exposure+100*MS, done_ns=exposure+110*MS,
                         observation=obs, action="push", reason="continue"))
    end = START+1450*MS
    rows.append(dict(tick_ns=end, done_ns=end, observation=None, action="stop", reason="end"))
    return dict(source="pi", clock="CLOCK_BOOTTIME", boot="bench", run_id="test",
                start_ns=START, deadline_ns=START+120*ev.NS, team="red", golden=False,
                sent_frames=0, shadow_only=True, fresh=3, fixes=3, rows=rows)


def reference_file(tmp_path, skip=(), **changes):
    file = tmp_path / "reference.csv"
    with file.open("w", newline="", encoding="utf8") as stream:
        w = csv.DictWriter(stream, fieldnames=ev.HEADER)
        w.writeheader()
        for i in range(0, 1000, 40):
            if i in skip:
                continue
            rec = dict(clock="CLOCK_BOOTTIME", source="pi", run_id="test", boot="bench",
                       sample_ns=START+i*MS, uncertainty_ns=1_000_000,
                       x_mm=500+i, y_mm=1000, yaw_cw_deg=0, role="reference_only")
            w.writerow(dict(rec, **changes))
    return file


def test_match_earlier_camera_not_latest_or_decision(tmp_path):
    report = fixture()
    r = ev.evaluate(report, *ev.reference(report, reference_file(tmp_path)))
    assert r["position_mm"]["maximum"] == 0
    assert r["velocity_mm_s"]["maximum"] == 0
    assert r["at_decision"]["hold_mm"]["p50"] == 100
    assert r["at_decision"]["constant_velocity_mm"]["maximum"] == 0
    assert r["at_decision"]["improved"] == 3
    assert r["events"][0]["exposure_ns"] == START+100*MS
    assert r["delivery_age_ms"]["p50"] == 100
    assert r["first_fix_ms"] == 200
    assert (r["losses"],r["reacquired"]) == (2,1)
    assert r["reacquisition_ms"]["maximum"] == 250
    assert r["outages"][-1]["recovered_ns"] is None
    assert r["fresh_time_fraction"] == pytest.approx((1450-200-250-150)/1450)


def test_missing_reference_and_wrong_direction(tmp_path):
    report = fixture()
    report["rows"][0]["observation"]["fix"]["velocity"] = [-1000,0]
    report["rows"][0]["observation"]["fix"]["xy"][1] += 125
    r = ev.evaluate(report, *ev.reference(report, reference_file(tmp_path, skip=(200,240,280))))
    assert r["velocity_mm_s"]["maximum"] == 2000
    assert r["position_mm"]["maximum"] == 125
    assert r["unmatched_position"] == r["unmatched_velocity"] == 1
    assert r["within75"] == 1 and r["within150"] == 2
    assert r["fixes"] == 3


def test_no_fixes_do_not_create_success(tmp_path):
    report = fixture()
    report["fixes"] = 0
    for row in report["rows"][:-1]:
        row["observation"]["fix"] = None
    r = ev.evaluate(report, *ev.reference(report, reference_file(tmp_path)))
    assert r["fresh_time_fraction"] == 0 and r["first_fix_ms"] is None
    assert r["position_mm"] is None and r["reacquisition_ms"] is None


@pytest.mark.parametrize("changes", [
    dict(clock="wall"), dict(boot="another"), dict(source="synthetic"), dict(run_id="other"),
    dict(role="onboard"), dict(sample_ns=0), dict(uncertainty_ns=6000000), dict(x_mm="nan")
])
def test_reference_identity_and_clock(tmp_path, changes):
    with pytest.raises(ValueError):
        ev.reference(fixture(), reference_file(tmp_path, **changes))


def test_bad_exposure_and_nonshadow(tmp_path):
    r = fixture()
    ref = ev.reference(r, reference_file(tmp_path))
    with pytest.raises(ValueError):
        ev.probe_reference(r)
    for mutation in ("future", "skew", "duplicate", "wrong_camera", "clock", "gold"):
        case = deepcopy(r)
        o = case["rows"][1]["observation"]
        if mutation == "future":
            o["ready_ns"] += 25*MS
        elif mutation == "skew":
            o["exposure_ns"]["rear"] += 15*MS
        elif mutation == "duplicate":
            o["exposure_ns"]["front"] = START+100*MS
        elif mutation == "wrong_camera":
            o["fix"]["cameras"] = ["left"]
        elif mutation == "clock":
            o["fix"]["time_s"] += .025
        else:
            case.update(golden=True, deadline_ns=START+60*ev.NS)
        with pytest.raises(ValueError):
            ev.evaluate(case, *ref)


def test_archived_live_probe():
    saved = ev.Path(__file__).parent / "results/live_probe.json"
    for report in json.loads(saved.read_text(encoding="utf8")):
        r = ev.evaluate(report, *ev.probe_reference(report))
        assert r["fixes"] == r["position_mm"]["n"] == r["velocity_mm_s"]["n"]
        assert r["fixes"] > 0 and r["source"] == "synthetic"
        assert r["policy_usage"]["status"] == "unavailable_legacy"
        assert r["policy_usage"]["calls"] is None


def test_explicit_timed_gold_allows_earlier_fix_only(tmp_path):
    report = fixture()
    report.update(golden=True, timed_gold=True, deadline_ns=START+60*ev.NS)
    ref = ev.reference(report, reference_file(tmp_path))
    r = ev.evaluate(report, *ref)
    assert r["timed_gold"] and r["position_mm"]["maximum"] == 0
    report["rows"][0]["observation"]["fix"]["time_s"] += .025
    with pytest.raises(ValueError, match="timestamp differs"):
        ev.evaluate(report, *ref)


def test_timing_with_and_without_process_start(tmp_path,monkeypatch):
    import sys
    report = fixture()
    for row in report["rows"][:-1]:
        o = row["observation"]
        o["begin_ns"] = o["ready_ns"]-30*MS
    data = tmp_path/"in.json"
    out = tmp_path/"out.json"
    data.write_text(json.dumps(report))
    monkeypatch.setattr(sys,"argv",["audit",str(data),"--out",str(out),"--timing-only"])
    ev.main()
    result, = json.loads(out.read_text())
    assert "within75" not in result and result["reference"]["kind"]=="none"
    t = result["stages_ms"]
    assert [t[k]["p50"] for k in ("capture_to_start","process","capture_to_ready","ready_to_tick",
                                  "fresh_policy","capture_to_done")]==[60,30,90,10,10,110]
    obs = report["rows"][0]["observation"]
    obs["begin_ns"] = obs["ready_ns"]+1
    with pytest.raises(ValueError,match="processing start"):
        ev.evaluate(report,lambda _: (None,None),{})
    del obs["begin_ns"]
    assert ev.evaluate(report,lambda _: (None,None),{})["stages_ms"]["process"]["n"]==2
