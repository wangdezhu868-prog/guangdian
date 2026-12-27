"""Cross-check the mechanical fixture's stationary logger, using only generated signals."""
from __future__ import annotations
import csv
import math
import pytest
from .dryrun import synthetic
from .calibrate import save


def test_synthetic_single_and_tilt_link(tmp_path):
    fixture=pytest.importorskip("hardware_v3.tactile.tilt_check")
    horizontal=tmp_path/"hand.json"
    save(horizontal,synthetic("single",1))
    plan=tmp_path/"plan.csv"
    with plan.open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(fixture.FIELDS)
        for i,a in enumerate(fixture.ANGLES):
            label=f"s{i:02d}"
            # Mock transduction used only to verify formats and monotonicity.
            log=synthetic("single",1,seed=100+i,stationary_fraction=.8*math.sin(math.radians(a)))
            dt=(i+1)*25_000_000_000
            for window in [log,*log["windows"]]:
                window["start_ns"]+=dt
                window["end_ns"]+=dt
            for event in log["events"]:event["ns"]+=dt
            save(tmp_path/(label+".json"),log)
            w.writerow([label,a,a,label+".json"])
    result=fixture.analyze(plan,horizontal,11.697)
    assert result["source"]=="synthetic" and result["issues"]==[]
    assert result["prototype_only"] and len(result["table"])==11
