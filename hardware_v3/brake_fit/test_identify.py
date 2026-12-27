"""Numerical and archive rejection checks. No Pi source or vehicle required."""
from dataclasses import replace
import csv
import json

import numpy as np
import pytest

from . import grip, identify as model
from .test_grip import example


BOUNDS = (400.,4200.)
BRAKE = dict(F=1300.,B=1900.,L=1550.,R=1650.)
DRIVE = dict(F=2100.,B=1450.,L=1750.,R=1350.)


def trace(face,mode,i,initial=300.,duration=.72):
    # Use an independent signed reference. Stop F requires B deceleration.
    force = dict(F="B",B="F",L="R",R="L")[face] if mode=="stop" else face
    v = initial if mode=="stop" else -initial
    target = 0. if mode=="stop" else 320.
    series = [0.]
    for _ in range(200):
        cap = BRAKE[force] if v*(target-v) < 0 else DRIVE[force]
        v += .005*float(np.clip((target-v)/.035,-cap,cap))
        series.append(series[-1]+v*.005)
    t = np.arange(.006+i*.0007,duration,.019)
    x = np.interp(t,np.arange(len(series))*.005,series)
    return model.Trace(f"{face}-{mode}-{i}",face,mode,initial,
                       (initial-.05,initial+.05),target,t,-x if mode=="stop" else x,.03)


def complete(i):
    return [trace(f,m,i) for f in BRAKE for m in ("stop","reverse")]


def test_full_holdout_and_force_signs():
    train,held = complete(0)+complete(1),complete(2)
    result = model._estimate(train,held,BOUNDS)
    json.dumps(result,allow_nan=False)
    assert result["status"] == "holdout_supported"
    assert result["candidate"]["brake_mm_s2"] == pytest.approx(BRAKE,abs=.05)
    assert result["candidate"]["drive_mm_s2"] == pytest.approx(DRIVE,abs=.05)
    assert result["cells"]["B_stop"]["train"] == ["F-stop-0","F-stop-1"]
    assert result["cells"]["B_reverse"]["holdout"] == ["B-reverse-2"]
    assert max(r["fitted"]["rmse_mm"] for r in result["holdout"]) < .01
    assert max(r["nominal"]["rmse_mm"] for r in result["holdout"]) > 1
    held[-1] = replace(held[-1],x=held[-1].x + 50*held[-1].times)
    bad = model._estimate(train,held,BOUNDS)
    assert bad["candidate"] is None and bad["status"] == "holdout_mismatch"
    assert bad["train"] == result["train"]
    assert bad["holdout"][-1]["outside_envelope_mm"] > 0
    unexcited = [trace("F","stop",2,initial=8.)]+complete(2)[1:]
    weak = model._estimate(train,unexcited,BOUNDS)
    assert weak["candidate"] is None and weak["status"]=="holdout_not_excited"


def test_trial_leakage_and_missing_coverage():
    one = complete(0)
    with pytest.raises(ValueError,match="leakage"):
        model._estimate(one,one,BOUNDS)
    missing = model._estimate(one,complete(1)[:-1],BOUNDS)
    assert missing["status"] == "unidentified" and missing["candidate"] is None
    assert missing["cells"]["R_reverse"]["status"] == "missing_holdout"
    assert missing["cells"]["F_stop"]["status"] == "insufficient_repeats"
    with pytest.raises(ValueError,match="bounds"):
        model._estimate([],[],(0.,1000.))


def test_nonidentifiability_and_wrong_prior():
    slow = [trace("F","stop",i,initial=8.) for i in range(2)]
    assert model._fit_cell(slow,BOUNDS) == (None,"bounds_not_resolved")
    rows = [trace("F","stop",i) for i in range(2)]
    assert model._fit_cell([rows[0],replace(rows[1],wire_before=310)],BOUNDS)[1]=="insufficient_repeats"
    assert model._fit_cell(rows,(500.,1200.))[0] is None
    noisy = [replace(r,error=100.) for r in rows]
    assert model._fit_cell(noisy,BOUNDS)[0] is None
    # At 600 mm/s the 300 ms switch may cover braking only. It cannot tell
    # us the drive limit when every observed speed is still negative.
    short = [trace("F","reverse",i,initial=600.,duration=.3) for i in range(2)]
    assert model._fit_cell(short,BOUNDS,(1300.,(1299.,1301.)))[0] is None


def test_nominal_matches_existing_grip_and_straddling_envelope():
    times = np.array([.15,.3])
    measured = {"commands_mm_s":[-300,320,0],"approach_ground_mm_s":300.,
                "signed_mm_150":0.,"signed_mm_300":0.}
    ref = grip.model_gap("reverse",0,measured)["sim_mm"]
    np.testing.assert_allclose(model._path(times,300,320,1800,1800),
                               [ref["signed_mm_150"],ref["signed_mm_300"]])
    r = replace(trace("B","reverse",0),speed_range=(285.,315.))
    lo,hi = model._envelope(r,(1650.,1950.),(1000.,1750.))
    for speed in (285.,300.,315.):
        for br in (1650.,1900.,1950.):
            for drive in (1000.,1450.,1750.):
                x = model._path(r.times,speed,r.target,br,drive)
                assert np.all(lo <= x) and np.all(x <= hi)


@pytest.mark.parametrize("mode",["stop","reverse"])
def test_raw_replay_and_pi_gate(tmp_path,mode):
    row = example(tmp_path,face="R",profile=mode)
    r = grip.analyze(tmp_path,row)
    trace,window,body = model._transition(r,tmp_path,row)
    assert trace.force == ("L" if mode=="stop" else "R")
    assert trace.speed == pytest.approx(60.,abs=.05)
    assert trace.x[-1] == pytest.approx(-12. if mode=="stop" else 88.8,abs=.1)
    assert window[1]<window[2] and "size_mm" in body
    sheet = tmp_path/"sheet.csv"
    with sheet.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,grip.FIELDS)
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(ValueError,match="Pi source"):
        model.identify(sheet,sheet,"stock",BOUNDS,(.2,10.,10.))
    with pytest.raises(ValueError,match="changed"):
        model._transition(dict(r,sha256=dict(r["sha256"],body="wrong")),tmp_path,row)


def test_stalls_load_and_mixed_conditions(tmp_path):
    rows = [grip.analyze(tmp_path,example(tmp_path,w)) for w in grip.WHEELS]
    limits = (.2,10.,10.)
    for r in rows:
        r["conditions"].update(layout="empty",piece_set="empty")
    model._validate(rows,limits)
    altered = [dict(r,pair="other",run_id="other_"+r["run_id"],
                    sha256=dict(r["sha256"],log="a"+r["wheel"],body="b"+r["wheel"]),
                    conditions=dict(r["conditions"],surface="other")) for r in rows]
    with pytest.raises(ValueError,match="mixed condition"):
        model._validate(rows+altered,limits)
    # Pure eligibility tests use in-memory tags only. The file reader rejects
    # synthetic records independently, as checked above.
    r = dict(rows[0],source="pi")
    with pytest.raises(ValueError,match="encoder slip"):
        model._eligible(r)
    with pytest.raises(ValueError,match="empty Pi"):
        model._eligible(dict(r,pieces=5))
    m = dict(r["metrics"],encoder_above_ground_band=False,approach_encoder_mm_s=60.,slip_proxy=0.)
    model._eligible(dict(r,metrics=m))
    with pytest.raises(ValueError,match="stall"):
        model._eligible(dict(r,metrics=dict(m,approach=dict(m["approach"],speed_interval_mm_s=[0.,65.]))))
    with pytest.raises(ValueError,match="tracked command"):
        model._eligible(dict(r,metrics=dict(m,commands_mm_s=[100,0])))

def test_decision_clock_does_not_add_brake_lag_twice():
    r=trace("F","reverse",1)
    assert model.decision_check(r,1800,1800) is None
    r=replace(r,decision=dict(age_ns=155000000,along_accel_mm={"150":-45.,"300":-70.}))
    points=model.decision_check(r,1800,1800)["along_accel_mm"]
    assert points["150"]["fitted_after_write"]==pytest.approx(-45.)
    assert points["150"]["fitted_residual"]==pytest.approx(0.)
    assert points["150"]["nominal_now"]>-45.
    expected=-.155*r.speed+model._path(np.array([.145]),r.speed,r.target,1800,1800)[0]
    assert points["300"]["nominal_after_write"]==pytest.approx(expected)
    assert points["300"]["fitted_after_write"]==pytest.approx(expected)
