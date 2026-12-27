"""Offline mathematical fixtures, never passed off as camera measurements."""
import json
from pathlib import Path

import numpy as np
import pytest

from hardware_v3.coast import validate_window as check
from hardware_v3.coast_io import analysis


def fixture(speed=1220., mu=.32, deg=0.):
    t = np.arange(61)/60.
    u = np.minimum(t, speed/(9810.*mu))
    travel = speed*u-.5*9810.*mu*u*u
    angle = np.deg2rad(deg)
    xy = [900., 420.] + travel[:, None]*np.array([np.cos(angle), np.sin(angle)])
    ns = np.rint(t*1.e9).astype(np.int64)+2_000_000_000
    return dict(settings=dict(source="synthetic", optics=dict(pose_bound_mm=.1, rest_jitter_mm=.1)),
                trajectory=dict(sample_ns=[int(ns[0])-16_666_667, *ns.tolist()],
                                id4=[xy[0].tolist(), *xy.tolist()], gap_mm=[0.]+[12.]*len(t)),
                first_clear_ns=int(ns[0]), initial_window=[1, 5],
                coast_fit=analysis.fit_free(ns, xy, .1), final_centres_mm={"4": xy[-1].tolist()})


def test_clear_speed_is_not_release_speed():
    d = fixture()
    r = check.diagnose(d)
    assert r["mu_check"] == r["heading_check"] == "inside"
    assert r["conditional_speed_check"] == "inside"
    assert r["intervals"]["mu"][0] <= .32 <= r["intervals"]["mu"][1]
    assert r["intervals"]["clear_speed_mm_s"][0] <= 1220 <= r["intervals"]["clear_speed_mm_s"][1]
    assert r["release_if_separated_in_last_gap_mm_s"][1] > 1260
    d["trajectory"]["gap_mm"][0] = 3.
    assert check.diagnose(d)["conditional_speed_check"] == "missing"
    d["initial_window"] = None
    assert "unresolved" in check.diagnose(d)


def test_outside_domain_and_unresolved_bounds():
    r = check.diagnose(fixture(1000., .46, 7.))
    assert r["mu_check"] == r["heading_check"] == r["conditional_speed_check"] == "outside"
    assert check.compare([.22, .25], [.24, .40]) == "uncertain"
    assert check.bounds(np.arange(6.), np.zeros((6, 2)), [0, 0], 1.) is None
    with pytest.raises(ValueError):
        check.compare([float("nan"), .4], [.24, .4])


def test_empty_batch_does_not_validate():
    r = check.audit()
    assert not r["validated_release"] and not r["auto_apply"]
    assert r["status"] == "missing_raw_trials" and not r["records"]
    assert r["assumptions"]["speed_mm_s"][0] < 1274 < r["assumptions"]["speed_mm_s"][1]


def test_rejects_synthetic_metadata_and_duplicates_before_decode(tmp_path):
    cfg = check.read(Path(check.capture.__file__).parent/"settings.template.json")
    cfg.update(run_id="fixture", piece_id="disc", surface="mat", setup_id="rig")
    cfg["optics"].update(max_exposure_us=500., pose_bound_mm=1., line_bound_mm=1., rest_jitter_mm=1.)
    meta = dict(source="synthetic", run_id="fixture", boot="a"*64, raw_sha256="b"*64,
                clock=check.CLOCK, profile=dict(id="SIM", optics="virtual"),
                events=[dict(sensor_ns=20, saved_ns=80)])
    path = tmp_path/"metadata.json"
    path.write_text(json.dumps(meta), encoding="utf8")
    with pytest.raises(ValueError, match="original Pi"):
        check.admit(tmp_path, cfg, {"source": "pi"}, [])
    meta.update(source="pi", profile=dict(id="test", optics="test"))
    path.write_text(json.dumps(meta), encoding="utf8")
    old = dict(identity=("rig", "mat"), id="other", sha="b"*64, boot="a"*64, start=10, end=21)
    with pytest.raises(ValueError, match="duplicate"):
        check.admit(tmp_path, cfg, {"source": "pi"}, [old])
    old["sha"] = "c"*64
    with pytest.raises(ValueError, match="overlapping"):
        check.admit(tmp_path, cfg, {"source": "pi"}, [old])
    cfg["mode"] = "pair"
    with pytest.raises(ValueError, match="free"):
        check.admit(tmp_path, cfg, {"source": "pi"}, [])
