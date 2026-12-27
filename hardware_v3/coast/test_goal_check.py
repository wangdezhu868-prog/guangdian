"""Offline geometry fixtures. No camera, Pi clock or physical evidence."""
import copy
from pathlib import Path

import numpy as np
import pytest

from hardware_v3.coast import goal_check as goal
from hardware_v3.coast_io import analysis, dryrun


CLEAR = [890., 100., 1490., 750.]


def settings():
    cfg = goal.read(Path(analysis.__file__).parent / "settings.template.json")
    cfg.update(run_id="a", piece_id="disc", setup_id="rig", surface="mat",
               front_lines_mm=[1050.5], top_lines_mm=[128.])
    cfg["optics"].update(max_exposure_us=500., pose_bound_mm=1.,
                         line_bound_mm=1., rest_jitter_mm=.5)
    return cfg


def trace(end=(1200., 428.)):
    # Mathematical test fixture for the geometric reducer only.
    cfg = settings()
    cfg["source"] = "synthetic"
    xy = np.array([[830.5, 428.], [930., 428.], [940.5, 428.], [960.5, 428.],
                   [1084., 428.], [1100., 428.]] + [list(end)]*30)
    t = np.arange(len(xy), dtype=np.int64)*16_000_000
    return dict(settings=cfg, trajectory=dict(sample_ns=t.tolist(), id4=xy.tolist(),
                gap_mm=[0.]*3+[20.]*(len(t)-3)), first_clear_ns=int(t[3]), pin_ns=int(t[2]),
                goals={"4": analysis.goals(cfg, t, xy, 2, xy[-1])})


def test_separation_distance_uses_near_and_clear_not_final_position():
    a = goal.measure(trace(), CLEAR)
    b = goal.measure(trace((1070., 428.)), CLEAR)
    assert a["separation"] == b["separation"]
    assert a["separation"]["conditional_distance_mm"] == [88., 112.]
    assert a["separation"]["distance_check"] == "inside"
    assert a["conditional_100mm_observed"] and a["extra_margin_at_rest"]
    assert b["whole_at_rest"] == "out" and b["sampled_in_then_out"]
    assert not b["conditional_100mm_observed"]


@pytest.mark.parametrize("point", [(1084., 428.), (1417., 428.), (1200., 161.5), (1200., 694.5)])
def test_four_edges_and_uncertainty(point):
    a = goal.measure(trace(point), CLEAR)
    assert a["whole_at_rest"] == "uncertain" and not a["conditional_100mm_observed"]
    assert a["rest_margin_mm"] == [-2., 2.]
    d = trace()
    d["trajectory"]["id4"][-1] = [1085., 428.]
    assert goal.measure(d, CLEAR)["whole_at_rest"] == "uncertain"


def test_unresolved_separation_and_wrong_direction():
    d = trace()
    d["trajectory"]["gap_mm"][-1] = 2.
    a = goal.measure(d, CLEAR)
    assert a["whole_at_rest"] == "in" and a["separation"]["distance_check"] == "missing"
    assert not a["conditional_100mm_observed"]
    d = trace()
    d["trajectory"]["id4"][3][0] = 935.
    assert goal.separation(d)["reason"] == "backward_between_samples"
    d["trajectory"]["id4"][3][0] = 970.
    assert goal.separation(d)["distance_check"] == "uncertain"
    d["first_clear_ns"] = None
    assert goal.separation(d)["distance_check"] == "missing"
    with pytest.raises(ValueError, match="clear area"):
        goal.measure(trace((1480., 428.)), CLEAR)


def test_single_declared_geometry_and_actual_space():
    cfg = settings()
    assert goal.geometry(cfg, CLEAR)["direction"] == "+X"
    for invalid in ([890., 100., 1450., 750.], [890., 100., 1490., 728.],
                    [890., 100., 1501., 750.], [920., 100., 1490., 750.]):
        with pytest.raises(ValueError):
            goal.geometry(cfg, invalid)
    cfg["front_lines_mm"].append(980.)
    with pytest.raises(ValueError, match="single"):
        goal.geometry(cfg, CLEAR)


def test_existing_synthetic_stream_can_test_geometry_only():
    stream, lens, cfg, _ = dryrun.session(speed=1000., noise=0.)
    cfg.update(front_lines_mm=[1050.5], top_lines_mm=[128.])
    result = goal.measure(analysis.analyze(stream, lens, cfg), CLEAR)
    assert result["whole_at_rest"] == "in"
    assert result["separation"]["distance_check"] == "uncertain"
    with pytest.raises(ValueError, match="free Pi"):
        goal.geometry(cfg, CLEAR)


def test_declaration_integrity_and_missing_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(goal.log, "boot_id", lambda: "a"*64)
    monkeypatch.setattr(goal.log, "ns", lambda: 100)
    lens = dict(source="pi", reject=[])
    plan = goal.declare([settings()], CLEAR, lens)
    checksum = goal.digest(plan)
    result = goal.verify(plan, checksum, lens, [])
    assert result["missing"] == ["a"] and result["status"] == "missing_raw_trials"
    assert result["match_score"] is None and not result["validated_release"] and not result["auto_apply"]
    changed = copy.deepcopy(plan)
    changed["settings"][0]["front_lines_mm"][0] -= 1.
    with pytest.raises(ValueError, match="digest"):
        goal.verify(changed, checksum, lens, [])
    with pytest.raises(ValueError, match="undeclared"):
        goal.verify(plan, checksum, lens, [("other", tmp_path)])
    with pytest.raises(ValueError, match="lens"):
        goal.verify(plan, checksum, dict(lens, version=2), [])
    for boot, first in (("a"*64, 100), ("b"*64, 120)):
        folder = tmp_path/boot
        goal.write(folder/"metadata.json", dict(source="pi", run_id="a", boot=boot,
                   clock=goal.log.CLOCK, raw_sha256="b"*64, profile=dict(id="test", optics="test"),
                   events=[dict(sensor_ns=first, saved_ns=180)]))
        with pytest.raises(ValueError, match="before acquisition"):
            goal.verify(plan, checksum, lens, [("a", folder)])
