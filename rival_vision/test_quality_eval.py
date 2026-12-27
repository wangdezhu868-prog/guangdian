"""Single-frame evaluation checks without detector weights, cameras or accelerators."""
from types import SimpleNamespace

import numpy as np
import pytest

from . import quality_data, quality_eval as q
from .scenes import intrinsics, project


def test_counts_boundaries_and_empty_images():
    rows = [q.Reading("full", True, 75., .5), q.Reading("full", True, 150., 1.),
            q.Reading("full", False, None, 1.), q.Reading("clipped", True, 10., 2.),
            q.Reading("clipped", True, 160., 2.), q.Reading("empty", True, None, 3.)]
    out = q.summary(rows)
    assert (out["n"], out["called"], out["admissible"], out["in_frame_called"]) == (6, 5, 3, 2)
    assert out["good75"] == 1 and out["good150"] == 2
    assert out["precision"] == 2/5 and out["recall"] == 2/3 and out["empty_fp"] == 1
    assert out["clipped_called"] == 2 and out["clipped_good150"] == 1
    assert out["clipped_error_mm"]["p50"] == 85. and out["error_mm"]["p50"] == 112.5
    assert q.summary(rows[-1:])["error_mm"] is None
    missed = [q.Reading(r.kind, False, None, 1.) for r in rows]
    delta = q.changes(rows, missed)
    assert delta["good150"] == {"gained": 0, "lost": 2}
    assert delta["empty_fp"] == {"gained": 0, "lost": 1}
    with pytest.raises(ValueError, match="unpaired"):
        q.changes(rows, rows[::-1])


def test_projection_uses_ground_and_ignores_empty_coordinates():
    tag = np.zeros(15)
    tag[7:13] = (1., 650., -80., 32., 235., 1.02)
    uv = project(np.array([650., -80., 0.]), intrinsics(*tag[10:13]))
    detector = SimpleNamespace(detect=lambda *args: [dict(contact_uv=uv)])
    hit = q.measure(detector, None, tag, 0.)
    assert hit.kind == "clipped" and hit.error_mm < 1.e-6
    tag[7] = 0.
    empty = q.measure(detector, None, tag, 0.)
    assert empty.kind == "empty" and empty.called and empty.error_mm is None


def test_streamed_nearhold_is_paired_and_warmup_excluded(monkeypatch):
    seeds, calls = [], []

    def sample(seed):
        seeds.append(seed)
        tag = np.zeros(15, np.float32)
        tag[14] = seed
        return np.full((q.H, q.W, 3), seed % 256, np.uint8), tag

    def actor(name):
        def detect(im, camera, t):
            calls.append((name, int(im[0, 0, 0])))
            return []
        return SimpleNamespace(detect=detect)

    monkeypatch.setattr(quality_data, "sample", sample)
    monkeypatch.setattr(q, "NEAR", range(8120000, 8120002))
    monkeypatch.setitem(q.SIZES, "nearhold", 2)
    result = q.compare("nearhold", {name: actor(name) for name in q.ARMS}, lambda: None)
    assert seeds == [8120000, 8120001]
    assert calls[-4:] == [(name, seed % 256) for seed, order in zip(seeds, (q.ARMS, q.ARMS[::-1]))
                          for name in order]
    assert all(r["n"] == r["empty_n"] == 2 for r in result["arms"].values())
    assert len(result["input"]["sha256"]) == 64


def test_existing_report_is_protected_before_loading_models(tmp_path):
    report = tmp_path / "frames.json"
    report.write_text("old", encoding="utf8")
    with pytest.raises(FileExistsError):
        q.run(tmp_path / "model")
    assert report.read_text(encoding="utf8") == "old"
