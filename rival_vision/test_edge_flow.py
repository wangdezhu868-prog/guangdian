"""Small CPU fixtures for the independent optical-flow baseline."""
import json

import numpy as np
import pytest

from . import edge_flow as f


def patch(x=60, y=70):
    """Translate one fixed textured surface, allowing it to leave the right edge."""
    image = np.zeros((192, 320, 3), np.uint8)
    tile = np.random.default_rng(271).integers(0, 256, size=(48, 64, 1), dtype=np.uint8)
    right = min(x + 64, 320)
    image[y:y + 48, x:right] = tile[:, :right - x]
    return image, [x, y, right, y + 48]


def test_requires_detector_and_reports_only_adjacent_motion():
    flow = f.Flow()
    first, box = patch()
    assert flow.step(first, 0) is None
    assert flow.step(first, 50, box) is None
    second, _ = patch(64, 68)
    result = flow.step(second, 100)
    assert set(result) == {"dx_px", "dy_px", "count", "dt_ms"}
    assert result["dt_ms"] == 50 and result["count"] >= 3
    assert [result["dx_px"], result["dy_px"]] == pytest.approx([4, -2], abs=.35)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    third, box = patch(62, 71)
    result = flow.step(third, 200, box)
    assert result["dt_ms"] == 100
    assert [result["dx_px"], result["dy_px"]] == pytest.approx([-2, 3], abs=.35)
    flow.reset()
    assert flow.step(third, 0) is None


def test_partial_exit_and_detector_disagreement():
    flow = f.Flow()
    im, box = patch(255)
    assert flow.step(im, 0, box) is None
    cropped, _ = patch(259)
    estimate = flow.step(cropped, 50)
    assert estimate["dx_px"] == pytest.approx(4, abs=.4)
    # Fresh evidence selects a different patch. No jump is returned as motion.
    left, new = patch()
    assert flow.step(left + cropped, 100, new) is None
    assert flow.step(left + cropped, 150)["dx_px"] == pytest.approx(0, abs=.1)


def test_textureless_loss_and_background_do_not_reseed():
    flow = f.Flow()
    im, box = patch()
    assert flow.step(im, 0, [160, 40, 210, 130]) is None
    assert flow.step(im, 50) is None
    assert flow.step(im, 100, box) is None
    assert flow.step(np.zeros_like(im), 150) is None
    assert flow.step(im, 200) is None


def test_age_is_measured_from_detector_and_discontinuities_clear_points():
    flow = f.Flow()
    im, box = patch()
    assert flow.step(im, 0, box) is None
    for t in (150, 300):
        assert flow.step(im, t)["dt_ms"] == 150
    assert flow.step(im, 450) is None
    assert flow.step(im, 500, box) is None
    assert flow.step(im, 651, box) is None
    assert flow.step(im, 701) is not None
    assert flow.step(im, 701, box) is None
    assert flow.step(im, 680, box) is None
    assert flow.step(im, 751) is None
    assert flow.step(im, 801, box) is None
    assert flow.step(im, 850) is not None


def test_forward_backward_and_consensus_reject_unreliable_points(monkeypatch):
    p = np.float32([[50., y] for y in range(40, 120, 10)])
    q = p + np.float32([2, -1])
    q[2, 0] += 17  # mutually consistent, but moves differently
    q[0, 0] = np.nan
    ok = np.ones((len(p), 1), np.uint8)
    ok[1] = 0
    back = p[2:].copy()
    back[1, 0] += 1.  # one pixel fails the strict reverse check
    backward_ok = np.ones((len(back), 1), np.uint8)
    backward_ok[2] = 0
    calls = iter(((q, ok, None), (back, backward_ok, None)))
    monkeypatch.setattr(f.cv2, "calcOpticalFlowPyrLK", lambda *a, **kw: next(calls))
    points, delta = f._match(None, None, p, None)
    np.testing.assert_array_equal(points, q[5:])
    np.testing.assert_array_equal(delta, [2, -1])


def test_malformed_input_cannot_bridge_two_good_frames():
    im, box = patch()
    flow = f.Flow()
    flow.step(im, 0, box)
    with pytest.raises(ValueError):
        flow.step(im, 50, [15, 8, 4, 40])
    assert flow.step(im, 100) is None
    with pytest.raises(ValueError):
        flow.step(im, float("nan"), box)
    with pytest.raises(ValueError):
        flow.step(im[:, :-1], 150)
