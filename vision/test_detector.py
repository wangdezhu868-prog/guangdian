"""Checks that catch frame swaps, invalid calibration reuse and loss of unknown pieces."""

import unittest
from pathlib import Path

import numpy as np

from detect import Calibration, Detector, read_image, read_json

EXAMPLE = Path(__file__).resolve().parent / "example"


class FrameChecks(unittest.TestCase):
    def test_vehicle_pose_transform(self):
        cfg = dict(
            frame="robot",
            image_size_px=[100, 100],
            pixels_per_mm=1,
            image_points=[[0, 0], [99, 0], [99, 99], [0, 99]],
            plane_points_mm=[[200, -100], [400, -100], [400, 100], [200, 100]],
        )
        cal = Calibration(cfg)
        np.testing.assert_allclose(cal.to_field([0, 0], [1000, 500, 90]), [1100, 700])
        np.testing.assert_allclose(cal.to_field([100, 100], [1000, 500, 0]), [1300, 500])
        np.testing.assert_allclose(
            cal.to_field([100, 100], [1000, 500, 180]), [700, 500], atol=1e-5
        )
        detector = Detector(cfg)
        with self.assertRaisesRegex(ValueError, "current pose"):
            detector.detect(np.zeros((100, 100, 3), np.uint8))

    def test_different_input_size(self):
        cal = Calibration(read_json(EXAMPLE / "calibration.json"))
        with self.assertRaisesRegex(ValueError, "Image size"):
            cal.rectify(np.zeros((100, 100, 3), np.uint8))

    def test_bundled_camera_frame(self):
        detector = Detector(read_json(EXAMPLE / "calibration.json"))
        result = detector.detect(read_image(EXAMPLE / "camera.png"))
        self.assertEqual(result["units"], "mm")
        self.assertEqual(result["frame"], "field")
        self.assertEqual(len(result["visible_polygon_mm"]), 4)
        pred = result["pieces"]
        truth = read_json(EXAMPLE / "truth.json")["pieces"]
        self.assertEqual(len(pred), 32)
        used = set()
        for p in pred:
            d = [np.hypot(q["x"] - p["x"], q["y"] - p["y"]) for q in truth]
            i = int(np.argmin(d))
            self.assertNotIn(i, used)
            used.add(i)
            self.assertLess(d[i], 8)
            self.assertEqual(p["team"], truth[i]["team"])
            if p["kind"] == "unknown":
                self.assertIsNone(p["value"])
                self.assertEqual(p["confidence"], 0)
        self.assertGreaterEqual(sum(p["kind"] != "unknown" for p in pred), 23)


if __name__ == "__main__":
    unittest.main()
