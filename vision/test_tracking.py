"""Regression checks for temporary IDs, rejected glyphs, visibility and map expiry."""

import unittest
from vision.tracking import PieceMap


def piece(i, x, y, team="red", kind="king"):
    return dict(id=i, x=x, y=y, team=team, kind=kind)


def frame(*pieces):
    return dict(
        units="mm",
        frame="field",
        visible_polygon_mm=[[0, 0], [300, 0], [300, 300], [0, 300]],
        pieces=list(pieces),
    )


class TrackingChecks(unittest.TestCase):
    def test_shuffled_ids_and_rejected_character(self):
        m = PieceMap(gate_mm=90)
        m.update(frame(piece(777, 100, 100), piece(888, 170, 100, "white", "rook")), 0.0)
        rows = m.update(
            frame(piece(777, 167, 101, "white", "rook"), piece(888, 105, 99, "red", "unknown")), 0.2
        )["pieces"]
        self.assertEqual(
            [(p["id"], p["team"], p["kind"]) for p in rows],
            [(1, "red", "king"), (2, "white", "rook")],
        )
        self.assertEqual(m.visible_ids, {1, 2})
        self.assertEqual(rows[0]["x"], 105)
        self.assertEqual(rows[0]["last_seen"], 0.2)

    def test_conflicting_neighbours_do_not_donate_an_unknown_glyph(self):
        m = PieceMap(gate_mm=75, ambiguity_mm=10)
        m.update(frame(piece(0, 90, 90), piece(1, 160, 90, kind="pawn")), 0)
        observed = [
            p
            for p in m.update(frame(piece(1, 124, 90, kind="unknown")), 0.2)["pieces"]
            if p["observed"]
        ]
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0]["kind"], "unknown")
        self.assertIsNone(observed[0]["value"])

    def test_out_of_view_ttl_and_negative_evidence(self):
        m = PieceMap(ttl_s=1.0, miss_limit=2)
        m.update(frame(piece(7, 100, 100), piece(8, 20, 100)), 0.0)
        first = m.update(frame(), 0.2)["pieces"]
        self.assertEqual([p["misses"] for p in first], [1, 0])
        rows = m.update(frame(), 0.4)["pieces"]
        self.assertEqual([p["x"] for p in rows], [20])
        self.assertEqual(rows[0]["age_s"], 0.4)
        self.assertEqual(m.snapshot(1.01)["pieces"], [])

    def test_occlusion_predicate_and_new_round(self):
        m = PieceMap(ttl_s=3.0, miss_limit=1)
        m.update(frame(piece(1, 100, 100)), 0.0)
        self.assertEqual(len(m.update(frame(), 0.1, visible=lambda x, y: False)["pieces"]), 1)
        self.assertEqual(m.update(frame(), 0.2, visible=lambda x, y: True)["pieces"], [])
        m.clear()
        self.assertEqual(m.update(frame(piece(100, 100, 100)), 0.0)["pieces"][0]["id"], 1)
        with self.assertRaisesRegex(ValueError, "increasing"):
            m.update(frame(), 0.0)

    def test_detector_through_two_frames_to_planner(self):
        from pathlib import Path
        from vision.detect import Detector, read_json, read_image
        from strategy import rank_sweeps

        example = Path(__file__).resolve().parent / "example"
        detector = Detector(read_json(example / "calibration.json"))
        image = read_image(example / "camera.png")
        m = PieceMap()
        m.update(detector.detect(image), 0.0)
        result = m.update(detector.detect(image), 0.2)
        plans = rank_sweeps(result["pieces"], "red", (850, 1650))
        self.assertEqual(len(result["pieces"]), 32)
        self.assertTrue(plans[0]["piece_ids"])
        self.assertTrue(set(plans[0]["piece_ids"]) <= m.visible_ids)


if __name__ == "__main__":
    unittest.main()
