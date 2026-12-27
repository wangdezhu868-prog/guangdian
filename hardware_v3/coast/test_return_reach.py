"""Check the optimistic geometry, independent of any motor interface."""
import json
import math
import unittest

from hardware_v3.coast import return_reach as reach


class Geometry(unittest.TestCase):
    def test_discrete_acceleration_and_initial_velocity(self):
        self.assertAlmostEqual(reach.expand(1), .045)
        self.assertAlmostEqual(reach.expand(30), 20.925)
        # A stationary target 0.1 mm beyond tangency cannot be reached
        # from rest in step one. A 20 mm/s initial velocity changes this.
        r = (0., 180.6)
        self.assertEqual(reach.envelope(r, r, (0., 0.), 1), (True, False))
        self.assertEqual(reach.envelope(r, r, (0., 20.), 1), (True, True))
        self.assertEqual(reach.envelope(r, r, (0., -20.), 1), (True, False))

    def test_rounded_corner_and_fast_segment(self):
        # A padded axis-aligned square would incorrectly include this corner.
        point = (178., 178.)
        self.assertGreater(reach.plate_gap(point), 3.25)
        self.assertEqual(reach.envelope(point, point, (0., 0.), 1), (False, False))
        tangent = (147. + 33.5 / math.sqrt(2),) * 2
        self.assertAlmostEqual(reach.plate_gap(tangent), 0.)
        self.assertEqual(reach.envelope((-200., 0.), (200., 0.), (0., 0.), 1), (True, True))

    def test_envelope_contains_reachable_acceleration_at_every_step(self):
        # Independent recurrence at full magnitude in a legal axial direction.
        y, v = 0., .02
        for i in range(1, 51):
            v += .005 * 1.8
            y += v * 5
            a = (0., 180.5 + y)
            self.assertEqual(reach.envelope(a, a, (0., 20.), i), (True, True))

    def test_unmodelled_contact_prevents_exclusion(self):
        target = [(640., 1250.), (640., 1250.)]
        car = (640., 1000.)
        own = [(300., 1000.)] * 2
        result = reach.inspect_path(target, own, car, (0., 0.))
        self.assertEqual(result["verdict"], "speed_excludes")
        result = reach.inspect_path(target, [car, car], car, (0., 0.))
        self.assertEqual(result["verdict"], "other_contact_possible")
        self.assertEqual(result["other_first_interval_ms"], 0)
        result = reach.inspect_path(target, target, car, (0., 0.))
        self.assertEqual(result["verdict"], "other_contact_possible")

    def test_reflection_and_surviving_envelope(self):
        for sign in (-1, 1):
            for gap, expected in ((1., "acceleration_excludes"), (.01, "not_excluded")):
                target = [(640., 1000. + sign * (180.5 + gap))] * 2
                result = reach.inspect_path(target, [(300., 1000.)] * 2, (640., 1000.), (0., 0.))
                self.assertEqual(result["verdict"], expected)
                self.assertEqual(result["speed_first_interval_ms"], 0)

    def test_full_tick_only(self):
        r = dict(cutoff_ms=1050, release=dict(ticks_ms=dict(two=[900])))
        self.assertTrue(reach.full(r, "release"))
        r["cutoff_ms"] = 1045
        self.assertFalse(reach.full(r, "release"))
        r["release"]["ticks_ms"]["two"] = []
        self.assertFalse(reach.full(r, "release"))

    def test_reject_impossible_state(self):
        with self.assertRaises(ValueError):
            reach.envelope((0., 0.), (0., 0.), (0., 651.), 1)
        with self.assertRaises(ValueError):
            reach.expand(-1)
        with self.assertRaises(ValueError):
            reach.inspect_path([], [], (640., 1000.), (0., 0.))


class Archived(unittest.TestCase):
    def test_free_lane_matches_all_controls_and_rejects_changed_shift(self):
        controls = json.loads((reach.clock.ROOT / "station_probe.json").read_bytes())["controls"]
        for z in controls:
            trajectory = reach.incoming(z)
            self.assertEqual(trajectory[0], (1000., 1000. + z["start_y_offset_mm"]))
            self.assertGreater(trajectory[z["gate_step"] - 1][0], 400.)
            self.assertLessEqual(trajectory[z["gate_step"]][0], 400.)
            self.assertLess(trajectory[-1][0], 366.5)
            self.assertEqual((len(trajectory) - 1) * 5, z["sampled_in_ms"])
        with self.assertRaisesRegex(ValueError, "lane shift"):
            reach.incoming(dict(controls[0], start_y_offset_mm=0))
        with self.assertRaisesRegex(ValueError, "path disagreement"):
            reach.incoming(dict(controls[0], gate_step=1))

    def test_no_overwrite(self):
        with self.assertRaises(FileExistsError):
            reach.run(True, reach.clock.OUT)

    def test_zero_wait_replay_and_identity_of_additional_opportunities(self):
        report = reach.study()
        if reach.OUT.exists():
            self.assertEqual(report, json.loads(reach.OUT.read_bytes()))
        rows = report["rows"]
        self.assertEqual(len(rows), 32)
        self.assertEqual(len({(reach.key(z), z["due_ms"], z["arm"]) for z in rows}), len(rows))
        for name, count in (("release", 18), ("fixed", 14)):
            totals = report["summaries"][name]["all"]
            self.assertEqual(totals["total"], count)
            self.assertEqual(totals["archived_clean"], 0)
            self.assertEqual(totals["excluded"] + totals["unresolved"], count)
        extra = [z for z in rows if z["extra_over_fixed"]]
        self.assertEqual(len(extra), 4)
        for z in extra:
            self.assertEqual((z["arm"], z["due_ms"], z["dispatch_ms"]), ("release", 1050, 900))
            self.assertTrue(z["lane"].startswith("out_"))
        for z in rows:
            self.assertGreaterEqual(z["dispatch_ms"] - z["spawn_ms"], 250)
            self.assertGreaterEqual(z["cutoff_ms"] - z["dispatch_ms"], 150)
            self.assertGreaterEqual(z["sampled_whole_ms"], z["due_ms"])
            self.assertGreater(z["gap_at_cut_mm"], 0.)
            if z["verdict"].endswith("_excludes"):
                self.assertIsNone(z["both_first_interval_ms"])
                self.assertIsNone(z["other_first_interval_ms"])
                self.assertFalse(z["frozen_plate_touch"])


if __name__ == "__main__":
    unittest.main()
