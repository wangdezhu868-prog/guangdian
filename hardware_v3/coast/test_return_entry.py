"""Earlier arrival is an upstream physical change only, never a policy input."""
from copy import deepcopy
import json
import math
import unittest

from hardware_v3.coast import return_entry as re


field = re.field


class Entry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = re.sim.field()
        cls.original = json.loads((field.m.ROOT / "station_probe.json").read_bytes())["controls"]
        cls.held = json.loads(field.stock.duration.OUT.read_bytes())["held_controls"]
        cls.control = next(r for r in cls.original if field.m.ref.key(r) == ("center", "out_top", 1, -1))

    def test_original_unchanged_and_not_aliased(self):
        z = re.entry(self.control, 0)
        old = deepcopy(self.control)
        self.assertEqual(z, old)
        z["start_velocity_m_s"][0] = 0.
        self.assertEqual(self.control, old)
        shifted = re.entry(self.control, 150)
        with self.assertRaisesRegex(ValueError, "original scoring"):
            re.entry(shifted, 50)

    def test_forward_step_matches_both_saved_control_sets(self):
        # Independent forward iteration, not another closed form.
        for control in self.original + self.held:
            for early in re.EARLY:
                z = re.entry(control, early)
                decay = field.c.CASES[z["case"]][0] * 9.81 * .005
                vx, vy = z["start_velocity_m_s"]
                x, y = z.get("start_x_mm", 1000.), z["start_y_offset_mm"]
                for _ in range(early // 5):
                    v = math.hypot(vx, vy)
                    vx, vy = vx - decay * vx / v, vy - decay * vy / v
                    x, y = x + 5 * vx, y + 5 * vy
                self.assertAlmostEqual(x, 1000., places=7)
                self.assertAlmostEqual(y, control["start_y_offset_mm"], places=7)
                self.assertLess(math.dist((vx, vy), control["start_velocity_m_s"]), 1.e-10)
                for due in field.sw.probe.DUE:
                    old_spawn = due - control["gate_step"] * 5
                    new_spawn = due - z["gate_step"] * 5
                    self.assertEqual(old_spawn - new_spawn, early)
                    self.assertEqual(old_spawn + control["sampled_in_ms"], new_spawn + z["sampled_in_ms"])

    def test_mujoco_verified_free_path(self):
        for case in field.c.CASES:
            control = next(r for r in self.held if r["case"] == case and r["lane"] == "in_top")
            for early in re.EARLY:
                report = re.verify(self.model, control, early)
                self.assertEqual(report["gate_step"], control["gate_step"] + early // 5)
                self.assertEqual(report["sampled_in_ms"], control["sampled_in_ms"] + early)
                self.assertLess(report["position_error_mm"], 1.e-6)
                self.assertLess(report["velocity_error_m_s"], 1.e-9)
                self.assertLessEqual(report["final_error_mm"], .0001)

    def test_green_light_and_same_observation_after_old_entry(self):
        for arm in field.m.FACES:
            def trial(early, keyword=False):
                samples = {}
                z = re.entry(self.control, early)
                kw = {"start_x_mm": z.pop("start_x_mm")} if keyword else {}
                def sensor(ms, car, disks):
                    samples[ms] = (car, disks)
                result = field.run(self.model, z, arm, 1050, [], sensor, **kw)
                return result, samples

            original, before = trial(0)
            changed, after = trial(150)
            self.assertEqual(changed["spawn_ms"], original["spawn_ms"] - 150)
            self.assertEqual(changed["resume_ms"], original["resume_ms"])
            self.assertIsNone(changed["decision"])
            self.assertFalse(changed["requests"])
            self.assertEqual(set(before), set(after))
            for t in after:
                self.assertEqual(after[t][1][1] is None, t < changed["spawn_ms"])
                if t < original["spawn_ms"]:
                    self.assertEqual(before[t][0], after[t][0])
                    self.assertIsNone(before[t][1][1])
            shared = next(t for t in before if t >= original["spawn_ms"])
            self.assertLess(math.dist(before[shared][1][1], after[shared][1][1]), 1.e-6)
            self.assertEqual((changed, after), trial(150, keyword=True))

    def test_reject_overlap_and_out_of_bounds(self):
        z = re.entry(self.control, 150)
        overlap = (z["start_x_mm"], 1000. + z["start_y_offset_mm"], 0., 0.)
        with self.assertRaisesRegex(ValueError, "overlap"):
            field.run(self.model, z, "fixed", 1050, [overlap])
        parked = dict(self.control, start_y_offset_mm=-550.)
        with self.assertRaisesRegex(ValueError, "overlap"):
            # Dormant disc2 has x=1820 and y=450 in short_play.setup.
            field.run(self.model, parked, "fixed", 1050, [], start_x_mm=1820.)
        with self.assertRaisesRegex(ValueError, "entry X"):
            field.run(self.model, self.control, "fixed", 1050, [], start_x_mm=3001.)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            field.run(self.model, z, "fixed", 1050, [], start_x_mm=1100.)

    def test_bad_clock_and_control_drift(self):
        for early in (-50, 5, 200, True, 50.):
            with self.assertRaises(ValueError):
                re.entry(self.control, early)
        with self.assertRaises(ValueError):
            re.entry(dict(self.control, start_velocity_m_s=[1., 0.]), 50)
        with self.assertRaises(ValueError):
            re.entry(dict(self.control, start_y_offset_mm=1200.), 50)
        with self.assertRaisesRegex(ValueError, "scoring time"):
            re.verify(self.model, dict(self.control, gate_step=self.control["gate_step"] + 1), 50)
        with self.assertRaisesRegex(ValueError, "terminal result"):
            re.verify(self.model, dict(self.control, final_mm=[320., 1000.]), 100)


if __name__ == "__main__":
    unittest.main()
