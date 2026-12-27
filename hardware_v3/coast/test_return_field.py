"""Stock actuator and two-way contacts. No physical camera or device calls."""
import json
import math
import unittest
from unittest.mock import patch

import numpy as np

from hardware_v3.coast import return_field as field


m = field.m


def oracle(ms, car, disks):
    """Old perfect association, for equivalence testing only."""
    point = disks[1]
    if point is not None and 0. < point[0] <= 1100. and 0. < point[1] < 2000.:
        fix = m.obs.Fix(ms, ms + 85, *point)
        return m.choose([fix], ms + 85, 1, 0)
    return None


class Proposals(unittest.TestCase):
    def test_delivery_boundary_freshness_and_lock(self):
        msg = dict(ms=200, side=1, evidence=["a"])
        q = field.Inbox(lambda *_: msg)
        q.expose(50, (0., 0.), [])
        msg["evidence"].append("changed")
        self.assertIsNone(q.at_control(199))
        chosen = q.at_control(200)
        self.assertEqual(chosen["proposal"]["evidence"], ["a"])
        self.assertEqual((chosen["capture_ms"], chosen["ready_ms"], chosen["ms"]), (50, 200, 200))
        msg.update(ms=240, side=-1)
        q.expose(200, (0., 0.), [])
        self.assertIs(q.at_control(240), chosen)
        self.assertEqual(len(q.requests), 2)

    def test_stale_replacement_and_pending_results(self):
        q = field.Inbox(lambda t, *_: dict(ms=t+85, side=-1))
        q.expose(50, (0., 0.), [])
        self.assertIsNone(q.at_control(201))
        q.expose(250, (0., 0.), [])
        q.expose(300, (0., 0.), [])
        self.assertEqual(q.at_control(340)["capture_ms"], 250)
        latest = field.Inbox(lambda t, *_: dict(ms=t+85, side=1))
        for t in (50, 100):
            latest.expose(t, (0., 0.), [])
        self.assertEqual(latest.at_control(190)["capture_ms"], 100)

    def test_invalid_proposals(self):
        for msg in (False, {}, dict(ms=49, side=1), dict(ms=50, side=0),
                    dict(ms=50, side=True), dict(ms=math.inf, side=-1)):
            with self.subTest(msg=msg), self.assertRaisesRegex(ValueError, "sensor proposal"):
                field.Inbox(lambda *_: msg).expose(50, (0., 0.), [])


class Field(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = m.sim.field()
        controls = json.loads((m.ROOT / "station_probe.json").read_bytes())["controls"]
        cls.control = next(item for item in controls if m.ref.key(item) == ("center", "out_top", 1, -1))

    def test_identical_stock_baseline_and_single_frame_actuation(self):
        for arm in m.FACES:
            for phase in field.stock.PHASES:
                for design, sensor in (("hold", None), ("one50", oracle)):
                    with self.subTest(arm=arm, phase=phase, design=design):
                        with patch.object(m.d, "MODE", "stock"), patch.object(m.d, "PHASE", phase), \
                                patch.object(m.track, "HOLD_MS", 160):
                            old, event = m.experiment(self.model, "center", arm, self.control, 1050, design)
                        z = field.run(self.model, self.control, arm, 1050, [], sensor, phase)
                        self.assertEqual({k: z[k] for k in old}, old)
                        self.assertEqual(z["extras"], [])
                        if event is None:
                            self.assertIsNone(z["decision"])
                            self.assertEqual(z["shift_ms"], [])
                        else:
                            decision = z["decision"]
                            self.assertEqual(decision["ms"], event["ms"])
                            self.assertEqual(decision["side"], event["side"])
                            self.assertEqual(decision["capture_ms"], event["frames"][-1]["capture_ms"])
                            self.assertEqual(decision["ready_ms"], decision["capture_ms"] + 85)
                            self.assertEqual(z["shift_ms"], [decision["ms"] + 40*j for j in range(4)])
                            self.assertLessEqual(decision["ms"] - decision["capture_ms"], 150)
                            self.assertEqual((decision["ms"] - z["resume_ms"]) % 40, 0)

    def test_preparation_and_no_leakage(self):
        samples = {}
        def diagnostic(t, car, disks):
            self.assertNotIn(t, samples)
            samples[t] = (car, disks.copy())
            disks[0] = (0., 0.)  # must not mutate MuJoCo, even for a parked disk

        extra = [(1130., 390., 0., 0.)]
        z = field.run(self.model, self.control, "release", 1950, extra, diagnostic)
        self.assertEqual(list(samples), list(range(50, 3001, 50)))
        self.assertEqual(samples[50], samples[100])
        self.assertEqual(samples[100], samples[150])
        for t, (_, disks) in samples.items():
            self.assertEqual(len(disks), 3)
            self.assertIsNotNone(disks[0])
            if t < z["spawn_ms"]:
                self.assertEqual(disks[1:], [None, None])
            else:
                self.assertIsNotNone(disks[1])
                self.assertTrue(np.allclose(disks[2], (1130., 390.)))
        self.assertIsNone(z["decision"])
        self.assertEqual(z["requests"], [])
        self.assertEqual(z["extras"][0]["final_mm"], [1130., 390.])
        no_extras = field.run(self.model, self.control, "release", 1950, [], None)
        for k in ("car_final_mm", "car_at_spawn_mm", "hits_ms", "own", "incoming", "clean"):
            self.assertEqual(z[k], no_extras[k])

    def test_first_impact_on_interfering_disk_is_not_a_vehicle_save(self):
        vx, vy = self.control["start_velocity_m_s"]
        speed = math.hypot(vx, vy)
        x = 1000. + 90.*vx/speed
        y = 1000. + self.control["start_y_offset_mm"] + 90.*vy/speed
        z = field.run(self.model, self.control, "release", 1050, [(x, y, 0., 0.)])
        collision = z["contacts_ms"]["incoming/extra0"][0]
        self.assertGreaterEqual(collision, z["spawn_ms"])
        self.assertEqual(collision, z["hits_ms"]["piece"][0])
        self.assertFalse(z["primary"])
        self.assertFalse(z["clean"])
        self.assertGreater(math.dist((x, y), z["extras"][0]["final_mm"]), 1.)

    def test_extra_disks_give_each_other_momentum(self):
        z = field.run(self.model, self.control, "fixed", 1050,
                      [(1080., 300., -700., 0.), (980., 300., 0., 0.)])
        self.assertGreater(z["contacts_ms"]["extra0/extra1"][0], z["spawn_ms"])
        self.assertLess(z["extras"][1]["final_mm"][0], 980.)
        self.assertEqual(len(z["extras"]), 2)
        self.assertTrue(all(o["status"] == "never_in" for o in z["extras"]))

    def test_custom_drive_retains_the_default_when_equivalent(self):
        history = []
        def nominal(v, target):
            history.append(list(v))
            e = target - v
            v[:] = 0.
            target[:] = 0.
            return self.model.body_mass[1] * e * min(1/.035, 1.8/max(np.linalg.norm(e), 1.e-8))
        args = (self.model, self.control, "release", 1050, [], oracle)
        a = field.run(*args)
        b = field.run(*args, drive_force=nominal)
        self.assertEqual(a, b)
        self.assertEqual(len(history), (3000 - 150)//5)
        for invalid in ((0.,), (0., math.nan), (0., 0., 0.)):
            with self.assertRaisesRegex(ValueError, "field force"):
                field.run(*args, drive_force=lambda *_: invalid)

    def test_invalid_placement_and_phase(self):
        args = (self.model, self.control, "fixed", 1050)
        overlap = (1000., 1000. + self.control["start_y_offset_mm"], 0., 0.)
        for extra in ([overlap], [(200., -80., 0., 0.)], [(850., 800., math.nan, 0.)],
                      [(100., 100., 0., 0.)] * 31, [(100., 100., 0.)]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                field.run(*args, extra)
        with self.assertRaises(ValueError):
            field.run(*args, [], phase=0)


if __name__ == "__main__":
    unittest.main()
