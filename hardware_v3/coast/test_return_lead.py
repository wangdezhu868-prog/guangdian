"""Boundary and archive checks for the two-frame timing counterfactual."""
import json
import unittest

from hardware_v3.coast import return_lead as lead


class Clocks(unittest.TestCase):
    def test_two_fresh_frames_required(self):
        cfg = lead.SCENARIOS["base"]
        self.assertEqual(lead.frame_pair(885, 650, cfg), [650, 800])
        self.assertIsNone(lead.frame_pair(884, 650, cfg))
        self.assertIsNone(lead.frame_pair(900, 655, cfg))
        self.assertIsNone(lead.frame_pair(150, 0, cfg))

    def test_timing_and_loop_phase_are_distinct(self):
        spans = [[480, 2000]]
        def first(name):
            return next(lead.dispatches(spans, 625, 150, 1050, lead.SCENARIOS[name]))
        self.assertEqual(first("base"), (900, [650, 800]))
        self.assertEqual(first("loop40"), (910, [650, 800]))
        self.assertEqual(first("camera50"), (900, [750, 800]))
        self.assertEqual(first("camera50_loop40"), (790, [650, 700]))
        self.assertEqual(first("camera50_lag25"), (750, [650, 700]))
        self.assertEqual(first("camera50_lag25_loop40"), (750, [650, 700]))

    def test_permission_dwell_delivery_and_contact_are_separate(self):
        cfg = lead.SCENARIOS["base"]
        def times(spans, deadline=905):
            return list(lead.dispatches(spans, 625, 600, deadline, cfg))
        self.assertEqual(times([[700, 900]]), [(900, [650, 800])])
        self.assertFalse(times([[705, 900]]))
        self.assertFalse(times([[700, 895]]))
        self.assertFalse(times([[700, 900]], 900))
        self.assertFalse(times([[700, 800], [810, 1000]]))

    def test_disjoint_windows_and_negative_slack(self):
        self.assertEqual(lead.windows([900, 905, 910, 925, 940, 945]),
                         [[900, 910], [925, 925], [940, 945]])
        self.assertEqual(lead.windows([]), [])
        spans = [[150, 720], [750, 900]]
        self.assertEqual(lead.allowance([705, 710], spans, 625, 150), -65)
        self.assertEqual(lead.allowance([705, 710], spans, 625, 50), 35)
        # The later window has restarted its 100 ms dwell.
        self.assertEqual(lead.allowance([710, 865], spans, 625, 50), 35)
        self.assertIsNone(lead.allowance([], spans, 625, 50))

    def test_no_future_dependent_first_choice(self):
        spans = [[150, 900]]
        status = {750: "speed_excludes", 900: "not_excluded"}
        cfg = lead.SCENARIOS["camera50_lag25"]
        report = lead.clock_result(spans, 625, 150, 1050, cfg, status)
        self.assertEqual(report["first_dispatch_ms"], 750)
        self.assertEqual(report["first_verdict"], "speed_excludes")
        self.assertEqual(report["not_excluded_ms"], [900])
        status[900] = "other_contact_possible"
        report = lead.clock_result(spans, 625, 150, 1050, cfg, status)
        self.assertEqual(report["first_dispatch_ms"], 750)
        self.assertEqual(report["not_excluded_ms"], [])
        self.assertEqual(report["other_contact_ms"], [900])

    def test_failed_condition(self):
        with self.assertRaisesRegex(ValueError, "unsupported clock"):
            list(lead.dispatches([[0, 1000]], 0, 0, 900, (40, 55, 150)))
        with self.assertRaises(FileExistsError):
            lead.run(True, lead.reach.OUT)


class Recorded(unittest.TestCase):
    def test_replay_with_independent_capture_and_delivery_enumeration(self):
        result = lead.study()
        if lead.OUT.exists():
            self.assertEqual(json.loads(lead.OUT.read_bytes()), result)
        wait = json.loads((lead.c.ROOT / "station_wait.json").read_bytes())
        rows = {(lead.reach.key(z), z["due_ms"]): z for z in wait["rows"]}
        self.assertEqual(len(result["rows"]), 32)
        for arm, expected in (("release", 18), ("fixed", 14)):
            group = result["summaries"][arm]["all"]
            self.assertEqual(group["n"], expected)
            self.assertEqual(group["clocks"]["base"]["with_pair"], expected)
            self.assertEqual(group["clocks"]["base"]["first_not_excluded"], 0)
        self.assertEqual(result["summaries"]["extra_over_fixed"]["n"], 4)
        for r in result["rows"]:
            row = rows[lead.reach.key(r), r["due_ms"]]
            orig = lead.reach.arm_data(row, r["arm"])
            ready = {t for a, b in orig["usable_spans_ms"] for t in range(a, b + 1, 5)}
            survivors = {t for a, b in r["not_excluded_windows_ms"] for t in range(a, b + 1, 5)}
            latest = max(survivors, default=None)
            self.assertEqual(r["latest_not_excluded_ms"], latest)
            self.assertNotIn(r["dispatch_ms"], survivors)
            if r["extra_over_fixed"]:
                self.assertTrue(r["lane"].startswith("out_"))
                self.assertEqual(r["due_ms"], 1050)
            if latest is not None:
                self.assertEqual(r["lead_vs_dispatch_ms"], r["dispatch_ms"] - latest)
                self.assertEqual(r["lead_to_due_ms"], r["due_ms"] - latest)
                self.assertGreaterEqual(latest, r["spawn_ms"])
            for mode, (period, lag, dt) in lead.SCENARIOS.items():
                start = 150 if dt == 150 else orig["resume_ms"]
                possible = []
                for t in range(start, r["cutoff_ms"], dt):
                    frames = [f for f in range(50, t + 1, period)
                              if f >= r["spawn_ms"] and f + lag <= t]
                    if len(frames) < 2:
                        continue
                    if all(k in ready for k in range(frames[-1] - 100, t + 1, 5)):
                        possible.append((t, frames[-2:]))
                expected = possible[0] if possible else (None, None)
                z = r["clocks"][mode]
                self.assertEqual((z["first_dispatch_ms"], z["first_exposures_ms"]), expected)
                self.assertEqual(z["not_excluded_ms"], [t for t, _ in possible if t in survivors])
                if z["not_excluded_ms"]:
                    self.assertGreaterEqual(r["ideal_phase_slack_ms"][str(period)], lag)


if __name__ == "__main__":
    unittest.main()
