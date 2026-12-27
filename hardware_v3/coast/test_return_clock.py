"""Standard-library tests on inclusive samples, recorded contacts and replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hardware_v3.coast import return_clock as rc


def load(which):
    return json.loads((rc.ROOT / (which + ".json")).read_bytes())


class Windows(unittest.TestCase):
    def test_endpoints_and_previous_exposure(self):
        # At t=450 the two latest exposures are 200 and 350. A target
        # appearing at 205 can support a single-frame check only.
        spans = [[250, 450]]
        self.assertEqual(rc.opportunities(spans, 200, 455, "two"), [450])
        self.assertEqual(rc.opportunities(spans, 205, 455, "two"), [])
        self.assertEqual(rc.opportunities(spans, 350, 455, "one"), [450])
        self.assertEqual(rc.opportunities(spans, 355, 455, "one"), [])
        self.assertEqual(rc.opportunities(spans, 200, 450, "one"), [])
        self.assertEqual(rc.opportunities([[255, 450]], 200, 455, "one"), [])
        self.assertEqual(rc.opportunities([[255, 450]], 200, 455, "pose"), [450])

    def test_gap_after_capture_drops_a_previously_confirmed_tick(self):
        spans = [[240, 395], [405, 750]]
        self.assertEqual(rc.opportunities(spans, 195, 755, "two"), [750])
        self.assertEqual(rc.opportunities(spans, 195, 755, "pose"), [600, 750])
        self.assertEqual(rc.opportunities([[150, 700]], 600, 650, "pose"), [300, 450, 600])
        self.assertEqual(rc.opportunities([[150, 700]], 600, 650, "one"), [])

    def test_cutoff_and_one_whole_period(self):
        z = {"hits_ms": {"plate": [700], "wall": [610], "piece": [615]}}
        self.assertEqual(rc.deadline(z, 900), 610)
        self.assertEqual(rc.deadline(z, 600), 600)
        a = dict(clean=False, ticks_ms={"one": [450]})
        b = dict(clean=True, ticks_ms={"one": []})
        rows = [dict(fixed=a, release=b, cutoff_ms=cut) for cut in (595, 600)]
        t = rc.compare(rows, "one")
        self.assertEqual(t["fixed"]["partial"], 1)
        self.assertEqual(t["fixed"]["full"], 1)
        self.assertEqual(t["release"]["clean_without_tick"], 2)
        self.assertEqual(t["full_pairs"]["lost"], 1)
        self.assertIsNone(t["median_first_tick_saved_ms"])

    def test_invalid_inputs(self):
        for args in ((100, 501, "two"), (200, 150, "pose"), (100, 400, "extra")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                rc.opportunities([], *args)


class Archive(unittest.TestCase):
    def setUp(self):
        self.data = load("station_wait")
        self.probe = load("station_probe")

    def test_grid_and_archive_summaries(self):
        rc.validate(self.data, self.probe)
        result = rc.analyze(self.data)
        self.assertEqual(len(result["summaries"]), 6)
        for w, total in zip(rc.WAITS, (56, 56, 54, 52, 52, 48), strict=True):
            group = result["summaries"][str(w)]
            self.assertEqual(group["all"]["interceptions"]["fixed"], 54)
            self.assertEqual(group["all"]["interceptions"]["release"], total)
            self.assertEqual(group["all"]["n"], 96)
            self.assertEqual(sum(z["n"] for z in group["strata"].values()), 96)
            for mode in rc.CLOCKS:
                stats = group["all"]["clocks"][mode]
                for side in ("fixed", "release"):
                    arm = stats[side]
                    self.assertEqual(arm["none"] + arm["partial"] + arm["full"], 96)
                    self.assertEqual(arm["missed_with_full"] + arm["clean_with_full"], arm["full"])
                pairs = stats["full_pairs"]
                self.assertEqual(pairs["net"], pairs["gained"] - pairs["lost"])
                change = group["vs_zero"][mode]
                self.assertEqual(change["zero_full"] - change["wait_full"],
                                 change["lost_full"] - change["gained_full"])
                if not w:
                    self.assertEqual(change["net_ticks_lost"], 0)
                    self.assertEqual(change["lost_full"] + change["gained_full"], 0)

    def test_all_ticks_by_independent_five_ms_samples(self):
        # Materialize only one arm of each pair. A sample at a hit cannot
        # participate in a decision, even if it coincides with a policy tick.
        for row in self.data["rows"]:
            cuts = []
            for wait in rc.WAITS:
                sample = rc.paired_row(row, wait)
                cuts.append(sample["all_waits_cutoff_ms"])
                arms = (row["fixed"], row["release"][str(wait)])
                deadline = min([row["due_ms"]] + [t for z in arms
                               for values in z["hits_ms"].values() for t in values])
                self.assertEqual(sample["cutoff_ms"], deadline)
                for name, z in zip(("fixed", "release"), arms, strict=True):
                    good = {t for a, b in z["physical_spans_ms"] for t in range(a, b + 1, 5)
                            if t >= z["resume_ms"]}
                    expected = {mode: [] for mode in rc.CLOCKS}
                    frames = []
                    for t in range(150, deadline, 150):
                        if t - 100 >= z["spawn_ms"]:
                            frames.append(t - 100)
                        if all(i in good for i in range(t - 100, t + 1, 5)):
                            expected["pose"].append(t)
                        if frames and all(i in good for i in range(frames[-1] - 100, t + 1, 5)):
                            expected["one"].append(t)
                            if len(frames) >= 2:
                                expected["two"].append(t)
                    self.assertEqual(sample[name]["ticks_ms"], expected)
            self.assertEqual(len(set(cuts)), 1)

    def test_reject_changed_pair(self):
        self.data["rows"][0] = self.data["rows"][1]
        with self.assertRaisesRegex(ValueError, "paired grid"):
            rc.validate(self.data, self.probe)

    def test_reject_shifted_incoming(self):
        self.data["rows"][0]["release"]["150"]["spawn_ms"] += 5
        with self.assertRaisesRegex(ValueError, "arrival clock"):
            rc.validate(self.data, self.probe)

    def test_reject_changed_summary(self):
        self.data["summaries"]["150"]["all"]["net"] += 1
        with self.assertRaisesRegex(ValueError, "summary"):
            rc.validate(self.data, self.probe)

    def test_reject_false_terminal_result(self):
        self.data["rows"][0]["fixed"]["own"]["final_mm"][0] = 500.
        with self.assertRaisesRegex(ValueError, "terminal margin"):
            rc.validate(self.data, self.probe)

    def test_reject_corrupt_confirmation_or_claimed_clean(self):
        row = self.data["rows"][0]
        z = row["release"]["0"]
        z["confirmed_ms"] = -5
        with self.assertRaisesRegex(ValueError, "confirmation"):
            rc.validate(self.data, self.probe)
        row["fixed"]["clean"] = not row["fixed"]["clean"]
        with self.assertRaisesRegex(ValueError, "contact judgement"):
            rc.validate(self.data, self.probe)

    def test_no_overwrite_and_independent_verification(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "report.json"
            saved = rc.run(True, path)
            self.assertEqual(saved, rc.run(False, path))
            with self.assertRaises(FileExistsError):
                rc.run(True, path)
            path.write_text("{}", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "differs"):
                rc.run(False, path)
            (path.parent / "station_wait.json").write_text('{"source_sha256":"bad"}', encoding="utf8")
            (path.parent / "station_probe.json").write_text("{}", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                rc.study(path.parent)


if __name__ == "__main__":
    unittest.main()
