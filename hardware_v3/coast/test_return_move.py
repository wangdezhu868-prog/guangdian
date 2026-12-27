"""No camera or motors are opened."""
from collections import Counter
import json
import unittest

from hardware_v3.coast import return_move as m


class TestCue(unittest.TestCase):
    def test_one_frame_does_not_claim_velocity(self):
        camera = m.Camera("one50")
        camera.capture(50,960.,800.)
        self.assertIsNone(camera.aim(134))
        event = camera.aim(135)
        self.assertEqual(event["side"],-1)
        self.assertIsNone(event["frames"][0]["velocity"])
        camera.capture(150,800.,1220.)
        self.assertIs(event,camera.aim(200))

    def test_two_frames_required(self):
        camera = m.Camera("two50")
        camera.capture(50,920.,1190.)
        camera.capture(100,860.,1180.)
        self.assertIsNone(camera.aim(184))
        ev = camera.aim(185)
        self.assertEqual([e["capture_ms"] for e in ev["frames"]],[50,100])
        self.assertEqual(ev["side"],1)

    def test_filter_and_retention(self):
        for design in m.DESIGN:
            camera = m.Camera(design)
            camera.capture(50,1710.,450.)
            self.assertFalse(camera.fixes)
            camera.capture(50,890.,1200.)
            self.assertIsNone(camera.aim(205))

    def test_ambiguous_position_or_departure(self):
        camera = m.Camera("two50")
        camera.capture(50,760.,780.)
        camera.capture(100,820.,810.)
        self.assertIsNone(camera.aim(200))
        self.assertIsNone(m.choose([m.obs.Fix(50,75,750.,1014.)],80,1,15))
        self.assertIsNone(m.choose([m.obs.Fix(50,75,m.obs.FRONT,1210.)],80,1,0))

    def test_smoke_matches_complete_grid(self):
        saved = json.loads(m.OUT.read_bytes())
        subset = [r for r in saved["rows"] if r["case"]=="center" and r["lane"]=="out_top"
                  and r["start_sign"]==1]
        self.assertEqual(m.study(smoke=True)["rows"],subset)

    def test_pairing(self):
        saved = json.loads(m.OUT.read_bytes())
        rows = saved["rows"]
        self.assertEqual(len(rows),96)
        self.assertEqual(len(Counter((m.ref.key(r),r["due_ms"]) for r in rows)),96)
        for arm,n in zip(m.FACES,(54,56),strict=True):
            for mode,(interval,lag,count,noise) in m.DESIGN.items():
                report = m.tally(rows,arm,mode)
                self.assertEqual(report,saved["summary"]["all"][arm][mode])
                self.assertEqual(report["baseline"],n)
                self.assertEqual(report["trial"],n+report["gained"]-report["lost"])
                for r in rows:
                    item = r[arm][mode]
                    if not item["cue"]:
                        self.assertEqual(item,r[arm]["hold"])
                        continue
                    ev = item["cue"]
                    self.assertEqual(len(ev["frames"]),count)
                    self.assertTrue(all(f["capture_ms"]+lag==f["ready_ms"]<=ev["ms"]
                                        for f in ev["frames"]))
                    self.assertEqual(item["clean"],item["primary"] and item["own"]=="rested_in"
                                     and item["incoming"]=="never_in")
