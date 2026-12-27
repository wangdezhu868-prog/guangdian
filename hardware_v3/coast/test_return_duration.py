import json
import unittest

from hardware_v3.coast import return_duration as dur

m = dur.move


class TestDuration(unittest.TestCase):
    def test_choose_shortest_admissible(self):
        def arm():
            return {str(k):dict(n=8,own_retained=8,back_by_end=8,lost=0,unresolved=0,
                                gained=1 if k else 0) for k in (0,*dur.LENGTHS)}
        data = dict(fixed=arm(),release=arm())
        self.assertEqual(dur.choose(data),80)
        data["fixed"]["80"]["lost"] = 1
        self.assertEqual(dur.choose(data),160)
        for item in data["release"].values():
            if item["gained"]:
                item["back_by_end"] -= 1
        self.assertEqual(dur.choose(data),0)

    def test_summary_and_freeze(self):
        report = json.loads(dur.OUT.read_bytes())
        self.assertEqual(report["selected_ms"],dur.choose(report["selection"]))
        for key,table in (("development","selection"),("held","held_summary")):
            rows = report[key]
            self.assertEqual(len(set((dur.ref.key(r),r["due_ms"]) for r in rows)),96)
            for arm,results in report[table].items():
                for name,r in results.items():
                    self.assertEqual(dur.paired(rows,arm,name),r)
                    self.assertEqual(r["trial"],r["baseline"]+r["gained"]-r["lost"])

    def test_controls_and_replay(self):
        report = json.loads(dur.OUT.read_bytes())
        controls = {dur.ref.key(r):r for r in report["held_controls"]}
        self.assertEqual(len(controls),48)
        for k,v in controls.items():
            new = dur.shifted(*k[1:])
            self.assertNotEqual(new,dur.probe.path(*k[1:]))
            self.assertEqual(new,(v["start_y_offset_mm"],v["stop_y_offset_mm"]))
            self.assertEqual(v["status"],"rested_in")
        model = m.sim.field()
        for i in (0,19,43,79,95):
            row = report["held"][i]
            z = controls[dur.ref.key(row)]
            for arm in m.FACES:
                for name in ("selected","opposite","hold"):
                    ms = 0 if name=="hold" else report["selected_ms"]
                    check = dur.replay(model,z,arm,row["due_ms"],ms,opposite=name=="opposite")
                    self.assertEqual(check,row[arm][name])
                    if check["cue"] and name=="opposite":
                        self.assertEqual(check["cue"]["side"],-row[arm]["selected"]["cue"]["side"])

    def test_all_interventions_have_the_same_cue(self):
        report = json.loads(dur.OUT.read_bytes())
        for row in report["development"]:
            for arm in m.FACES:
                for ms in dur.LENGTHS:
                    self.assertEqual(row[arm][str(ms)]["cue"],row[arm]["600"]["cue"])
