import json
import unittest

from hardware_v3.coast import return_stock as stock

m = stock.m


class TestStock(unittest.TestCase):
    def test_design_and_matches(self):
        parent,controls,digest = stock.read()
        data = json.loads(stock.OUT.read_bytes())
        self.assertEqual(data["parent"],digest)
        self.assertEqual(data["mode"],"stock")
        self.assertEqual(data["duration_ms"],parent["selected_ms"])
        self.assertEqual(len(data["rows"]),4)
        for group in controls:
            for phase in (5,10):
                key = f"{group}_{phase}"
                rows = data["rows"][key]
                self.assertEqual(len(rows),96)
                self.assertEqual([(m.ref.key(r),r["due_ms"]) for r in rows],
                                 [(m.ref.key(r),r["due_ms"]) for r in parent[group]])
                for arm in m.FACES:
                    for mode in ("hold","selected"):
                        tally = stock.duration.paired(rows,arm,mode)
                        self.assertEqual(tally,data["summary"][key][arm][mode])
                        self.assertEqual(tally["trial"],tally["baseline"]+tally["gained"]-tally["lost"])
                        self.assertLessEqual(tally["both"],min(tally["trial"],tally["back_by_end"]))

    def test_replay_and_restore(self):
        _,sources,_ = stock.read()
        data = json.loads(stock.OUT.read_bytes())
        model = m.sim.field()
        for group,controls in sources.items():
            lookup = {m.ref.key(z):z for z in controls}
            for phase in stock.PHASES:
                for i in (0,57):
                    row = data["rows"][f"{group}_{phase}"][i]
                    for arm in m.FACES:
                        pair = stock.pair(model,lookup[m.ref.key(row)],arm,row["due_ms"],phase)
                        self.assertEqual(pair,row[arm])
                        self.assertEqual((m.d.MODE,m.d.PHASE),("zero",5))
