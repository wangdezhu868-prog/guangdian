"""CPU regression tests. Only locally generated synthetic light packets are used."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import json,csv,math,unittest,io
from unittest.mock import patch
import tilt_check as tilt
import response as resp
from hardware_v3.touch_io.dryrun import synthetic

def data(name):return json.loads((HERE/name).read_text())
class Tactile(unittest.TestCase):
    def test_prints(self):
        r=data("inspection.json")
        incline=data("incline.json")
        self.assertEqual(len(incline),5)
        shapes={**r["items"],**incline}
        self.assertEqual(len(shapes),12)
        for name,stats in shapes.items():
            for ext in ("stl","step"):self.assertTrue((HERE/ext/f"{name}.{ext}").is_file())
            self.assertTrue(stats["wt"] and stats["connected"] and max(stats["STL_mm"])<180)
            self.assertGreater(stats["minimum_mm2"],0.)
        self.assertGreater(min(w["static_margin_mm"] for w in incline.values()),25)
        self.assertEqual(r["installed"]["size_mm"][:2],[294.,294.])
        self.assertGreater(r["installed"]["front_A_wheel_gap_mm"],3)
        self.assertEqual(len(r["installed"]["loaded"]),3)
        self.assertGreater(r["installed"]["checks"]["boolean_operations"],300)
        self.assertLess(r["mass_g"]["delta_including_bare_boards"],120)
    def test_stroke(self):
        motion=data("inspection.json")["motion"]
        self.assertGreater(min(s["lower_face_lead_mm"] for s in motion["samples"]),.5)
        self.assertLess(max(s["x_max_mm"] for s in motion["samples"]),147.2)
        self.assertGreater(motion["neighbor"]["center"]["min_mm"],.3)
        self.assertGreater(motion["neighbor"]["corner"]["min_mm"],.5)
        self.assertEqual(len(motion["pcb_slot_tests"]),4)
    def test_routes_and_blanks(self):
        import xml.etree.ElementTree as ET
        routes=data("routing.json")
        self.assertEqual(routes["solids"],8)
        self.assertEqual(routes["checks"]["pairs"],8*233+28)
        self.assertEqual(len({tuple(row) for row in routes["deck_centers_mm"].values()}),8)
        self.assertEqual(len(ET.parse(HERE/"PET_A4.svg").findall("{http://www.w3.org/2000/svg}rect")),40)
        with (HERE/"tilt_template.csv").open(encoding="utf8") as stream:
            self.assertEqual(tuple(float(r["target_deg"]) for r in csv.DictReader(stream)),tilt.ANGLES)
    def test_aperture(self):
        values=[resp.transmission(i/1000) for i in range(551)]
        self.assertTrue(all(1>a>b>0 for a,b in zip(values,values[1:])))
        for q in (0.,.2,.3,.7,.8,1.):
            self.assertAlmostEqual(resp.loss(resp.inverse_loss(q)),q)
        self.assertAlmostEqual(resp.transmission(0)+resp.transmission(.55),1)
    def test_elastic(self):
        k=resp.k_mm()
        self.assertAlmostEqual(resp.k_mm(t=.6),8*k)
        self.assertAlmostEqual(resp.equilibrium(.04,72,k)["center_mm"],.04/k)
        self.assertAlmostEqual(resp.equilibrium(.4,72,k)["center_mm"],.55)
        a=resp.equilibrium(.047,10,k)
        b=resp.equilibrium(.047,134,k)
        self.assertAlmostEqual(a["near_stop_mm"],b["far_stop_mm"])
        self.assertAlmostEqual(a["yaw_deg"],-b["yaw_deg"])
        self.assertEqual(resp.equilibrium(0,72,k,acceleration=-10)["center_mm"],0)
        g=data("response.json")
        self.assertAlmostEqual(resp.response_ms(1,g["undamped_first_peak_ms"],g["moving_g"],k,0),2*g["moving_g"]/k/1000)
    def test_reject(self):
        rows=[(a,[1500]*3) for a in tilt.ANGLES]
        self.assertIn("no_30pct_crossing",tilt.summarize(rows,11.7,1500,350)["issues"])
        rows[2]=(22.5,[1200,850,1000])
        res=tilt.summarize(rows,11.7,1500,350)
        self.assertIn("within_plateau_drift",res["issues"])
        self.assertIsNone(res["crossing_30pct_mN_up_down"])
        with self.assertRaises(ValueError):tilt.summarize(rows,float("nan"),1500,350)
        with self.assertRaises(ValueError):tilt.summarize(rows[:-1],11.7,1500,350)
    def test_packets(self):
        # Real single() and extract() parse all synthetic packets. No USB or GPIO.
        raw=synthetic("single",1)
        raw["stationary"]=False
        records={"ref.json":raw}
        plan=io.StringIO()
        w=csv.writer(plan)
        w.writerow(tilt.FIELDS)
        for i,t in enumerate(tilt.ANGLES):
            q=resp.loss(.011697*9.80665*math.sin(math.radians(t))/resp.k_mm())
            log=synthetic("observe",1,cycles=21,seed=i,motion=lambda _: [0.,q]+[0.]*6)
            shift=(i+1)*40_000_000_000
            for e in log["events"]:e["ns"]+=shift
            wins=[dict(phase=v["phase"],start_ns=v["start_ns"]+shift,end_ns=v["end_ns"]+shift) for v in raw["windows"]]
            log.update(mode="single",stationary=True,start_ns=raw["start_ns"]+shift,
                       end_ns=raw["end_ns"]+shift,windows=wins)
            records[f"s{i:02d}.json"]=log
            w.writerow([f"s{i:02d}",t,t,f"s{i:02d}.json"])
        with patch.object(tilt,"read",lambda path:records[path.name]),patch.object(Path,"open",lambda *a,**kw:io.StringIO(plan.getvalue())):
            res=tilt.analyze(Path("plan.csv"),Path("ref.json"),11.697)
            self.assertEqual(res["source"],"synthetic")
            self.assertEqual(res["issues"],[])
            self.assertTrue(res["prototype_only"])
            self.assertLess(res["crossing_30pct_mN_up_down"][0][0],42.3)
            self.assertGreater(res["crossing_30pct_mN_up_down"][0][1],42.3)
            records["s00.json"]["stationary"]=False
            with self.assertRaisesRegex(ValueError,"reused_or_hand_pressed"):tilt.analyze(Path("plan.csv"),Path("ref.json"),11.697)

if __name__=="__main__":unittest.main()
