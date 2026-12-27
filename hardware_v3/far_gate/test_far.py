import unittest,json
import numpy as np
from . import optics as o
from . import bench

class FarTest(unittest.TestCase):
    def test_geometry(self):
        for key in o.CAMERAS:
            e=o.extents(key,2400)
            _,_,_,fy,t,z=o.camera(key)
            real=fy*(z-17)*67/((2400*np.cos(t)+(z-17)*np.sin(t))**2-(o.R*np.cos(t))**2)
            self.assertAlmostEqual(real,e["height_px"],places=9)
            self.assertLess(o.extents(key,2690)["height_px"],e["height_px"])
            self.assertEqual(o.ahead(2400)["visible_rear_sidewall_mm"],0.)
        self.assertTrue(o.extents("W31_HD",2400)["height_px"]<3)
        self.assertTrue(25<o.extents("HQ16",2400)["height_px"]<28)

    def test_block(self):
        x=np.array([2400.,2400.,2400.,2400.])
        y=np.array([0.,0.,300.,0.])
        centers=np.array([900.,2127.,2127.,2600.])
        b=o.blocked(x,y,centers,0.,240.,140.)
        np.testing.assert_equal(b,[False,True,False,False])
        self.assertFalse(o.blocked(x,y,centers,0.,240.,17.).any())

    def test_holdout(self):
        for name in ("W31_HD","W31_full","Std6_full","HQ16"):
            data=bench.plan()
            for r in data:
                x,y=r["x_mm"],r["y_left_mm"]
                u,v=o.project(name,x,y)
                r.update(u=u,v=v,top_span_px=o.extents(name,x)["height_px"],source="synthetic",
                         image=r["id"],profile=name,run="test")
            self.assertLess(bench.check(data)["max_error_mm"],.002)
            data[6]["v"]+=1
            self.assertGreater(bench.check(data)["max_error_mm"],1)
            data[2]["source"]="measured"
            with self.assertRaises(ValueError):bench.check(data)

    def test_experiment(self):
        rows=[dict(source="synthetic",run="test",image=str(i),layout=str(i),profile="HQ16",
                   obstruction="low",true_points=score,reported_ge4=answer)
              for i,(score,answer) in enumerate([(4,"1"),(4,"unknown"),(3,"1"),(0,"0")])]
        t=bench.tally(rows)["counts"]["total"]
        self.assertEqual((t["tp"],t["unknown_pos"],t["fp"],t["tn"]),(1,1,1,1))
        self.assertEqual(t["recall_including_unknown"],.5)
        with self.assertRaises(ValueError):bench.tally(rows+rows)

    def test_artifacts(self):
        a=json.loads((o.HERE/"archive.json").read_text("utf8"))
        self.assertEqual((a["trials"],a["sim_direct"]),(602,0))
        for p in a["cases"]:
            self.assertTrue(p["near_complete_cases"]>=p["cases_with_at_least_8_rows"]
                            >=p["cases_with_at_least_16_rows"]>=p["cases_with_at_least_24_rows"])
        plate=json.loads((o.HERE/"plate.json").read_text("utf8"))
        self.assertEqual(plate["sha"],o.sha(o.HERE/"gate.3mf"))
        self.assertTrue(plate["lib3mf_strict"] and plate["warnings"]==0 and plate["min_xy_gap_mm"]>=8)
        for part in plate["parts"].values():
            self.assertEqual(part["source"],o.sha(o.HERE/"stl"/(part["name"]+".stl")))

if __name__=="__main__":unittest.main()
