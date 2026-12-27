"""Frozen artifact and synthetic interface tests. Run from the repo root."""
import csv,json,tempfile,unittest,hashlib
from pathlib import Path
from . import calibrate_d54 as d
from .calibrate_d54 import ROOT,np

def data(name):
    return json.loads((ROOT/(name+".json")).read_text("utf8"))

class NearCheck(unittest.TestCase):
    def test_step_ancestry(self):
        r=data("inspection")
        self.assertFalse(r["stock_holes_measured"])
        self.assertEqual(hashlib.sha256((ROOT.parents[1]/r["reference"].replace("\\","/")).read_bytes()).hexdigest(),r["sha256"])
        for name,part in r["parts"].items():
            for ext in ("step","stl"):
                self.assertTrue((ROOT/ext/(name+"."+ext)).is_file())
            self.assertEqual(part["empty_layers"],0)
            self.assertTrue(part["watertight"])
        for name,assy in r["assembly"].items():
            self.assertLess(max(assy["bbox_ground_mm"]),300)
            self.assertTrue((ROOT/(name+"_mounted.step")).is_file())

    def test_surveys(self):
        for key,path in (("D54",ROOT/"D54_template.csv"),("N45",ROOT.parent/"field"/"near45_stock.csv")):
            with path.open("r",encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
            xy=[[float(r[k]) for k in ("x_forward_mm","y_left_mm")] for r in rows[:4]]
            item=data("roi_check")[key]
            self.assertEqual(xy,item["points_y_left_mm"])
            self.assertEqual(item["blocked_mm2"]+item["outside_mm2"],0.)
            self.assertGreater(item["min_image_edge_px"],20.)
        self.assertEqual(data("aperture")["D54_main"]["including_sonar"]["area_px2"],0)
        self.assertGreater(data("optics")["results"]["D54"]["worst_of_7_touch_pct"],95)

    def test_d54_full_pipeline(self):
        with (ROOT/"D54_template.csv").open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
        # Separate camera projection from the calibration code. Match the
        # 320 x 192 inference aspect convention after undistortion.
        k=np.array(data("optics")["K"])*np.array([[320/1920],[192/1080],[1.]])
        s,c=np.sin(np.radians(54)),np.cos(np.radians(54))
        for row in rows:
            x,y=float(row["x_forward_mm"])-137,-47-float(row["y_left_mm"])
            pixel=k@np.array([y,223*c-s*x,x*c+s*223])
            row["u_undist"],row["v_undist"]=np.round(pixel[:2]/pixel[2],3)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"probe.csv"
            def write():
                with path.open("w",encoding="utf8",newline="") as f:
                    w=csv.DictWriter(f,fieldnames=d.FIELDS)
                    w.writeheader();w.writerows(rows)
            write()
            cfg,rep=d.from_csv(path,[320,192])
            self.assertEqual(cfg["plane_points_mm"],data("roi_check")["D54"]["points_y_right_mm"])
            self.assertLess(rep["rms_mm"],.02)
            rows[4]["u_undist"]+=32
            write()
            with self.assertRaises(ValueError):d.from_csv(path,[320,192])
            rows[4]["x_forward_mm"]=102
            write()
            with self.assertRaisesRegex(ValueError,"marker order"):d.from_csv(path,[320,192])

if __name__=="__main__":unittest.main()
