"""Offline regression of the as-built files, artwork and coast_io coordinate interface."""
from pathlib import Path
from hashlib import sha256
import sys,os,math,csv,json,unittest,xml.etree.ElementTree as ET
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
import cv2,numpy as np
cv2.setNumThreads(1)
from hardware_v3.coast_io.analysis import margin,state

def read(n):return json.loads((HERE/n).read_text(encoding="utf8"))
def rows(n):
    with (HERE/n).open(newline="",encoding="utf8") as f:return list(csv.DictReader(f))

class Coast(unittest.TestCase):
    def test_pack(self):
        report=read("plate.json")
        self.assertTrue(report["lib3mf_strict"] and report["warnings"]==0)
        self.assertEqual(sha256((HERE/"coast.3mf").read_bytes()).hexdigest(),report["sha"])
        self.assertEqual(len(report["parts"]),6)
        self.assertGreaterEqual(report["min_xy_gap_mm"],8)
        for part in report["parts"].values():
            raw=(HERE/"stl"/(part["name"]+".stl")).read_bytes()
            self.assertEqual(part["source"],sha256(raw).hexdigest())
        self.assertLess(abs(report["solid_1p27_g"]-read("inspection.json")["plate_petg_g"]),.03)
    def test_clearance(self):
        r=read("inspection.json")
        self.assertLess(r["foam_gap_mm"],1.e-3)
        self.assertEqual(len(r["walls"]),12)
        for rec in r["walls"]:
            self.assertEqual(rec["nominal_free_run_mm"],rec["face_mm"]-984)
            self.assertGreater(rec["nominal_free_run_mm"],2)
        for k in r["printed"].values():
            self.assertTrue(k["connected"] and k["wt"] and k["minimum_mm2"]>0)
        self.assertEqual(len(r["pairs"]),6)
        self.assertEqual(len(rows("drill_mm.csv")),16)
        self.assertEqual(len(rows("matrix.csv")),13)
    def test_artwork(self):
        root=ET.parse(HERE/"disc_A4.svg").getroot()
        codes=[]
        det=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        for g in root.findall("{*}g"):
            image=np.full((8,8),255,np.uint8)
            for r in g.findall("{*}rect"):
                if r.get("fill")=="black":image[int(r.get("y")),int(r.get("x"))]=0
            q=det.detectMarkers(cv2.resize(image,(112,112),interpolation=cv2.INTER_NEAREST))[1]
            codes.extend(q.ravel().tolist())
        self.assertEqual(codes,[4]*6+[7]*6)
    def test_scoring_boundaries(self):
        cfg=read("../coast_io/settings.template.json")
        self.assertEqual(cfg["id6"]["offset_forward_right_mm"],[4,-161])
        self.assertEqual(cfg["id4"]["black_mm"],32)
        self.assertEqual(cfg["id7"]["black_mm"],32)
        self.assertEqual(margin([950.5,428],920,128,33.5),-3)
        self.assertEqual(margin([950.5,428],915,128,33.5),2)
        self.assertEqual(margin([1286.5,428],920,128,33.5),0)
        self.assertEqual(state(0,.01),"uncertain")
        self.assertEqual(state(2,3),"uncertain")
    def test_sight(self):
        s=read("sight.json")
        self.assertEqual(s["sampled"],42)
        self.assertEqual(s["flagged"],0)
        self.assertGreater(s["theoretical_black_side_px_at_f1700"],20)

if __name__=="__main__":unittest.main()
