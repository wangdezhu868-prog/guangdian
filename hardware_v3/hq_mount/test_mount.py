"""CPU checks on the exported kit, nominal clearances and offline metrology."""
import unittest
from pathlib import Path
from hashlib import sha256
import csv,json,math,xml.etree.ElementTree as ET
from .settings import setting,RODS,FOOT,DECK_TOP,ARM,DECK_BOTTOM,PIVOT,V_BOTTOM
from .align import report,read_row
HERE=Path(__file__).resolve().parent

def sample(h,t):
    # Synthetic readings only, never appended to the blank template.
    x=setting(h,t)
    a=math.radians(t)
    r=x["pivot_z"]+DECK_TOP*math.cos(a)
    f=r-100*math.sin(a)
    return dict(run="test",phase="virtual",source="synthetic",target_height=h,target_pitch=t,
                pupil=35,axis=32.97,barrel=39,cap=4,rear_left=r,rear_right=r,front_left=f,front_right=f)

class Fixture(unittest.TestCase):
    def test_roundtrip(self):
        for h in (225,240,270):
            for t in (3,4.25,6,8,9):
                z=read_row(sample(h,t))
                self.assertAlmostEqual(z["estimated_z_mm"],h,places=8)
                self.assertAlmostEqual(z["estimated_angle_deg"],t,places=8)
                self.assertAlmostEqual(z["raise_jack_turns"],0.,places=9)
        r=sample(240,5.5)
        r["target_pitch"]=6
        self.assertLess(read_row(r)["raise_jack_turns"],0.)
        r["rear_left"]+=1.
        with self.assertRaises(ValueError):read_row(r)
        with self.assertRaises(ValueError):report([sample(240,6)])
        with self.assertRaises(ValueError):setting(240,9.1)

    def test_jack(self):
        for j in range(601):
            beta=3+j*.01
            t=math.radians(beta)
            z=setting(240,beta)
            y=z["tip_center_z"]-z["pivot_z"]
            # Signed normal distance to underside of tilted cradle.
            self.assertAlmostEqual(DECK_BOTTOM-(ARM*math.sin(t)+y*math.cos(t)),4.)
            self.assertGreater(y-58.5,-80)
            self.assertLess(y-58.5,-55.4)
            self.assertGreater(y-12,-30)
            # Chord's maximum radial deviation stays inside 5.8 mm slot for M5.
            err=PIVOT*(math.cos(t-math.radians(6))-math.cos(math.radians(3)))
            self.assertLess(err,.077)
            self.assertGreater((5.8-5)/2-err,.32)
        step=(setting(240,6.01)["tip_top_above_board"]-setting(240,5.99)["tip_top_above_board"])/.02
        self.assertAlmostEqual(step,setting()["jack_delta_mm_per_deg"],places=6)

    def test_clearance(self):
        # Only for the supplied pupil datum. No sign-off for lens knobs or the cable.
        lower=48.97-(118-(FOOT+35))*math.tan(math.radians(8.35))
        self.assertGreater(lower-V_BOTTOM-17*math.tan(math.radians(30)),6.)
        for j in range(61):
            for h in (225,270):
                a=3+j/10
                z=setting(h,a)
                bottom=h-(177-z["eye_x_from_pivot"])*math.tan(math.radians(a+8.35))
                self.assertGreater(bottom-z["upper_board_z"],40.)
                self.assertLess(z["upper_board_z"]+8.4,221)
                for x,y in RODS:
                    if x<0:continue
                    half=(x+9-z["eye_x_from_pivot"])*math.tan(math.radians(11.1))/math.cos(math.radians(a+8.35))
                    self.assertLess(half+9,abs(y))

    def test_exports(self):
        data=json.loads((HERE/"inspection.json").read_text("utf8"))
        self.assertEqual(data["assembly"]["solids"],83)
        for x in data["positions"]:self.assertLess(x["worst_overlap_mm3"],1.e-4)
        plate=json.loads((HERE/"plate.json").read_text("utf8"))
        self.assertTrue(plate["lib3mf_strict"] and plate["warnings"]==0)
        self.assertEqual(sha256((HERE/"hq.3mf").read_bytes()).hexdigest(),plate["sha"])
        for obj in plate["parts"].values():
            self.assertEqual(sha256((HERE/"stl"/(obj["name"]+".stl")).read_bytes()).hexdigest(),obj["source"])
        with (HERE/"cut"/"holes.csv").open() as f:r=list(csv.DictReader(f))
        self.assertEqual(len(r),15)
        root=ET.parse(HERE/"cut"/"upper_A4.svg").getroot()
        self.assertEqual(len(root.findall(".//{*}circle")),11)
        for row in r:
            if row["board"]=="upper":continue
            self.assertTrue(any(z["board"]=="upper" and float(z["x_from_rear_mm"])+21==float(row["x_from_rear_mm"])
                    and float(z["y_from_right_mm"])+20==float(row["y_from_right_mm"]) for z in r))

if __name__=="__main__":unittest.main()
