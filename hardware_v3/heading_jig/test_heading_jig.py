"""CPU regression, including tests against the distributed manufacturing files."""
import csv,hashlib,itertools,json,math,random,tempfile,unittest,zipfile
from . import reconcile as r
from .dryrun import mock,numbers


class Check(unittest.TestCase):
    def test_templates(self):
        with (r.ROOT/"cases.csv").open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),36)
        self.assertEqual([row["case_id"] for row in rows],list(r.CASES))
        for row in rows:
            theta=float(row["yaw_ccw_deg"])
            self.assertAlmostEqual(float(row["difference_mm"]),220*math.tan(math.radians(theta)),6)
        with self.assertRaises(ValueError):r.read_sheet(r.ROOT/"readings.csv")

    def test_angles_offsets_and_clockwise_sign(self):
        for h,ccw in itertools.product((145.8,147),r.ANGLES):
            readings=[r.solve(dict(mock(f,ccw,h=h),base_yaw_cw_deg=15)) for f in r.FACES]
            for a in readings:
                self.assertAlmostEqual(a["yaw_ccw_deg"],ccw,delta=.003)
                self.assertAlmostEqual(a["yaw_cw_deg"],15-ccw,delta=.003)
                self.assertEqual(a["sign_resolved"],abs(ccw)>.1)
            fit=r.combine(readings)
            self.assertTrue(fit["consistent"])
            lo,hi=fit["common_yaw_interval_deg"]
            self.assertLessEqual(lo,ccw);self.assertGreaterEqual(hi,ccw)
            self.assertAlmostEqual(fit["centre_local_mm"][0],2.,delta=.006)
            self.assertAlmostEqual(fit["centre_local_mm"][1],-1.5,delta=.006)

    def test_nominal_never_used_as_ground_truth(self):
        ans=r.solve(mock("R",1.,actual=-1.))
        self.assertFalse(ans["target_compatible"])
        self.assertAlmostEqual(ans["yaw_ccw_deg"],-1.,delta=.003)
        self.assertEqual(ans["nominal_deg"],1.)

    def test_unequal_spacers(self):
        row=mock("F",.5)
        row.update(block_minus_mm=39.9,block_plus_mm=40.15)
        for side,t in (("minus",-110),("plus",110)):
            row["zero_"+side+"_mm"]=20+39.9+.25*(135+t)/270
        self.assertAlmostEqual(r.solve(row)["yaw_ccw_deg"],.5,delta=.003)

    def test_timestamp(self):
        base=mock("B",-2)
        self.assertEqual(r.solve(base)["clock"],"manual")
        for x,y in [("","2"),("2",""),("2","1"),("1.","2"),(1,2),("0","1")]:
            with self.assertRaises(ValueError):r.solve(dict(base,sample_ns=x,ready_ns=y))
        timed=r.solve(dict(base,sample_ns="1100009099499999",ready_ns="1100009099500000"))
        self.assertEqual(timed["clock"],"CLOCK_BOOTTIME")

    def test_read_guard(self):
        for key,value in [("read_error_mm",0.),("read_error_mm",math.nan),("mount_bias_deg",""),
                          ("rail_n_mm",300),("station_minus_mm",-106),("block_minus_mm",38.0),
                          ("source","simulation"),("depth_plus_mm",88),("case_id","R-P777")]:
            row=mock("L",0)
            row[key]=value
            with self.assertRaises(ValueError):r.solve(row)

    def test_closure(self):
        for fault in ("pose","yaw","position","survey"):
            rows=[mock(f,.5) for f in r.FACES]
            if fault=="position":
                rows[2]["depth_plus_mm"]+=2
                rows[2]["depth_minus_mm"]+=2
            elif fault=="pose":rows[3]["pose_id"]="changed"
            elif fault=="yaw":rows[2]=mock("B",.5,actual=-.5)
            else:rows=[mock(f,.5,x=4.98) for f in r.FACES]
            a=[r.solve(row) for row in rows]
            if fault=="pose":
                with self.assertRaises(ValueError):r.combine(a)
                continue
            out=r.combine(a)
            self.assertFalse(out["consistent"])
            self.assertIsNone(out["centre_local_mm"])
            self.assertIsNone(out["common_yaw_interval_deg"])

    def test_envelope(self):
        rnd=random.Random(2135)
        for _ in range(100):
            angle=rnd.uniform(-2,2)
            row=mock("F",angle,actual=angle,bias=0)
            row["case_id"]="F-Z000"
            n=147+2*math.cos(math.radians(angle))-1.5*math.sin(math.radians(angle))
            for side,t in [("minus",-110.),("plus",110.)]:
                # Generate from calibrated geometry before perturbing the instrument inputs.
                t+=rnd.uniform(-.199,.199)
                reading=210-n/math.cos(math.radians(angle))+t*math.tan(math.radians(angle))
                row["depth_"+side+"_mm"]=reading+rnd.uniform(-.069,.069)
                row["zero_"+side+"_mm"]+=rnd.uniform(-.029,.029)
                row["block_"+side+"_mm"]+=rnd.uniform(-.019,.019)
            row["rail_n_mm"]+=rnd.uniform(-.099,.099)
            row["axle_face_mm"]+=rnd.uniform(-.089,.089)
            row["mount_bias_deg"]+=rnd.uniform(-.029,.029)
            out=r.solve(row)
            self.assertLessEqual(abs(out["yaw_ccw_deg"]-angle),out["uncertainty_deg"])
            self.assertLessEqual(abs(out["projection_mm"]-(n-147)),out["projection_bound_mm"])

    def test_mixed_data(self):
        with tempfile.TemporaryDirectory(dir=r.ROOT) as td:
            p=r.Path(td)
            a=mock("R",.5)
            b=dict(mock("B",.5),source="measured")
            for i,rows in enumerate(([a,b],[a,a],[a,dict(a,run_id="other")])):
                raw=p/(str(i)+".csv")
                r.savecsv(raw,r.HEAD,rows)
                with self.assertRaises(ValueError):r.check(raw,p/"never")
                self.assertFalse((p/"never").exists())

    def test_fixture(self):
        d=json.loads((r.ROOT/"inspection.json").read_text("utf-8"))
        p=r.ROOT/"heading.3mf"
        self.assertEqual(d["pack"]["sha"],hashlib.sha256(p.read_bytes()).hexdigest())
        with zipfile.ZipFile(p) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(z.read("3D/3dmodel.model").count(b'<item '),4)
        for record in d["pack"]["parts"].values():
            stl=(r.ROOT/"stl"/(record["name"]+".stl")).read_bytes()
            self.assertEqual(record["source"],hashlib.sha256(stl).hexdigest())
        for name in ("zero","measure","measure_T"):
            self.assertEqual(d[name]["max_intersection_mm3"],0.)
            self.assertTrue(d[name]["both_tips_touch"])
        self.assertEqual(d["pack"]["warnings"],0)
        self.assertTrue(d["pack"]["lib3mf_strict"])

    def test_export(self):
        p=r.ROOT/"example"
        with (p/"out/faces.csv").open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        origin=r.read_sheet(p/"synthetic.csv")
        self.assertEqual(len(origin),36)
        for i,v in enumerate(origin):
            for field in r.OUT:
                if isinstance(v[field],float):self.assertAlmostEqual(v[field],float(rows[i][field]),8)
                else:self.assertEqual(str(v[field]),rows[i][field])
        self.assertEqual(json.loads((p/"sensitivity.json").read_text(encoding="utf8")),numbers())

if __name__=="__main__":unittest.main()
