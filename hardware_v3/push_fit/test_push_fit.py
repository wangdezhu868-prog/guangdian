"""Specific CPU, tracking and manufacturing regressions."""
import unittest,hashlib,csv,tempfile,copy
import numpy as np
from .geometry import CASES,ROOT,holes
from .track import read,write,project,local
from .dryrun import configuration,make
from .fit import analyze,coverage,load,fit
from .simulate import replay

class Push(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case="PL154"
        cls.c=configuration()
        cls.log,cls.lens,cls.b,cls.disc=make(cls.case,1,cls.c)
        cls.record=project(cls.log,cls.lens,cls.c,cls.log["run_id"])

    def test_baseline(self):
        t,b,p,m=self.record
        self.assertLess(np.max(np.linalg.norm(self.b[:,:2]-b[:,:2],axis=1)),.1)
        self.assertLess(np.max(np.linalg.norm(self.disc[:,:2]-p[:,:2],axis=1)),.1)
        out=analyze(self.c,self.case,*self.record)
        self.assertAlmostEqual(out["tray_left_mm"],20,delta=.05)
        self.assertAlmostEqual(out["mid_speed_mm_s"],270,delta=1)
        self.assertAlmostEqual(out["centre_drift_mm"],out["disc_during_mm"]-out["tray_during_mm"]+out["yaw_contribution_mm"])
        self.assertIsNone(out["flat_surface_slip_proxy_mm"])
        self.assertEqual(out["passes_200"],"yes")

    def test_mirror(self):
        t,b,p,m=self.record
        u,v=b.copy(),p.copy()
        for arr in (u,v):
            arr[:,1]=-1000-arr[:,1];arr[:,2]*=-1
        a=analyze(self.c,self.case,t,b,p,m);q=analyze(self.c,"MR154",t,u,v,m)
        for key in ("centre_drift_mm","aim_mm","tray_left_mm","spin_rel_rad"):
            self.assertAlmostEqual(a[key],-q[key],places=5)

    def test_rotation(self):
        yaw=np.linspace(-.02,.02,31)
        center=np.column_stack((yaw*500,20+yaw*800,yaw))
        xy=center[:,:2]+np.column_stack((180.5*np.cos(yaw)-100*np.sin(yaw),180.5*np.sin(yaw)+100*np.cos(yaw)))
        self.assertLess(abs(local(center,xy)-[180.5,100]).max(),1.e-8)

    def test_setup_and_motion(self):
        for k,v in (("plate_n_mm",146.1),("mass_g",0),("source","pi"),("floor_error",0)):
            with self.assertRaises(ValueError):project(self.log,self.lens,dict(self.c,**{k:v}),self.log["run_id"])
        with self.assertRaises(ValueError):analyze(self.c,"ML154",*self.record)
        with self.assertRaises(ValueError):analyze(self.c,"PR154",*self.record)

    def test_capture_rejection(self):
        for mode in ("time","missing","swapped","bent"):
            d=copy.deepcopy(self.log)
            if mode=="time":d["events"][2]["sensor_ns"]=d["events"][0]["sensor_ns"]
            for event in d["events"]:
                pts=event["corners"]
                if mode=="missing":pts.pop("4")
                if mode=="swapped":pts["6"],pts["7"]=pts["7"],pts["6"]
                if mode=="bent":pts["7"]=(np.array(pts["7"])+[0.,4.]).tolist()
            with self.assertRaises(ValueError):project(d,self.lens,self.c,d["run_id"])

    def test_file_roundtrip_and_duplicate(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            p=ROOT/directory
            write(p/"c.json",self.log);write(p/"l.json",self.lens)
            (p/"r.csv").write_text("run_id,case_id,corners,lens\n"+self.log["run_id"]+",PL154,c.json,l.json\n","utf8")
            data=list(load(self.c,p/"r.csv"))
            self.assertEqual(data[0][1],"PL154")
            with self.assertRaises(ValueError):fit(self.c,data*2)

    def test_sweep(self):
        d=read(ROOT/"synthetic.json")
        self.assertEqual(d["source"],"synthetic")
        self.assertEqual(len(d["passes"]),108)
        self.assertEqual(d["nominal_fit_candidate"],.45)
        self.assertEqual(d["holdout"]["selected"]["passes"],54)
        self.assertIn("synthetic_only",d["not_resolved"])
        self.assertIn("non_unique_at_error_budget",d["not_resolved"])
        self.assertEqual(coverage(d["passes"]),d["sampled_width"])
        v=d["sampled_width"]["P03P_R"]
        self.assertIn(154,v["unresolved"])
        self.assertEqual(v["last_contiguous_nominal_station_mm"],150)

    def test_guard(self):
        with self.assertRaises(ValueError):replay(self.c,self.record[0],self.b,self.disc[0],.15,.32)
        self.assertTrue(all(v["split"]==("fit" if abs(v["target_t_mm"]) in (72,145,154) else "holdout") for v in CASES.values()))

    def test_plate(self):
        d=read(ROOT/"inspection.json")
        self.assertEqual(d["fixture"]["assembly_solids"],71)
        self.assertEqual(len(d["fixture"]["guide_contacts"]),6)
        for f,n in (("carrier",6),("drift",2)):
            self.assertEqual(len(d[f]["parts"]),n)
            self.assertEqual(d[f]["lib3mf_warnings"],0)
            self.assertEqual(d[f]["sha"],hashlib.sha256((ROOT/(f+".3mf")).read_bytes()).hexdigest())
            for record in d[f]["parts"].values():
                self.assertEqual(record["source"],hashlib.sha256((ROOT/"stl"/(record["name"]+".stl")).read_bytes()).hexdigest())
        self.assertEqual(len(set((x,y) for _,x,y in holes())),14)
        with (ROOT/"cases.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual([r["case_id"] for r in csv.DictReader(f)],list(CASES))
if __name__=="__main__":unittest.main()
