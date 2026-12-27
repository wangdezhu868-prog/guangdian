"""Run with CPU NumPy, OpenCV and the original stop camera library. No devices."""
from pathlib import Path
import csv,math,json,sys,unittest,os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[name]="1"
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import pose
from hardware_v3.stop.overhead import GROUND,lens_hash
import numpy as np
CLOCK="CLOCK_BOOTTIME"
T0=100_000_000_000

def read(name):return json.loads((HERE/name).read_text(encoding="utf8"))

def synthetic(optical=True,yaw=0.,missing=()):
    # Floor and ID6 pixels from an independent pinhole top camera. No CAD dependency.
    K=[[1700.,0.,728.],[0.,1700.,544.],[0.,0.,1.]]
    spec=read("settings.template.json")
    spec.update(run_id="SIMSLIDE",setup="SYN-1",source="synthetic")
    spec["optics"]["max_exposure_us"]=2_000
    spec["sync"]=dict(mode="optical" if optical else "shared_host",overhead_levels=[70,180],
                      onboard_levels=[70,180],onboard_readout_bound_ms=8.,rate_error_ppm=100.)
    lens=dict(source="synthetic",camera="ceiling",profile=dict(id="SYN",size=[1456,1088]),reject=[],rectified_K=K)
    base=dict(schema=1,clock=CLOCK,source="synthetic",run_id="SIMSLIDE")
    log=dict(**base,boot="ceiling" if optical else "host",lens=lens_hash(lens),profile=lens["profile"],
             camera=lens["camera"],events=[])
    session=dict(**base,fixture="sliding",setup="SYN-1",boot="host",complete=True,frames=[],
                 start_ns=T0,end_ns=T0+7_000_000_000,camera=dict(readout_bound_ms=8.,light_roi=[50,110,12,10]))
    def bright(t):
        edges=(-2.65,-1.81,-.74,7.6,8.93,9.5)
        return 224 if sum(t>=x for x in edges)%2 else 20
    def project(points,z):
        return (np.array([728.,544.])+1700*(points-[750,500])/(2400.-z)).tolist()
    square=np.array([[-25,-25],[25,-25],[25,25],[-25,25]],float)
    anchors={str(i):project(square+v,0) for i,v in GROUND.items()}
    theta=math.radians(yaw)
    rot=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
    for i in range(-180,601):
        t=i/60.
        if i%3==0:
            session["frames"].append(dict(sensor_ns=T0+round(t*1e9),exposure_us=1000,level=bright(t)))
        x=350+min(420,max(0.,(t+.0005-1)*120))
        stamp=round(5_000_000_000+t*1e9/1.000035) if optical else T0+round(t*1e9)
        pts=anchors.copy()
        if i not in missing:pts["6"]=project((square+[4,-161])@rot.T+[x,500],6)
        log["events"].append(dict(sensor_ns=stamp,received_ns=stamp+8_000_000,
             processed_ns=stamp+15_000_000,seq=i+180,exposure_us=1000.,level=bright(t),corners=pts))
    return session,log,lens,spec

def dryrun():
    report={}
    for optical in (False,True):
        rows,meta=pose.convert(*synthetic(optical,2.,range(160,170)))
        report["optical" if optical else "shared_host"]=meta
    (HERE/"pose_synthetic.json").write_text(json.dumps(report,indent=2)+"\n")

class Slide(unittest.TestCase):
    def test_id6_offset(self):
        rows,meta=pose.convert(*synthetic(False,2.))
        self.assertTrue(meta["offline_only"])
        for r in rows:
            self.assertEqual(set(r),set(pose.COLUMNS))
            self.assertLess(abs(r["yaw_cw_deg"]-2),.001)
            self.assertLess(abs(r["y_mm"]-500),.001)
            t=(r["sample_ns"]-T0)/1.e9
            self.assertLess(abs(r["x_mm"]-(350+min(420,max(0.,(t-1)*120)))),.001)
            self.assertGreater(r["ready_ns"],r["sample_ns"])
            self.assertEqual(r["uncertainty_ms"],.5)
    def test_independent_clocks(self):
        rows,m=pose.convert(*synthetic(True,0.,range(160,170)))
        self.assertEqual(m["clock"]["transitions"],6)
        self.assertEqual(m["unavailable_frames"],10)
        self.assertGreater(m["max_gap_including_endpoints_ms"],180)
        self.assertLess(m["max_uncertainty_ms"],60)
        self.assertTrue(all(r["ready_ns"]>r["sample_ns"] for r in rows))
        for r in rows:
            t=(r["sample_ns"]-T0)/1.e9
            self.assertLess(abs(r["x_mm"]-(350+min(420,max(0.,(t-1)*120)))),r["uncertainty_ms"]*.120+.01)
    def test_invalid_log(self):
        for k in ("other_boot","marker","session","light","setup","tag","empty","thresholds"):
            a,b,c,d=synthetic(k in ("light","thresholds"))
            if k=="other_boot":b["boot"]="other"
            elif k=="marker":b["events"][0]["corners"]["4"]=b["events"][0]["corners"]["6"]
            elif k=="session":a["run_id"]="other"
            elif k=="light":a["frames"][0]["level"]=None
            elif k=="setup":a["setup"]="wrong"
            elif k=="empty":a["frames"]=[]
            elif k=="thresholds":d["sync"]["overhead_levels"]=[None,None]
            else:d["id6"]["offset_forward_right_mm"][1]=161
            with self.assertRaises(ValueError):pose.convert(a,b,c,d)
    def test_mechanical(self):
        data=read("inspection.json")
        self.assertEqual(len(data["printed"]),8)
        self.assertEqual(data["dynamic"]["guide_mm"],420)
        for k,p in data["printed"].items():
            self.assertTrue(p["wt"] and p["connected"] and max(p["STL_mm"])<180)
            for folder in ("step","stl"):self.assertTrue((HERE/folder/f"{k}.{folder}").is_file())
        for key in ("single","seam","reference"):self.assertTrue((HERE/(key+".step")).is_file())
        for key in ("single","seam","single_guided"):
            self.assertGreater(min(x["static_support_margin_mm"] for x in data[key]["estimates"]),25)
        self.assertEqual(data["reference"]["unpressed_gap_mm"],1)
        self.assertEqual(data["reference"]["full_gap_mm"],1.55)
        self.assertEqual(data["camera_mount"]["tag_mm"],[4,161,6])
    def test_sight(self):
        r=read("sight.json")
        for k in ("A","AB"):
            self.assertEqual(r[k]["visible_markers"],15)
            self.assertAlmostEqual(r[k]["contact_minimum_pct"],r["stock_D54"]["contact_minimum_pct"],places=2)
            self.assertGreater(r[k]["loaded_minimum_pct"],94)
            self.assertLess(r[k]["lost_vs_stock_test_zone_mm2"],.01)
        self.assertEqual(r["AB_front31"]["loaded_minimum_pct"],0)
        with (HERE/"sight.csv").open(encoding="utf8") as f:
            self.assertEqual(len(list(csv.DictReader(f))),126)
    def test_motion_labels(self):
        from hardware_v3.near_touch_io.audit import digest,offline_world
        data=synthetic(False,0.,range(160,170))
        rows,_=pose.convert(*data)
        session=data[0]
        frames=[]
        # A stationary disc is approached, then it moves with the plate.
        for t,x in [(1,480.5),(2.75,270.5),(3,240.5),(4,180.5),(5,180.5)]:
            frames.append(dict(sensor_ns=T0+round(t*1.e9),current=[dict(track=1,x_mm=x,y_left_mm=72.)]))
        report=dict(source="synthetic",run_id=session["run_id"],input_sha256=digest(session),visual_frames=frames)
        values=offline_world(session,report,rows)
        self.assertTrue(values["offline_only"])
        self.assertEqual(values["unbracketed"],1)
        for row,x in zip(values["detections_at_reference_pose"],(830.5,830.5,890.5,950.5)):
            self.assertLess(abs(row["audit_world_x_mm"]-x),.15)
            self.assertLess(abs(row["audit_world_y_mm"]-428),.01)
    def test_templates(self):
        from xml.etree import ElementTree as ET
        for i in (1,2):
            svg=ET.parse(HERE/f"rail_{i}.svg").getroot()
            self.assertEqual(svg.attrib["width"],"297mm")
            self.assertEqual(svg.attrib["viewBox"],"0 0 297 210")
        with (HERE/"seam_cases.csv").open(encoding="utf8") as f:
            cases={int(row["y_left_mm"]):row for row in csv.DictReader(f)}
        self.assertEqual(cases[5]["possible_on_both"],"True")
        self.assertEqual(cases[6]["possible_on_both"],"False")
        with (HERE/"trial_plan.csv").open(encoding="utf8") as f:
            plans=list(csv.reader(f))
        self.assertEqual(len(plans),14)
        self.assertEqual(len(set(map(len,plans))),1)

if __name__=="__main__":
    if "--dryrun" in sys.argv:dryrun()
    else:unittest.main()
