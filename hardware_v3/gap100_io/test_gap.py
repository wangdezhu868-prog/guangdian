"""CPU geometry, exposure age, sentinel, and hardware adapter tests."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from strategy_v2.portable.belief import BeliefStateCPU
from .bench import frame,pair,reference,evaluate,CLOCK,FIELDS
from .gap import HERE,single,world,clearance,ideal,cases
from .archive import sight,analyse
from .from_session import convert


C=[1500.,1000.]
DEC=1_000_000_000


def tracks(x=279.5,y=0.,age=.0,confidence=1.,team=1):
    z=np.zeros((32,6),np.float32)
    z[:,4]=-1.
    z[0]=[1500.+x,1000.+y,team,5.,age,confidence]
    return z


def sample():
    return dict(zip(FIELDS,["test","synthetic","F-C-085",0,1,0,265.5,0.,67.,147.,147.,1.,3.]))


def log():
    t=DEC-30_000_000
    return frame(run_id="test",source="synthetic",case_id="F-C-085",side=0,heading_quarters=0,tick=20,
       sensor_ns=t,received_ns=t+1_000_000,ready_ns=t+20_000_000,decision_ns=DEC,new_cam=True,
       car_mm=C,tracks=tracks(265.5,age=.03),track_sensor_ns=[t]+[None]*31)


class GapTests(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory(dir=HERE)
        self.addCleanup(d.cleanup)
        self.sheet=Path(d.name)/"test.csv"
        self.log=Path(d.name)/"frames.jsonl"

    def ref(self,**kw):
        q=sample();q.update(**kw)
        with self.sheet.open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=FIELDS)
            w.writeheader();w.writerow(q)
        return reference(self.sheet)[q["run_id"]]

    def test_reference_symmetry_sign_and_corners(self):
        self.assertEqual(len(cases()),576)
        self.assertEqual(ideal()["off_boundary"],4224)
        self.assertAlmostEqual(float(clearance([147,147])),-33.5)
        self.assertAlmostEqual(float(clearance([147+80.1,147+106.8])),100.)
        for s in (0,1):
            for k,guess in enumerate(((250,-25),(25,250),(-250,25),(-25,-250))):
                np.testing.assert_allclose(world([250,25],k),guess)
                z=tracks(*guess,team=1-s)
                z[0,:2]+=[620,-304]
                self.assertEqual(single(s,[2120,696],z)["gap"],69.5)

    def test_age_and_confidence_boundaries(self):
        for age,score,other in ((.6,.60,True),(.61,1.,False),(-1,1.,False),(.3,.599,False)):
            f=single(0,C,tracks(age=age,confidence=score))
            self.assertEqual(bool(f["found"]),other)
            self.assertEqual(float(f["gap"]),99 if other else 900)
        f=single(0,C,tracks(x=1200.))
        self.assertTrue(f["found"] and f["gap"]==900)
        for t in [0,-1]:self.assertFalse(single(0,C,tracks(team=t))["found"])
        self.assertEqual(single(0,C,tracks(x=280.5))["gap"],100.)

    def test_four_timestamps_and_slot_origins(self):
        r=self.ref()
        for key in ("sensor_ns","received_ns","ready_ns","decision_ns","track_sensor_ns"):
            f=log();del f[key]
            with self.assertRaises(ValueError):pair(r,f)
        for key,v in (("source","pi"),("clock","wall"),("received_ns",DEC+1),("ready_ns",DEC+1),("side",1)):
            f=log();f[key]=v
            with self.assertRaises(ValueError):pair(r,f)
        f=log();f["track_sensor_ns"][0]=None
        with self.assertRaises(ValueError):pair(r,f)
        with self.assertRaises(ValueError):pair(r,log(),log())

    def test_exact_610ms_and_1ns_before(self):
        r=self.ref()
        f=log();f["tracks"][0][4]=.60
        for age,result in ((609_999_999,"consistent"),(610_000_000,"age_gate_conflict")):
            f["track_sensor_ns"][0]=DEC-age
            a=pair(r,f)
            self.assertEqual(a["status"],result)
            self.assertTrue(a["raw_feature_lt100"])
        self.assertEqual(np.float32(.60)+np.float32(.010),np.float32(.61))
        f["tracks"][0][4]=.61
        self.assertEqual(pair(r,f)["status"],"stale_track")

    def test_nonzero_latency_can_be_fresh(self):
        r=self.ref()
        f=log()
        self.assertFalse(pair(r,f)["history_only"])
        self.assertFalse(pair(r,f)["model_zero_age_near"])
        f["new_cam"]=False
        self.assertTrue(pair(r,f)["history_only"])

    def test_existing_belief_memory(self):
        bot=BeliefStateCPU(0)
        car=np.array([1500,1000,-1,-1,0,0,0],np.float32)
        bot.update(car,[[1779.5,1000.,1.,5.]],True)
        path=[single(0,C,bot.tracks)["gap"]]
        for _ in range(5):
            bot.update(car,[],False)
            path.append(single(0,C,bot.tracks)["gap"])
        self.assertEqual(path,[99]*5+[900])
        bot.reset()
        bot.update(car,[[1779.5,1000.,1.,5.]],True)
        for _ in range(2):bot.update(car,[],True,coverage=lambda x,y:True)
        self.assertFalse(single(0,C,bot.tracks)["found"])

    def test_unknown_and_mixed_sign(self):
        s=self.ref()
        for name,change in (("stale_track",dict(age=.8)),("low_confidence",dict(confidence=.1)),
                            ("unknown_team",dict(team=-1)),("wrong_team",dict(team=0))):
            f=log();f["tracks"]=tracks(**change).tolist()
            if name=="stale_track":f["track_sensor_ns"][0]=DEC-800_000_000
            self.assertEqual(pair(s,f)["status"],name)
        f=log();f["tracks"][0][1]+=20
        self.assertEqual(pair(s,f)["status"],"outside_error_budget")
        s=self.ref(case_id="F-C-100",x_forward_mm=280.5)
        f=log();f["case_id"]=s["case_id"];f["tracks"][0][0]+=15
        self.assertEqual(pair(s,f)["status"],"uncertain")

    def test_csv_and_source_rejection(self):
        self.ref()
        self.log.write_text(json.dumps(log())+"\n",encoding="utf8")
        self.assertEqual(evaluate(self.sheet,self.log)["status"],{"consistent":1})
        self.ref(source="pi")
        with self.assertRaises(ValueError):evaluate(self.sheet,self.log)
        self.log.write_text("",encoding="utf8")
        with self.assertRaises(ValueError):evaluate(self.sheet,self.log)

    def test_mount_sight(self):
        d=np.array([[[280.,0],[280.,120.],[280.,147.],[300.,500.]]])
        other=np.array([[1100,500]])
        np.testing.assert_array_equal(sight(d,other),[[1,0 if 133*.90040404<120 else 1,0,1]])
        self.assertFalse(sight(d[:,:1],np.array([[185,0]])).any())

    def test_raw_session(self):
        from hardware_v3.near_touch_io.dryrun import session
        obj,_=session()
        s=self.ref(run_id=obj["run_id"],case_id="F-P72-000",x_forward_mm=180.5,y_left_mm=72.,team=0,side=1)
        events=[dict(boot=obj["boot"],run_id=s["run_id"],clock=CLOCK,case_id=s["case_id"],source="synthetic",
                     tick=t,decision_ns=obj["start_ns"]+t*150_000_000) for t in (6,7,8)]
        q=convert(obj,s,events,C)
        self.assertTrue(all(pair(s,x)["status"]=="consistent" for x in q))
        events[0]["boot"]="another boot"
        with self.assertRaises(ValueError):convert(obj,s,events,C)

    def test_replay(self):
        rows,summary=analyse()
        self.assertEqual(len(rows),960)
        self.assertLess(summary["max_math_residual_mm"],.001)
        self.assertEqual(summary["groups"]["vision"]["all"]["feature_near"],113)
        for name,g in summary["groups"].items():
            q=g["all"]
            self.assertEqual(q["isolated_conf_only_10ms_near"],q["feature_near"])
            self.assertEqual(q["switches_from_conf_on_top_of_age"],0)
            self.assertEqual(q["isolated_age_only_10ms_near"],q["near_after_extra_age_ms"]["10"])


if __name__=="__main__":unittest.main()
