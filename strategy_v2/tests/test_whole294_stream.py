"""Only CPU, source fixtures and in-memory messages. No policy weights or devices."""
from copy import deepcopy
from io import StringIO
import json
import unittest
from unittest.mock import patch
from strategy_v2.portable_runtime import _camera_coverage, _camera_rows
from strategy_v2.portable.belief import BeliefStateCPU
from strategy_v2.whole294_stream import Stream, replay, feed, sample, parse, write, CHANNELS

START = 11_000_000_000_000_001
VIEW = [[1650,850],[2100,850],[2100,1150],[1650,1150]]


def row(t=100, age=40, include=CHANNELS):
    decision = START + t*1_000_000
    origin = decision - age*1_000_000
    trial = dict(schema=1, run_id="s1", boot="bootA", source="synthetic",
                 clock="CLOCK_BOOTTIME", start_ns=START, decision_ns=decision)
    tm = dict(received_ns=origin+1_000_000, ready_ns=origin+2_000_000)
    if "pose" in include:
        trial["pose"] = dict(sample_ns=origin, xy=[1500.,1000.], **tm)
    if "radar" in include:
        trial["radar"] = dict(sample_ns=origin, xy=[2600.,1000.], **tm)
    if "camera" in include:
        hit = dict(x=1780.5,y=1000.,team="white",value=3,last_seen_ns=origin)
        trial["camera"] = dict(sensor_ns=origin, units="mm",frame="field",pieces=[hit],
                                 visible_polygon_mm=deepcopy(VIEW), **tm)
    return trial


class Probe:
    """Use production unpacking, projection mask and belief. Do not select a motion."""
    setting = "observe"

    def __init__(self):
        self.calls = []
        self.resets = 0

    def reset(self, golden):
        assert not golden
        self.resets += 1
        self.last_cam = float("-inf")
        self.last_decision = None
        self.reports = []
        self.released = False
        self.map = BeliefStateCPU(0)

    def command(self, packet, **kw):
        t = kw["elapsed_s"]
        dt = .15 if self.last_decision is None else t-self.last_decision
        self.last_decision = t
        new = kw["new_cam"]
        self.calls.append((deepcopy(packet), kw))
        seen = _camera_rows(packet["pieces"], packet["time_s"], self.last_cam) if new else []
        if new:
            self.last_cam = packet["time_s"]
        car = [*kw["own_xy"], -1.,-1.,0.,0.,0.]
        self.map.update(car,seen,new,dt_control=dt,coverage=_camera_coverage(packet))
        for i,s in enumerate((102.,105.,111.)):
            if s <= t < s+.15:
                self.reports.append(dict(index=i,t=t,executed=0))
        return dict(action="observe")


class TestStream(unittest.TestCase):
    def test_real_timestamp_age_and_visibility(self):
        car = Probe()
        s = Stream(car)
        first = row()
        before = deepcopy(first)
        answer = feed(s, first)
        self.assertEqual(before,first)
        meta = answer["evidence"]["channels"]["camera"]
        self.assertEqual(meta["sensor_ns"], START+60_000_000)
        self.assertEqual(meta["age_ns"], 40_000_000)
        packet,fields = car.calls[-1]
        self.assertEqual(packet["visible_polygon_mm"],VIEW)
        self.assertEqual(packet["time_s"], .06)
        self.assertAlmostEqual(packet["pieces"][0]["age_s"],.04)
        self.assertAlmostEqual(car.map.tracks[0,4],.04)
        self.assertTrue(fields["new_cam"])
        self.assertIsNone(fields["tracker_opponent_vxy"])
        self.assertTrue(_camera_coverage(packet)(1683.5,1000.))
        self.assertFalse(_camera_coverage(packet)(1683.49,1000.))
        # No fresh exposure, no new radar hit.
        held=s.feed(row(250, include=("pose",)))
        self.assertEqual(held["evidence"]["delivered"],dict(new_cam=False,new_radar=False))
        self.assertFalse(car.calls[-1][1]["new_cam"])
        self.assertNotIn("tracker_opponent_xy",car.calls[-1][1])
        self.assertAlmostEqual(car.map.tracks[0,4],.19)

    def test_delayed_consumption_during_initial_loss(self):
        car = Probe()
        s = Stream(car)
        failed=s.feed(row(include=("camera","pose")))
        self.assertEqual(failed["decision_reason"],"radar_timeout")
        self.assertIsNone(failed["evidence"]["delivered"])
        self.assertEqual(len(car.calls),0)
        delivered=s.feed(row(250,include=("pose","radar")))
        self.assertTrue(delivered["evidence"]["delivered"]["new_cam"])
        self.assertAlmostEqual(car.map.tracks[0,4],.19)
        self.assertEqual(car.resets,2)

    def test_two_full_visible_misses_vs_blind_sector(self):
        for visible,removed in ((VIEW,True),(list(reversed(VIEW)),True),([],False),
                                ([[1750,900],[2200,900],[2200,1100],[1750,1100]],False)):
            car=Probe()
            s=Stream(car)
            s.feed(row())
            for tick in (250,400):
                empty=row(tick)
                empty["camera"].update(pieces=[],visible_polygon_mm=visible)
                s.feed(empty)
            self.assertEqual(bool(car.map.tracks[0,4]<0),removed)

    def test_exposure_and_receive_order(self):
        cases = (("sensor_ns", START-1), ("sensor_ns", START+62_000_000),
                 ("received_ns", START+64_000_000), ("ready_ns",START+100_000_001),
                 ("sensor_ns", True),("sensor_ns", float(START)))
        for key,value in cases:
            a = row()
            a["camera"][key] = value
            with self.assertRaises(ValueError):
                replay(Probe(), [a])
        for key in ("ready_ns","sensor_ns","received_ns","visible_polygon_mm"):
            a = row()
            del a["camera"][key]
            with self.assertRaises(ValueError):
                replay(Probe(), [a])

    def test_batch_rejects_before_any_commit(self):
        car = Probe()
        s = Stream(car)
        s.feed(row())
        error=row(250)
        error["radar"]["xy"]=[900,4000]
        with self.assertRaises(ValueError):
            s.feed(error)
        self.assertEqual(len(car.calls),1)
        self.assertEqual(s.feed(row(250))["action"],"observe")
        for key,value in (("clock","MONOTONIC"),("source","pi"),("boot","next"),("run_id","2"),
                          ("start_ns",START+1),("decision_ns",START+250_000_000)):
            m=row(400)
            m[key]=value
            with self.assertRaises(ValueError):
                s.feed(m)
        with self.assertRaises(ValueError):
            s.feed(next(iter(sample("red"))))
        self.assertEqual(len(car.calls),2)

    def test_same_exposure_cannot_be_resent(self):
        for name in CHANNELS:
            a=row(250)
            a[name]=row()[name]
            with self.assertRaises(ValueError):
                replay(Probe(), [row(),a])

    def test_independent_loss_and_recovery(self):
        for key,limit in (("pose",300),("camera",600),("radar",450)):
            # Advance at 150ms with all other channels fresh.
            others = [k for k in CHANNELS if k!=key]
            car = Probe()
            s = Stream(car)
            s.feed(row())
            for t in range(210,60+limit,150):
                self.assertEqual(s.feed(row(t,include=others))["action"],"observe")
            result=s.feed(row(60+limit,include=others))
            self.assertEqual(result["decision_reason"],key+"_timeout")
            self.assertEqual((result["vx_m_s"],result["vy_m_s"]),(0.,0.))
            self.assertEqual(s.feed(row(210+limit))["action"],"observe")
            self.assertEqual(car.resets,2)

    def test_explicit_loss_immediate_and_no_recycling(self):
        for name in CHANNELS:
            m=row(200)
            m[name]=None
            z=replay(Probe(),[row(),m,row(350)])
            self.assertEqual(z["stops"],[[.2,name+"_timeout"]])
            self.assertEqual(z["stop_evidence"][0]["lost"],[name])
        car=Probe()
        s=Stream(car)
        s.feed(row())
        m=row(180,include=())
        m["pose"]=None
        s.feed(m)
        # Recovery cannot make an already consumed image into a new observation.
        self.assertEqual(s.feed(row(250,include=("pose",)))["decision_reason"],"camera_timeout")
        self.assertEqual(len(car.calls),1)

    def test_bad_coverage_and_mixed_origins(self):
        for xy in ([[1,1],[2,2]], [[1,1],[2,2],[3,3]], [*VIEW,VIEW[0]],
                   [[0,0],[10,0],[3,3],[10,10],[0,10]],[[0,0],[10,10],[0,10],[10,0]]):
            a=row()
            a["camera"]["visible_polygon_mm"]=xy
            with self.assertRaises(ValueError):
                replay(Probe(), [a])
        for key,val in (("last_seen_ns",START),("observed",False),("x",float("nan")),
                        ("age_s",.03),("misses",1),("team_confidence",1.5)):
            a=row()
            a["camera"]["pieces"][0][key]=val
            with self.assertRaises(ValueError):
                replay(Probe(), [a])

    def test_expiration_control_and_end(self):
        z=replay(Probe(),[row(),row(560),row(710),row(120_000)])
        self.assertEqual([x[1] for x in z["stops"]],["control_timeout","end"])
        self.assertEqual(z["session"]["clock"],"CLOCK_BOOTTIME")
        with self.assertRaises(ValueError):
            replay(Probe(),[])
        car=Probe()
        car.setting="reserve"
        with self.assertRaises(ValueError):
            Stream(car)

    def test_roundtrip_evidence(self):
        strict=row(102_050)
        car=Probe()
        report=replay(car,parse(StringIO(json.dumps(strict)+"\n")))
        self.assertEqual(report["missed"],[105,111])
        self.assertEqual(report["windows"][0]["evidence"]["decision_ns"],strict["decision_ns"])
        self.assertEqual(report["windows"][0]["ages"]["camera"],.04)
        with patch("pathlib.Path.open") as opener:
            write("unused.jsonl",[report])
            self.assertEqual(opener.call_args.args,("x",))
            text=opener.return_value.__enter__.return_value.write.call_args.args[0]
            self.assertEqual(json.loads(text),report)
        for bad in ("{", '{"tick":0,"tick":0}', '{"tick":NaN}'):
            with self.assertRaises(ValueError):
                list(parse(StringIO(bad)))

    def test_seconds_compatibility(self):
        for team in ("red","white"):
            for key in (None,*CHANNELS):
                p=Probe()
                result=replay(p,sample(team,key))
                self.assertEqual(result["records"],800)
                self.assertEqual(result["session"]["source"],"legacy")
                self.assertTrue(result["observation_only"])
                self.assertEqual(p.calls[0][0]["visible_polygon_mm"],[])
                self.assertAlmostEqual(p.calls[0][0]["pieces"][0]["age_s"],.04)
                self.assertEqual({s[1] for s in result["stops"]},{key+"_timeout"} if key else set())
        frame=next(sample("red"))
        frame["camera"]["visible_polygon_mm"]=VIEW
        p=Probe()
        replay(p,[frame])
        self.assertEqual(p.calls[0][0]["visible_polygon_mm"],VIEW)


if __name__ == "__main__":
    unittest.main()
