"""Raw-clock contracts. No detector, camera, controller or simulator required."""
from copy import deepcopy
from pathlib import Path
import unittest

from . import lane_open, lane_shadow as diag

MS = diag.MS
START = 9_007_199_254_740_993  # Do not convert absolute stamps through float.
ARCHIVE = (Path(__file__).parent / "results/phase/matches" /
           "8130000_415_continue_watch_fixed_nominal_host.json.gz")


def recording(gaps=(50*MS,)*3):
    """Pi log shape and jittered clock only, not actual camera data."""
    t = START+50*MS+347
    rows,events,probes = [],[],[]
    for i in range(4):
        if i:
            t += gaps[i-1]
        paired = i in (0,3)
        ready = t+(35 if paired else 15)*MS
        if paired:
            tick = START+(150 if not i else 300)*MS+837
            exposure = dict(front=t,rear=t-2*MS)
            obs = dict(exposure_ns=exposure,begin_ns=t+4*MS,ready_ns=ready)
            use = dict(exposure_ns=dict(exposure),ready_ns=ready,delivered_ns=tick)
            rows.append(dict(tick_ns=tick,observation=obs,policy_use=dict(camera=use)))
        else:
            probes.append(dict(sensor_ns=t,done_ns=ready,outcome="updated"))
        hit = dict(score=.7,box=[180+6*i,40,320,130])
        events.append(dict(sensor_ns=t,begin_ns=ready,done_ns=ready+4*MS,
                           paired=paired,proposal=hit,ms=-1))
    rows.append(dict(tick_ns=START+400*MS,observation=None,reason="end"))
    return dict(source="pi",start_ns=START,phase_ms=0,sent_frames=0,shadow_only=True,
                rows=rows,front_shadow=dict(events=probes),edge_shadow=dict(events=events))


def last(trace, **kwargs):
    return diag.analyze(trace,**kwargs)["rows"][-1]


class TestLaneShadow(unittest.TestCase):
    def test_matches_reference_on_nominal_grid(self):
        trace = recording()
        before = deepcopy(trace)
        result = diag.analyze(trace)
        self.assertEqual(before,trace)
        self.assertEqual(result["counts"],{"observed":1,"missing":1})
        row = result["rows"][-1]
        group = [(i*50,e["proposal"]) for i,e in enumerate(trace["edge_shadow"]["events"])]
        expected = lane_open.measure(group,1)
        self.assertEqual({k:row[k] for k in expected},expected)
        self.assertTrue(row["inner"]["outward"])
        self.assertFalse(row["center"]["outward"])
        self.assertEqual(row["sensor_ns"][0],START+50*MS+347)
        for key in ("still","stationary","clear","release","action","skill"):
            self.assertNotIn(key,row)

    def test_mirror_timestamps_and_jitter(self):
        trace = recording((50*MS+400_000,)*3)
        for e in trace["edge_shadow"]["events"]:
            x,y,_,b = e["proposal"]["box"]
            e["proposal"]["box"] = [0,y,320-x,b]
        row = last(trace)
        self.assertEqual((row["state"],row["side"]),("observed",-1))
        self.assertEqual(row["inner"]["slope"],round(6000/50.4,3))
        self.assertEqual(last(trace,jitter_ms=0)["reason"],"cadence")
        self.assertEqual(last(recording((40*MS,60*MS,50*MS)))["state"],"observed")
        self.assertEqual(last(recording((40*MS-1,60*MS,50*MS)))["reason"],"cadence")

    def test_unavailable_main_no_retroactive_repair(self):
        for i in (0,1):
            trace = recording()
            e = trace["edge_shadow"]["events"][i*3]
            e["done_ns"] = trace["rows"][i]["tick_ns"]
            self.assertEqual(last(trace)["state"],"observed")
            e["done_ns"] += 1
            e["proposal"] = {"future":"must not inspect"}
            result = diag.analyze(trace)
            self.assertEqual(result["rows"][i]["state"],"pending")
            self.assertNotIn("side_done_ns",result["rows"][i])
            self.assertNotIn("observed",result["counts"])
            trace["edge_shadow"]["events"].remove(e)
            self.assertEqual(diag.analyze(trace),result)

    def test_probe_cannot_be_main_or_add_a_fifth_chance(self):
        trace = recording()
        events = trace["edge_shadow"]["events"]
        events[-1]["paired"] = False
        self.assertEqual(last(trace)["reason"],"main_side_unavailable")
        events[-1]["paired"] = True
        events.insert(1,dict(events[1],proposal=None))
        self.assertEqual(last(trace)["reason"],"intermediate_sequence")
        events.pop(1)
        events[1]["paired"] = True
        self.assertEqual(last(trace)["reason"],"intermediate_sequence")

    def test_late_and_dropped_intermediates(self):
        trace = recording()
        e = trace["edge_shadow"]["events"][1]
        e["done_ns"] = trace["rows"][1]["tick_ns"]+1
        e["proposal"] = {"future":"must not inspect"}
        result = last(trace)
        self.assertEqual(result["state"],"pending")
        trace["edge_shadow"]["events"].remove(e)
        self.assertEqual(last(trace),result)
        trace = recording()
        trace["front_shadow"]["events"][0]["outcome"] = "main_arrived"
        self.assertEqual(last(trace)["reason"],"uncommitted_probe")

    def test_no_low_score_or_mixed_sides(self):
        for hit in (None,dict(score=.19,box=[185,40,320,130]),
                    dict(score=1.,box=[0,40,112,130]),dict(score=.9,box=[159,40,320,130])):
            trace = recording()
            trace["edge_shadow"]["events"][2]["proposal"] = hit
            self.assertEqual(last(trace)["state"],"missing")
        self.assertEqual(last(recording(),cut=.75)["reason"],"main_rejected")

    def test_exposure_and_actual_first_use(self):
        trace = recording()
        row = trace["rows"][1]
        row["policy_use"]["camera"]["exposure_ns"]["front"] += 1
        with self.assertRaisesRegex(ValueError,"exposure mismatch"):
            diag.analyze(trace)
        trace = recording()
        use = trace["rows"][1].pop("policy_use")
        self.assertEqual(last(trace)["reason"],"unused_main")
        trace["rows"].insert(2,dict(tick_ns=START+320*MS,observation=None,policy_use=use))
        self.assertEqual(last(trace)["reason"],"delayed_old_or_skewed_main")
        trace = recording()
        for key in (trace["rows"][1]["observation"],trace["rows"][1]["policy_use"]["camera"]):
            key["exposure_ns"]["rear"] -= 34*MS
        self.assertEqual(last(trace)["reason"],"delayed_old_or_skewed_main")

    def test_invalid_clock_and_non_shadow(self):
        trace = recording()
        trace["sent_frames"] = 1
        with self.assertRaises(ValueError):
            diag.analyze(trace)
        trace = recording()
        trace["edge_shadow"]["events"][1]["begin_ns"] -= 20*MS
        with self.assertRaisesRegex(ValueError,"edge clock"):
            diag.analyze(trace)
        with self.assertRaises(ValueError):
            diag.analyze(recording(),jitter_ms=25)

    def test_archived_synthetic_trace_prefix(self):
        data = diag.read(ARCHIVE)
        report = diag.analyze(data)
        trace = data["trace"]
        self.assertEqual(report,diag.analyze(trace))
        cue = next(r for r in report["rows"] if r["at_ms"]==1050)
        tick = cue["tick_ns"]
        self.assertEqual(cue["sensor_ns"],[trace["start_ns"]+t*MS for t in (800,850,900,950)])
        self.assertTrue(cue["inner"]["outward"])
        self.assertFalse(cue["center"]["outward"])
        trace["rows"] = [r for r in trace["rows"] if r["tick_ns"]<=tick]
        for key in ("edge_shadow","front_shadow"):
            trace[key]["events"] = [e for e in trace[key]["events"] if e["done_ns"]<=tick]
        self.assertEqual(diag.analyze(trace)["rows"],
                         [r for r in report["rows"] if r["tick_ns"]<=tick])
