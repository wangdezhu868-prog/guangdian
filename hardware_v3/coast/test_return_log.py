"""Isolated log tests. No camera, serial, ONNX session or simulator."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hardware_v3.coast import return_log as log
from hardware_v3.coast import return_target as rt

MS = log.MS
START = 9_007_199_254_740_993
CONTACT = (Path(__file__).resolve().parents[2] /
           "rival_vision/results/consumption/contact_red.json")


def pair(t,x=1000.,*,skew=0,epoch=1,alternate=False):
    times = dict(front=t/1e9,rear=(t+skew)/1e9)
    hits = [dict(x=x,y=1140.,view="rear",last_seen=times["rear"],id=946,kind="rook")]
    packet = dict(views=["front","rear"],time_s=max(times.values()),
                  pieces=hits,units="mm",frame="field")
    if alternate:
        packet["chess_views"] = ["rear"]
    else:
        hits.append(dict(x=500.,y=890.,view="front",last_seen=times["front"],id=204))
    return epoch,packet,[dict(opponent="not evidence")],times


def pose(t):
    return np.array([640.,1000.,-180.])


def test_long_range_replays_identical_centres_with_explicit_limit():
    batches = [sample(50*MS,x=1320.),sample(100*MS,x=1220.)]
    a = log.analyze(batches)
    b = log.analyze(batches,max_x_mm=3000.)
    assert a["rows"][1]["methods"]["track"]["reason"]=="outside_candidate_gate"
    assert b["rows"][1]["methods"]["track"]["side"]==1
    with pytest.raises(ValueError):
        log.analyze(batches,max_x_mm=float("nan"))


def sample(t=50*MS,x=1000.,*,lag=85*MS,at=pose,**kw):
    return log.from_batch(pair(t,x,**kw),at,source="synthetic",start_ns=START,
                          ready_ns=START+t+lag)


def test_direct_tap_matches_four_selectors_and_only_coordinates_survive():
    samples = [sample(),sample(100*MS,940.)]
    copy = deepcopy(samples)
    result = log.analyze(samples)
    assert samples==copy and result["counts"]=={"evaluated":2}
    assert "rook" not in json.dumps(samples) and "opponent" not in json.dumps(samples)
    assert "id" not in samples[0]["images"]["rear"]
    for method in rt.METHODS:
        selector = rt.Selector(method)
        for row,t,x in zip(result["rows"],(50,100),(1000.,940.)):
            frame = rt.Frame.from_centres(t,t+85,[640.,1000.],[(x,1140.),(500.,890.)])
            expected = selector.step(frame)
            actual = row["methods"][method]
            assert actual["side"]==(expected and expected["side"])
            if expected:
                assert actual["xy"]==expected["xy"]
    first,second = result["rows"]
    assert first["methods"]["track"]["reason"]=="no_previous_detections"
    assert second["methods"]["near"]["side"]==-1
    assert second["methods"]["track"]["side"]==1
    assert second["methods"]["track"]["previous_xy"]==[1000.,1140.]
    assert log.analyze(samples[:1])["rows"]==[first]


def test_independent_exposure_times_and_positions_never_promote_older_view():
    def moving(t):
        return 600.+t*1000.,1000.,180.
    rows = log.analyze([sample(skew=20*MS,at=moving),
                        sample(100*MS,935.,skew=20*MS,at=moving)])["rows"]
    assert [r["views"] for r in rows]==[["front"],["rear"]]*2
    assert [r["pose"][0] for r in rows]==pytest.approx([650.,670.,700.,720.])
    assert [r["age_ms"] for r in rows]==[85.,65.]*2
    assert rows[-1]["methods"]["track"]["previous_xy"]==[1000.,1140.]
    assert rows[0]["capture_ns"]==START+50*MS
    only = log.analyze([sample(skew=20*MS,alternate=True)])["rows"]
    assert len(only)==1 and only[0]["views"]==["rear"] and only[0]["age_ms"]==65.


def test_real_ns_expiry_and_frame_interval_before_ms_quantization():
    t = 50*MS+347
    assert log.analyze([sample(t,lag=150*MS)])["counts"]=={"evaluated":1}
    assert log.analyze([sample(t,lag=150*MS+1)])["counts"]=={"stale_at_ready":1}
    r = log.analyze([sample(t),sample(t+150*MS+1,930.)])["rows"][-1]
    assert r["methods"]["track"]["reason"]=="no_previous_detections"
    assert log.analyze([sample(skew=35*MS+1)])["counts"]=={"pair_skew":2}


def test_no_backfill_generation_or_facing_guess():
    for at,reason in ((lambda t:None,"missing_or_inconsistent_pose"),
                      (lambda t:(640.,1000.,0.),"not_facing_west")):
        rows = log.analyze([sample(),sample(100*MS,960.,at=at),sample(150*MS,910.)])["rows"]
        assert rows[1]["rejection"]==reason
        assert all(item["side"] is None for item in rows[1]["methods"].values())
        assert rows[-1]["methods"]["track"]["side"] is None
    changed = log.analyze([sample(),sample(100*MS,940.,epoch=2)])
    assert changed["rows"][-1]["methods"]["track"]["side"] is None
    with pytest.raises(ValueError,match="reused"):
        log.analyze([sample(),sample()])


@pytest.mark.parametrize("missing",["last_seen","view"])
def test_no_stale_attribution_or_origin_inference(missing):
    batch = pair(50*MS)
    opts = dict(start_ns=START,ready_ns=START+100*MS,source="synthetic")
    with pytest.raises(ValueError):
        log.from_batch(batch,pose,**dict(opts,source=None))
    batch[1]["pieces"][0].pop(missing)
    with pytest.raises(ValueError,match="unattributed"):
        log.from_batch(batch,pose,**opts)
    with pytest.raises(ValueError,match="counts lack"):
        log.analyze(dict(shadow_only=True,sent_frames=0,rows=[]))


def test_sensor_stage_is_distinct_from_ready_and_delivery():
    class Stack:
        generation = 1
        def infer(self,frames,pose_at,*,pool=None):
            return batch
    batch = pair(50*MS)
    live = SimpleNamespace(stack=Stack(),car=SimpleNamespace(setting="observe"),closed=False,
                           source="synthetic",start=START,clock=lambda:START+121*MS)
    with log.capture(live) as tap:
        assert live.stack.infer({},pose) is batch
    assert "infer" not in vars(live.stack)
    obs = dict(exposure_ns=dict.fromkeys(log.CAMERAS,START+50*MS),pieces=2,
               begin_ns=START+60*MS,ready_ns=START+135*MS,chess_views=["front","rear"])
    record = dict(source="synthetic",clock="synthetic_ns",shadow_only=True,sent_frames=0,
                  start_ns=START,rows=[dict(tick_ns=START+150*MS,observation=obs)])
    archive = tap.finish(record)
    row = log.analyze(json.loads(json.dumps(archive)))["rows"][0]
    assert row["stage"]=="shadow" and row["age_ms"]==85 and row["delivery_age_ms"]==100
    assert row["infer_ns"]==START+121*MS and row["ready_ns"]==START+135*MS
    record["rows"][0]["tick_ns"] = START+200*MS
    assert log.analyze(tap.finish(record))["counts"]=={"evaluated":1}
    record["rows"][0]["tick_ns"] = START+200*MS+1
    assert log.analyze(tap.finish(record))["counts"]=={"stale_at_delivery":1}
    record["rows"] = []
    assert log.analyze(tap.finish(record))["counts"]=={"not_delivered":1}
    record["sent_frames"] = 1
    with pytest.raises(ValueError,match="read-only"):
        tap.finish(record)


def shadow_sample(t,x,delivery=None,*,epoch=1):
    # Two rear detections force both hybrid and track to require motion.
    data = sample(t,x,lag=10*MS,epoch=epoch)
    data["images"]["rear"]["points"].append([870.,900.])
    if delivery is None:
        return dict(data,stage="undelivered")
    return dict(data,stage="shadow",delivered_ns=START+delivery)


def test_only_delivered_history_survives_single_slot_replacement():
    # 20 Hz exposures and 150 ms polls at 70 and 220. At the second
    # poll neither of the two intervening images is in the mailbox.
    a = shadow_sample(50*MS,1000.,70*MS)
    b = shadow_sample(200*MS,940.,220*MS)
    drops = [shadow_sample(t*MS,880.) for t in (100,150)]
    rows = log.analyze([a,*drops,b])["rows"]
    assert [r["rejection"] for r in rows]==[None,"not_delivered","not_delivered",None]
    assert rows[-1]==log.analyze([a,b])["rows"][-1]
    for method in ("track","hybrid"):
        proposal = rows[-1]["methods"][method]
        assert proposal["side"]==1 and proposal["previous_xy"]==[1000.,1140.]
    for later in (shadow_sample(200*MS+1,940.,220*MS),
                  shadow_sample(200*MS,940.,220*MS,epoch=2)):
        stop = log.analyze([a,*drops,later])["rows"][-1]["methods"]
        assert all(stop[k]["side"] is None for k in ("track","hybrid"))


def test_no_later_receipts_or_inference_only_history_in_delivered_path():
    first = shadow_sample(50*MS,1000.,160*MS)
    for tick in (120,160,180):
        # Even the 180 ms receipt would already have replaced the first
        # packet: its ready timestamp is 110 ms, before the 160 ms poll.
        with pytest.raises(ValueError,match="shadow deliveries"):
            log.analyze([first,shadow_sample(100*MS,940.,tick*MS)])
    direct = sample(200*MS,940.)
    with pytest.raises(ValueError,match="mixed inference"):
        log.analyze([first,direct])
    with pytest.raises(ValueError,match="mixed inference"):
        log.analyze([sample(),shadow_sample(200*MS,940.,220*MS)])


@pytest.mark.parametrize("angle",(180.,-180.,179.875,-180.125))
def test_measured_west_yaw_boundary_is_explicit(angle):
    item = sample(at=lambda t:(640.,1000.,angle))
    expected = "evaluated" if abs(angle)==180. else "not_facing_west"
    assert log.analyze([item])["counts"]=={expected:1}
    assert log.analyze([item],yaw_tolerance_deg=.125)["counts"]=={"evaluated":1}


def test_archived_contact_has_clock_evidence_but_faces_east():
    data = json.loads(CONTACT.read_text(encoding="utf8"))
    del data["reference"]
    result = log.analyze(data)
    assert result["source"]=="synthetic"
    assert result["counts"]=={"not_facing_west":17}
    first = result["rows"][0]
    assert first["detections"]==14 and first["age_ms"]==85 and first["delivery_age_ms"]==100
    assert first["infer_ns"] is None
    assert all(v["side"] is None for r in result["rows"] for v in r["methods"].values())
    data["packets"][0]["pieces"].pop()
    with pytest.raises(ValueError,match="different detection"):
        log.analyze(data)
