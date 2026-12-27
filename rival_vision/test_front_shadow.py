"""Native front frames and primary pairs. Synthetic clock, real detectors, no devices."""
from copy import copy, deepcopy
import json

import cv2
import pytest

from hardware_v3.rival.tracker import RivalTracker
from .closed_loop import models, synthetic
from .crossing import OWN, path
from .front_probe import FrontProbe
from .front_shadow import FrontShadow
from .scenes import scene


MS = 1_000_000


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    cv2.setNumThreads(1)
    _,*config = synthetic(tmp_path_factory.mktemp("front_shadow"))
    with models() as root:
        yield (*config,root)


class Feed:
    def __init__(self, rig, **kw):
        self.start = self.now = 1_000*MS
        self.live = FrontShadow(*rig, team="red", golden=True, timed_gold=True,
                                synthetic_clock=lambda:self.now, **kw)
        self.live.begin()
        self.pose(0)
        assert self.live.poll()

    def at(self, ms):
        return self.start+ms*MS

    def advance(self, ms):
        assert self.now <= self.at(ms)
        self.now = self.at(ms)

    def pose(self, ms, x=450.):
        self.advance(ms)
        assert self.live.pose(self.now,x,1000.,0.)

    def sample(self, ms, cam="front"):
        # Use exactly the rendered stationary-camera branch of cross_drive.
        # Only the image buffer, three native timestamps and measured ego pose
        # are offered to the observer.
        x,y = path("return",475,ms/1000)
        im = (scene(726161,target=True,pose=(x-OWN[0]-116.,y-OWN[1],0.))[0]
              if cam == "front" else scene(726166,target=False,pose=(310.,0.,0.))[0])
        event = dict(camera=cam,sensor_ns=self.at(ms),
                     received_ns=self.at(ms+5),copied_ns=self.at(ms+10))
        return event,self.live.profiles[cam],im

    def pair(self, ms):
        self.pose(ms)
        self.advance(ms+10)
        for cam in ("front","rear"):
            assert self.live.image(*self.sample(ms,cam))

    def extra(self, ms):
        self.pose(ms)
        self.advance(ms+10)
        assert self.live.front(*self.sample(ms))


def test_exposure_pose_and_real_onnx_confirmation_reaches_policy_only_through_pair(rig):
    f = Feed(rig)
    live = f.live
    f.pose(150)
    assert live.poll()
    f.pose(200)
    f.advance(210)
    event,profile,pixels = f.sample(200)
    # Compare against the original FrontProbe with a known synthetic completion.
    ref = copy(live.stack)
    ref.tracker = deepcopy(ref.tracker)
    expected = FrontProbe(ref,live.maps).consume(pixels,.20,.21,live.poses)
    assert live.front(event,profile,pixels)
    pixels.fill(0)
    assert live.process() and not live.process()
    first, = live.front_events
    assert first["state"] == expected["state"] and first["state"]["hits"] == 1
    assert first["detections"] == 1 and not first["internal_fix"] and live.mail is None
    assert first["detected_ns"] == first["update_ns"] == first["done_ns"] == f.at(210)
    assert live.stack.tracker.last_packet == -1.
    f.pose(300)
    assert live.poll() and live.rows[-1]["observation"] is None
    f.pair(350)
    assert live.process()
    f.pose(450)
    assert live.poll()
    result = live.finish()
    row = result["rows"][-2]
    assert row["observation"]["fix"]["time_s"] == .35
    assert row["policy_use"]["fix"]["exposure_ns"] == f.at(350)
    assert row["gold_clock"]["used_s"] == .35
    assert result["fresh"] == result["fixes"] == 1
    assert result["sent_frames"] == 0 and result["shadow_only"]
    assert result["front_shadow"]["events"] == [first]
    json.dumps(result,allow_nan=False)


def test_unpaired_fix_cannot_create_or_replace_a_primary_observation(rig):
    f = Feed(rig,alternate=True)
    live = f.live
    f.pair(50)
    assert live.process()
    original = live.mail
    assert original and original[1]["fix"] is None
    for t in (200,350):
        f.extra(t)
        assert live.process()
        assert live.mail is original and live.stack.tracker.last_packet == .05
    assert live.front_events[-1]["internal_fix"]
    assert all(not e["published"] for e in live.front_events)
    assert live.poll() and live.rows[-1]["observation"] is None  # old mail expired
    assert live.finish()["fixes"] == 0


def test_explicit_phase_split_interpolation_and_single_slot(rig):
    f = Feed(rig,pair_offset_ms=50)
    live = f.live
    f.pair(50)
    assert live.process()
    f.advance(110)
    assert live.image(*f.sample(100))
    assert not live.image(*f.sample(100,"rear"))
    f.pose(125,440.)
    f.advance(160)
    assert live.image(*f.sample(150))
    assert not live.process()
    f.pose(175,460.)
    assert live.process()
    f.pair(200)
    assert live.process()
    assert live.stack.tracker.last_packet == .2
    out = live.finish()
    a,b = out["front_shadow"]["events"]
    assert a["outcome"] == "superseded" and "begin_ns" not in a
    assert b["outcome"] == "updated" and b["waited_for_pose"]
    assert b["pose_lo_ns"] == f.at(125) and b["pose_hi_ns"] == b["latest_pose_ns"] == f.at(175)
    assert b["pose"] == pytest.approx([450.,1000.,0.])
    assert out["counters"]["processed"] == 2 and out["counters"]["front_split_rear_skipped"] == 1


def test_primary_priority_duplicate_and_missing_pose(rig):
    f = Feed(rig)
    live = f.live
    with pytest.raises(ValueError,match="frame clock"):
        live.front(*f.sample(100))
    f.extra(100)
    with pytest.raises(ValueError,match="duplicate"):
        live.image(*f.sample(100))
    f.pair(200)
    with pytest.raises(ValueError,match="duplicate"):
        live.front(*f.sample(200))
    assert live.process() and live.stats["processed"] == 1
    assert live.front_events[0]["outcome"] == "pair_priority"
    f.advance(360)
    assert live.front(*f.sample(350))
    f.pose(400)
    assert not live.process()  # 200 ms gap cannot bracket the exposure
    f.advance(650)
    assert not live.process()
    assert live.front_events[-1]["outcome"] == "expired"
    assert live.front_events[-1]["waited_for_pose"]
    f.extra(700)
    assert live.finish()["front_shadow"]["events"][-1]["outcome"] == "closed"
    assert not live.front(*f.sample(700))


def test_primary_arrival_during_detector_discards_probe_and_processes_pair(rig,monkeypatch):
    f = Feed(rig)
    live = f.live
    f.extra(200)
    detect = live.stack.detector.detect

    def intercept(im,cam,t):
        if cam == "front" and t == .2:
            with pytest.raises(ValueError,match="one vision producer"):
                live.process()
            f.pair(350)
        return detect(im,cam,t)

    monkeypatch.setattr(live.stack.detector,"detect",intercept)
    assert live.process()
    assert live.front_events[-1]["outcome"] == "main_arrived"
    assert live.mail[1]["exposure_ns"] == dict(front=f.at(350),rear=f.at(350))
    assert live.mail[1]["fix"] is None and live.stack.tracker.hits == 1
    assert live.stack.tracker.last == .35
    assert live.finish()["counters"]["processed"] == 1


@pytest.mark.parametrize("stage",["detector","tracker"])
def test_late_work_never_seeds_tracker(rig,monkeypatch,stage):
    f = Feed(rig)
    live = f.live
    f.extra(200)
    obj,name = (live.stack.detector,"detect") if stage=="detector" else (RivalTracker,"update")
    run = getattr(obj,name)

    def expired(*a,**kw):
        result = run(*a,**kw)
        f.advance(500)
        return result

    monkeypatch.setattr(obj,name,expired)
    assert live.process()
    record = live.front_events[-1]
    assert record["outcome"] == "expired" and record["done_ns"] == f.at(500)
    assert ("update_ns" in record) == (stage=="tracker")
    assert live.stack.tracker.hits == 0 and live.stack.tracker.last == -1.
    assert live.mail is None and not live.finish()["fixes"]
