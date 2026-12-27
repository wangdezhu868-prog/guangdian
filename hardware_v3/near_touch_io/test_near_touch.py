"""Offline fixtures only. No camera, GPIO or motor access."""
from pathlib import Path
import numpy as np
import pytest
from hardware_v3.touch_io.calibrate import read
from hardware_v3.touch_io.dryrun import synthetic
from .heads import fit
from .dryrun import session
from .replay import replay,annotation_template
from .audit import evaluate,offline_world,labels_csv
from .camera import Near,validate_observations


def test_latency_and_future_frames():
    data,_=session(delay_ms=90)
    r=replay(data)
    e=r["events"][0]
    assert e["immediate"]["color"] is None
    later=e["plus_150ms"]
    assert later["color"]=="red" and later["relative_velocity_mm_s"]==pytest.approx([-300.,0.])
    assert later["visual"]["end_ns"]<=later["sample_ns"]-2_000_000
    assert later["visual"]["ready_ns"]<=later["decision_ns"]
    for f in data["frames"]:
        if f["sensor_ns"]>later["sample_ns"]:f["candidates"]=[]
    assert replay(data)["events"][0]==e
    assert all(x["front"] is None and x["field_pads"] is None for x in r["g10"])


@pytest.mark.parametrize("case,reason",[
    ("ambiguous","multiple_candidates"),("wall","no_candidate"),("seam","seam_or_corner"),
    ("corner","seam_or_corner"),("changed","changed_color"),("occluded","occluded_contender"),
    ("palette","palette_disagreement"),("camera_gap","stale_view"),("low_score","weak_color")])
def test_abstain(case,reason):
    o,_=session(case)
    a=replay(o)["events"][0]["plus_150ms"]
    assert a["reason"]==reason and a["color"] is None and a["points"] is None


def test_missing_contact_and_false_attribution_are_reported():
    for case,key in (("weak","abstained_or_missed"),("unseen_pair","false_attribution"),
                     ("wall","correct_unknown"),("two_halves","correct")):
        obj,labels=session(case)
        assert evaluate(obj,replay(obj),labels)["counts"][key]==len(labels)


def test_no_spoofed_front_or_ages():
    obj,_=session("two_halves")
    r=replay(obj,(350.,500.,0.))
    t=r["g10"][6]
    assert not r["motion_authorized"] and not t["masks_complete"]
    assert t["front"] is True and t["field_pads"]==[True,None,None,None]
    a=np.asarray(t["tracks_32x6"])
    assert a.shape==(32,6)
    np.testing.assert_allclose(a[:2,:5],[[530.5,428.,0.,5.,.046],[530.5,572.,1.,5.,.046]])
    assert np.all(a[2:,4]==-1) and np.all(a[2:,5]==0)
    assert all(100<=c["age_ms"]<=180 for c in t["halves"].values())
    assert read(Path(__file__).with_name("g10_example.json"))["tick"]==t


@pytest.mark.parametrize("key",["clock","start_ns","source","complete","setup","calibration_sha256",
                                 "camera_ready","optical_ready","sensor_order","bad_centre"])
def test_refuse_invalid_logs(key):
    obj,_=session()
    if key=="camera_ready":obj["frames"][1]["ready_ns"]=1
    elif key=="optical_ready":obj["events"][1]["ready_ns"]=1
    elif key=="sensor_order":obj["frames"][1]["sensor_ns"]=obj["frames"][0]["sensor_ns"]
    elif key=="bad_centre":obj["frames"][1]["candidates"][0]["x_mm"]=147.
    else:obj[key]=False
    with pytest.raises(ValueError):replay(obj)


def test_foil_and_audit(tmp_path):
    o,labels=session()
    r=replay(o)
    path=tmp_path/"refs.csv"
    annotation_template(o,path)
    refs=labels_csv(path)
    assert len(refs)==1 and int(refs[0]["reference_ns"])==labels[0]["reference_ns"]
    with pytest.raises(ValueError):evaluate(o,r,refs)
    refs[0]["expected"]="red"
    assert evaluate(o,r,refs)["counts"]["correct"]==1
    with pytest.raises(ValueError):evaluate(o,r,refs+refs)
    o["run_id"]="other"
    with pytest.raises(ValueError):evaluate(o,r,refs)


def test_fault_and_single_channel():
    a=synthetic("single",1)
    with pytest.raises(ValueError):fit([a,a])
    with pytest.raises(ValueError):fit([dict(a,stationary=True)])
    obj,_=session("cable")
    r=replay(obj)
    assert r["g10"][-1]["halves"]["1"]["pressed"] is None
    assert r["g10"][-1]["halves"]["1"]["valid"] is False
    assert r["summary"]["presses"]==1
    obj,_=session("lost_edge")
    assert replay(obj)["summary"]["presses"]==0


def test_moving_fixture_reference_cannot_leak():
    o,_=session(fixture="sliding")
    with pytest.raises(ValueError):replay(o,(350.,500.,0.))
    r=replay(o)
    assert all(t["tracks_32x6"] is None for t in r["g10"])
    rows=[dict(sample_ns=t,ready_ns=t+500_000_000,x_mm=350.,y_mm=500.,yaw_cw_deg=0.,
               uncertainty_ms=5.,source=o["source"],run_id=o["run_id"])
          for t in range(o["start_ns"],o["end_ns"]+25_000_000,25_000_000)]
    a=offline_world(o,r,rows)
    assert a["unbracketed"]==0 and a["offline_only"]
    assert a["detections_at_reference_pose"][0]["audit_world_y_mm"]==428.
    assert offline_world(o,r,rows[::3])["unbracketed"]>0
    rows[0]["uncertainty_ms"]=41.
    with pytest.raises(ValueError):offline_world(o,r,rows)


def test_g10_cpu_encoder_and_incomplete_pads():
    from strategy_v2.g10_inputs import encode,pads
    tick=read(Path(__file__).with_name("g10_example.json"))["tick"]
    tr=np.array([tick["tracks_32x6"]])
    local=np.zeros((1,40))
    local[0,0]=350.
    local[0,20]=-500.
    z=encode([20],local,local,tr,[0],[[0.,0.]])
    assert z.shape==(1,53)
    # Side zero's away direction is +X. Each colour has one disc against the front.
    np.testing.assert_allclose(z[0,[-8,-6,-4,-2]],[361.,0.,361.,0.])
    with pytest.raises(ValueError):pads([[tick["field_pads"]]],[0])


def test_raw_frame_release_and_d54_binding():
    from types import SimpleNamespace
    from .capture import frame
    from .pixels import calibration,glyphs,render
    lens,plane,h=calibration()
    raw=render(h,glyphs(),[(180.5,72.,"red_rook",0.)])
    class Request:
        request=SimpleNamespace(sequence=77)
        released=False
        def get_metadata(self):
            return dict(SensorTimestamp=1_000_000,LensPosition=3.,ExposureTime=800)
        def make_array(self,name):
            assert name=="main"
            return raw
        def release(self):self.released=True
    req=Request()
    class Net:
        def detect(self,image,cal,**kw):
            assert req.released and image.shape==raw.shape
            assert kw["pose"]==(1500.,1000.,0.) and not kw["physical_nms"]
            return dict(pieces=[dict(x=1680.5,y=928.,team="red",kind="rook",detector_score=.88,
                                     image_xy=[510.,320.])])
    args=SimpleNamespace(save_every=0,light_roi=None)
    model=Near(lens,plane,"synthetic",Net())
    timestamps=iter([9_000_000,11_000_000,82_000_000])
    row=frame(req,args,model,"synthetic_D54",lens,0,(0,100_000_000),timestamps.__next__)
    assert row["active"] and row["seq"]==77 and row["ready_ns"]==82_000_000
    assert row["sensor_ns"]==1_000_000 and row["received_ns"]==9_000_000
    validate_observations(row["candidates"])
    assert row["candidates"][0]["y_left_mm"]==72.
    plane["plane_points_mm"][0][0]=147.
    with pytest.raises(ValueError):Near(lens,plane,"synthetic",Net())
