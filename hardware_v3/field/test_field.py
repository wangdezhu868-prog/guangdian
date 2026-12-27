"""No Pi imports or physical I/O. Run from project root."""
from pathlib import Path
from queue import Queue
from types import SimpleNamespace as NS
import csv
import cv2
import pytest
import numpy as np
from . import record,session,survey,calibrate,dryrun
from hardware_v3.rival.rig import plane_to_pixel
from hardware_v3.rival.tracker import NOMINAL,CameraPlane
from hardware_v3.rival.bench import check


cv2.setNumThreads(1)


def test_closed_gate():
    with pytest.raises(ValueError,match="explicit"):
        record.acquire(NS(pi=False))
    with pytest.raises(ValueError):
        record.parse_views(["front:0","rear:0"])


def test_render_detect_rectify_and_replay(tmp_path):
    folder=tmp_path/"sim"
    report=dryrun.validate(folder)
    assert report["replayed"]==22
    assert report["timing"]["cameras"]["rear"]["request_sequence_gaps"]==2
    assert report["timing"]["pairs"]["abs_skew_ms"]["max"]==8.
    for cam in ("front","rear"):
        assert report[cam]["found"]>=19
        assert abs(report[cam]["fx"]-475)<20
        assert report[cam]["outer_px"]["p95"]<1.5
    obj=session.load(folder)
    m=session.read(folder/"front.json")
    calibrate.export(folder,obj,"front",m,tmp_path/"front")
    assert session.read(tmp_path/"front"/"index.json")["rectified_K"]==m["rectified_K"]
    with pytest.raises(ValueError): calibrate.prepare(obj,"front",dict(m,source="pi"))
    with pytest.raises(ValueError): calibrate.prepare(obj,"front",dict(m,reject=["bad optics"]))
    with pytest.raises(ValueError): calibrate.prepare(obj,"front",dict(m,profile=dict(m["profile"],lens_position=7.)))
    obj["events"][0]["image"]="../sim/front_000000.png"
    bad=tmp_path/"invalid"/"session.json"
    session.write(bad,obj)
    with pytest.raises(ValueError,match="image path"): session.load(bad.parent)
    with pytest.raises(FileExistsError): session.write(bad,obj)


def test_glass_comparison_uses_same_raw_holdout():
    def rows(d):
        return [(str(i),px) for i,_,_,px in dryrun.poses(dist=d)]
    bare=calibrate.fit(rows(np.zeros(5)),"front",dict(dryrun.PROFILE,optics="bare"))
    m=calibrate.fit(rows(dryrun.D),"front",dryrun.PROFILE,reference=bare)
    assert m["reference_on_same_holdout"]["outer_px"]["p95"]>2.
    assert m["validation"]["outer_px"]["p95"]<.01
    assert not set(m["fit_images"]) & set(m["validation"]["frames"])
    with pytest.raises(ValueError): calibrate.fit(rows(dryrun.D)[:7],"front",dryrun.PROFILE)
    with pytest.raises(ValueError): calibrate.fit(rows(dryrun.D)[:1]*18,"front",dryrun.PROFILE)


def test_fisheye_grid():
    d=np.array([-.06,.01,-.001,0.])
    rows=[(str(i),uv) for i,_,_,uv in dryrun.poses(True,d)]
    m=calibrate.fit(rows,"front",dryrun.PROFILE,kind="fisheye")
    assert not m["reject"] and m["validation"]["outer_px"]["p95"]<.01


@pytest.mark.parametrize("cam,mount", [("front","N45"),("rear","N45"),("front","stock"),("rear","stock")])
def test_plane_and_b06(tmp_path,cam,mount):
    centers=dict(NOMINAL)
    if mount=="N45": centers[cam]=(124. if cam=="front" else -124.,0.,240.)
    def H(z):
        return plane_to_pixel(cam,1920,1080,centers=centers,
             pitch_deg=45. if mount=="N45" else 31.,plane_z_mm=z)
    def project(x,y,z):
        v=H(z)@[float(x),-float(y),1.]
        return v[:2]/v[2]
    path=tmp_path/"points.csv"
    survey.template(path,{cam:mount})
    with path.open() as f: rows=list(csv.DictReader(f))
    for row in rows:
        u,v=project(row["x_forward_mm"],row["y_left_mm"],17.)
        row.update(u_undist=u,v_undist=v,image="test.png")
    idx=dict(camera=cam,source="synthetic",profile=dict(size=[1920,1080],optics="mock"),
             frames=[dict(image="test.png")],rectified_K=dryrun.K.tolist())
    cfg,report=survey.fit(rows,idx,dict(idx,reject=[]))
    assert report["max_mm"]<.01
    CameraPlane(cam,cfg,centers[cam])
    path=Path(__file__).parents[1]/"bench"/"targets"/"rival_ground.csv"
    with path.open() as f: ground=list(csv.DictReader(f))
    for r in ground:
        if r["camera"]==cam:
            r["observed_u"],r["observed_v"]=project(r["near_x_mm"],r["near_y_mm"],0.)
    result=check(ground,{cam:cfg},centers=centers)
    assert result[cam]["max_mm"]<.01
    rows[-1]["u_undist"]+=95
    with pytest.raises(ValueError): survey.fit(rows,idx,dict(idx,reject=[]))


def test_reject_delivery_anomalies():
    def row(t,seq=None,lag=20):
        return dict(sensor_ns=t*10**6,received_ns=(t+lag)*10**6,copied_ns=(t+lag+1)*10**6,
                    camera="front",sequence=seq,storage="sample_skip")
    events=[row(100,1),row(100,1),row(95,0),row(150,2,-1),row(200,3),row(250,4,320)]
    obj=dict(source="synthetic",origin_ns=0,period_ns=50_000_000,clock=session.CLOCK,
             profiles={"front":{}},events=events)
    r=session.audit(obj)["cameras"]["front"]
    assert r["invalid"]==dict(duplicate=1,out_of_order=1,clock_mismatch=1)
    assert r["expired"]==1 and r["request_sequence_gaps"]==r["estimated_missing_periods"]==1
    with pytest.raises(ValueError): session.saved(obj,"front")
    groups=list(session.pairs([row(70),row(120),row(170)],[row(106),row(205)]))
    assert [x["sensor_ns"]//10**6 for x,_ in groups]==[120,170]


def test_mock_camera_no_timestamp_fallback(monkeypatch):
    class Request:
        def __init__(self,s):
            self.request=NS(sequence=s)
            self.meta=dict(SensorTimestamp=s*50_000_000,LensPosition=1.5)
            self.done=False
        def get_metadata(self): return self.meta
        def make_array(self,key): return np.zeros((48,64,3),np.uint8)
        def release(self): self.done=True
    reqs=[Request(i+1) for i in range(4)]
    reqs[-1].meta.pop("SensorTimestamp")
    active=iter(reqs)
    camera=NS(wait=lambda job,timeout:job,capture_request=lambda wait:next(active))
    times=iter([60,61,110,111,160,161,210])
    monkeypatch.setattr(record,"now",lambda:next(times)*10**6)
    opts=NS(size=(64,48),frames=3,optics="cover",lens=1.5,save_every=2)
    q=Queue(maxsize=1)
    _,rows=record.collect(camera,"front","test",opts,q)
    assert [r["storage"] for r in rows]==["saved","sample_skip","writer_full"]
    assert rows[0]["copied_ns"]-rows[0]["sensor_ns"]==11_000_000
    with pytest.raises(KeyError):
        record.collect(camera,"front","test",opts,q)
    assert all(r.done for r in reqs)
