"""Offline D54 tests with fake camera requests and real NearStack time handling."""
import csv
from pathlib import Path
from queue import Queue
from types import SimpleNamespace as NS
import sys
import cv2
import numpy as np
import pytest
from . import calibrate,session,survey,record,d54
from hardware_v3.rival.rig import plane_to_pixel
from hardware_v3.near import calibrate_d54
cv2.setNumThreads(1)


def fixture(tmp_path,monkeypatch):
    raw,lenses,rect,planes=[tmp_path/k for k in ("raw","lenses","rect","planes")]
    raw.mkdir()
    shape=[640,360]
    obj=dict(source="synthetic",schema=1,clock="CLOCK_BOOTTIME",origin_ns=83_000_000_000,
             period_ns=50_000_000,sync_mode="libcamera",profiles={},events=[])
    K=[[259.,0,320.],[0,272.,180.],[0,0,1.]]
    for k,delta in (("front",0),("near",4_000_000)):
        obj["profiles"][k]=dict(id="test_"+k,size=shape,optics="fixture",crop=None,lens_position=1. if not delta else 3.)
        lens=dict(camera=k,source="synthetic",reject=[],profile=obj["profiles"][k],model="pinhole",
                  K=K,D=[0.]*5,rectified_K=K)
        session.write(lenses/(k+".json"),lens)
        for i in range(4):
            if k=="near" and i==1:continue
            t=obj["origin_ns"]+(i+1)*obj["period_ns"]+delta
            name=f"{k}_{i}.png"
            session.save_image(raw/name,np.full((360,640,3),40+i+(60 if delta else 0),np.uint8))
            obj["events"].append(dict(camera=k,sensor_ns=t,received_ns=t+14_000_000,copied_ns=t+15_000_000,
                sequence=i,storage="saved",image=name,sync_ready=True))
    session.write(raw/"session.json",obj)
    path=tmp_path/"survey.csv"
    survey.template(path,d54.MOUNTS)
    with path.open() as f:rows=list(csv.DictReader(f))
    for k,center,pitch in (("front",(116,0,240),31),("near",(137,47,240),54)):
        lens=session.read(lenses/(k+".json"))
        calibrate.export(raw,obj,k,lens,rect/k)
        H=plane_to_pixel("front",*shape,centers={"front":center},pitch_deg=pitch,plane_z_mm=17.)
        for r in rows:
            if r["camera"]!=k:continue
            p=H@np.array([float(r["x_forward_mm"]),-float(r["y_left_mm"]),1.])
            r.update(u_undist=p[0]/p[2],v_undist=p[1]/p[2],image=k+"_0.png")
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=survey.COLUMNS)
        w.writeheader();w.writerows(rows)
    monkeypatch.setattr(sys,"argv",["survey","fit",str(path),"--rect",str(rect),"--models",str(lenses),"--out",str(planes)])
    survey.main()
    return raw,lenses,planes


def test_pair_to_nearstack(tmp_path,monkeypatch):
    dirs=fixture(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match="origin"):d54.Pair(*dirs)
    pair=d54.Pair(*dirs,synthetic=True)
    report=pair.summary()
    assert report["pairs"]["unmatched"]==dict(front=1,near=0)
    assert report["pairs"]["abs_skew_ms"]["max"]==4 and report["saved_replay_pairs"]==3
    assert report["saved_near_later_than_front_over_10ns"]==3
    single=list(pair.frames(front_only=True))
    assert len(single)==4 and all(set(v)=={"front"} for v,t in single)
    assert report["pairs"]["skew_limit_ms"]<25
    visits=[]
    class Rival:
        threshold=.7
        def detect(self,im,name,t):
            assert name=="front" and im.mean()<100
            visits.append(t)
            return []
    class Chess:
        def detect(self,im,cal,pose):
            poly=[cal.to_field(p,pose).tolist() for p in cal.target_polygon]
            return dict(pieces=[],visible_polygon_mm=poly,frame="field",units="mm")
    stack=pair.stack((116,0,240),detector=Rival(),chess=Chess())
    assert set(stack.maps)=={"front","near"} and set(stack.tracker.cameras)=={"front"}
    for (frames,ready),i in zip(pair.frames(),[1,3,4],strict=True):
        times=[]
        def pose(t):
            times.append(t)
            return 800.,1000.,0.
        generation,packet,rows,actual=stack.infer(frames,pose)
        assert np.allclose(times,[.05*i,.05*i+.004])
        assert packet["views"]==["front","near"] and np.isclose(packet["time_s"],.05*i+.004)
        assert np.isclose(ready,.05*i+.019) and actual=={k:v[0] for k,v in frames.items()}
        assert np.allclose(packet["visible_regions_mm"][1][0],[965,845])
    assert np.allclose(visits,[.05,.15,.2])
    for wrong in [dict(mount="stock"),dict(camera="front"),dict(plane_z_mm=0),dict(profile={})]:
        with pytest.raises(ValueError):
            d54.check_binding("near",pair.index,dict(pair.planes["near"],**wrong),pair.models["near"])
    # A new sensor crop over the same K is not interchangeable.
    with pytest.raises(ValueError):
        d54.check_binding("near",pair.index,pair.planes["near"],dict(pair.models["near"],D=[.001]*5))


def test_d54_focus_and_timestamp(monkeypatch):
    views=record.parse_views(["front:0","near:1"])
    opts=NS(sync=True,lens=1.,near_lens=3.,frames=2,fps=20,size=[64,48],optics="s",save_every=1)
    per=record.stream_options(opts,views)
    assert per["front"].lens==1 and per["near"].lens==3
    with pytest.raises(ValueError):record.stream_options(opts,{"front":0,"rear":1})
    with pytest.raises(ValueError):survey.layout("rear","D54")
    with pytest.raises(ValueError):survey.layout("near","stock")
    class Request:
        def __init__(self,i):
            self.request=NS(sequence=i)
            self.done=False
        def get_metadata(self):
            i=self.request.sequence
            return dict(SyncReady=i>0,LensPosition=3.,SensorTimestamp=50_000_000*i)
        def make_array(self,key):return np.zeros((48,64,3),np.uint8)
        def release(self):self.done=True
    reqs=[Request(i) for i in range(3)]
    active=iter(reqs)
    camera=NS(wait=lambda job,timeout:job,capture_request=lambda wait:next(active))
    times=iter([2,56,57,106,107])
    monkeypatch.setattr(record,"now",lambda:next(times)*10**6)
    prof,ev=record.collect(camera,"near","dev",per["near"],Queue(2))
    assert [e["sensor_ns"] for e in ev]==[50_000_000,100_000_000]
    assert prof["lens_position"]==3. and all(q.done for q in reqs)
    assert all(e["sync_ready"] for e in ev)
    times=[dict(sensor_ns=n) for n in [0,25_000_000]]
    limit=session.skew_limit(dict(profiles=views,period_ns=50_000_000))
    assert not list(session.pairs(times[:1],times[1:],limit))
    cfg,_=calibrate_d54.fit([uv for uv in _near_pixels()],[640,360])
    assert cfg["plane_z_mm"]==17 and cfg["camera"]=="near"


def _near_pixels():
    H=plane_to_pixel("front",640,360,centers={"front":(137,47,240)},pitch_deg=54,plane_z_mm=17.)
    for x,y in calibrate_d54.FIT+calibrate_d54.CHECK:
        p=H@[x,-y,1]
        yield p[:2]/p[2]


def test_mock_sync_hardware_path(tmp_path,monkeypatch):
    """No camera modules: exercise the entire Pi-only control configuration with doubles."""
    started=[]
    controls={}
    class Mock:
        @staticmethod
        def global_camera_info():
            return [{"Id":"csi0"},{"Id":"csi1"}]
        def __init__(self,i):
            self.i=i
            self.camera_controls={"AfMode":None,"SyncMode":None}
        def create_video_configuration(self,**config): return config
        def configure(self,config):
            self.cfg=config
            controls[self.i]=config["controls"]
        def camera_configuration(self):return self.cfg
        def start(self):started.append(self.i)
        def stop(self):pass
        def close(self):pass
        def capture_request(self,wait):
            return NS(release=lambda:None,request=NS(sequence=123),
                      make_array=lambda _:np.zeros((48,64,3),np.uint8),
                      get_metadata=lambda:dict(SensorTimestamp=500_000_000+self.i*500_000,
                              SyncReady=True,LensPosition=controls[self.i]["LensPosition"]))
        def wait(self,job,timeout):return job
    enum=NS(Server=13,Client=14)
    api=NS(rpi=NS(SyncModeEnum=enum),AfModeEnum=NS(Manual=9))
    monkeypatch.setitem(sys.modules,"picamera2",NS(Picamera2=Mock))
    monkeypatch.setitem(sys.modules,"libcamera",NS(controls=api))
    ticks=iter([0,510_000_000,511_000_000,512_000_000,513_000_000])
    monkeypatch.setattr(record,"now",lambda:next(ticks))
    monkeypatch.setattr(record,"time",NS(sleep=lambda _:None,monotonic=lambda:0.))
    opts=NS(pi=True,folder=tmp_path/"mock",views=["front:0","near:1"],sync=True,lens=1.,near_lens=3.,
            frames=1,fps=20,size=[64,48],optics="test",save_every=1,warmup=1.)
    record.acquire(opts)
    assert started==[1,0]
    assert [controls[i]["SyncMode"] for i in (0,1)]==[13,14]
    assert [controls[i]["LensPosition"] for i in (0,1)]==[1.,3.]
    assert session.audit(session.load(opts.folder))["pairs"]["abs_skew_ms"]["max"]==.5
