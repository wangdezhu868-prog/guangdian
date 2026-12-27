"""Camera geometry and clock regressions, no devices, no motor calls."""
import cv2
import numpy as np
import pytest

from .rig import ideal_calibrations, plane_to_pixel
from .tracker import PoseBuffer, RivalTracker
from strategy_v2.flow_stream import SensorLoop

cv2.setNumThreads(1)
POSE = (1500.,1000.,0.)
CALS = ideal_calibrations(plane_z_mm=17.)


def ego(t):
    return POSE


def row(t=1., x=750., y=0., camera="front", **kwargs):
    uvw=plane_to_pixel(camera) @ [x,y,1.]
    u,v=uvw[:2]/uvw[2]
    d=dict(time_s=t, camera=camera, image_size_px=[320,192], confidence=.95,
           contact_uv=[u,v], contact_type="center", contact_confidence=.95)
    return dict(d, **kwargs)


@pytest.mark.parametrize("cam,local", [("front",(765,130)), ("rear",(-760,-100)),
                                      ("left",(45,-725)), ("right",(-65,755))])
def test_height_and_yaw(cam,local):
    c=RivalTracker(CALS).cameras[cam]
    f=c.project(row(1.,*local,camera=cam),(1500.,1000.,90.))
    np.testing.assert_allclose(f.xy,[1500-local[1],1000+local[0]],atol=.005)
    # Wrongly treating the chess top as ground would shift the target 40+ mm.
    assert np.linalg.norm(c.local(*row(1.,*local,camera=cam)["contact_uv"],17.)-local)>40.


def test_bench_fixture_and_letterbox():
    from .bench import check
    from .rig import resized_calibration
    from hardware_v3.electronics.calibrate_rig import fit, target
    samples=[]; cals={}
    for cam,sign in (("front",1),("rear",-1)):
        H=plane_to_pixel(cam,1920,1080,plane_z_mm=17.)
        p=np.column_stack((target(cam),np.ones(10)))@H.T
        cals[cam],_=fit(cam,p[:,:2]/p[:,2:],1920,1080,10.)
        resized=resized_calibration(cals[cam],content_xywh=(0,6,320,180))
        c=RivalTracker({cam:resized}).cameras[cam]
        H=plane_to_pixel(cam,1920,1080)
        for x in (450,650,950,1100):
            for y in (0,-160,160):
                p=H@[sign*(x-147),-y,1.]
                u,v=p[:2]/p[2]
                samples.append(dict(camera=cam,center_x_mm=x*sign,center_y_mm=y,
                    near_x_mm=sign*(x-147),near_y_mm=y,ground_z_mm=0,
                    observed_u=u,observed_v=v))
                q=c.local((u+.5)/6-.5,(v+.5)/6-.5+6,0.)
                np.testing.assert_allclose(q,[sign*(x-147),-y],atol=.005)
    result=check(samples,cals)
    assert max(v["max_mm"] for v in result.values())<.005
    with pytest.raises(ValueError,match="12 observations"): check(samples[:-1],cals)


def test_abrupt_motion():
    from .stress import reversals
    low=reversals(1300.,cycles=6)
    high=reversals(4500.,cycles=6)
    assert high["lag_ms"]["p95"]<low["lag_ms"]["p95"]
    assert high["confirmed_fraction"]>.95 and high["recovered_in_1s"]==5


def test_face_and_bbox():
    cam=RivalTracker(CALS).cameras["front"]
    r=row(contact_type="near_face")
    with pytest.raises(ValueError, match="unknown_depth"): cam.project(r, POSE)
    with pytest.raises(ValueError, match="unknown_normal"): cam.project(r, POSE, half_depth_mm=147.)
    r.update(normal_cw_deg=0., half_depth_mm=147.)
    v=r.pop("contact_uv")[1]
    r["bbox_xyxy"]=[123,22,197,v]
    m=cam.project(r,POSE)
    np.testing.assert_allclose(m.xy,[2397.,1000.],atol=.005)
    assert m.xy[0]-m.anchor_xy[0]==147.
    with pytest.raises(ValueError, match="ambiguous_face"):
        cam.project(dict(r,normal_cw_deg=90.),POSE)


@pytest.mark.parametrize("bad",[
    dict(image_size_px=[640,384]),dict(bbox_xyxy=[0,2,220,90]),
    dict(occluded=True),dict(truncated=True),dict(contact_uv=None),
    dict(contact_uv=[160,24]),dict(contact_confidence=.44),dict(confidence=np.nan),
    dict(contact_uv=[-4,22]),dict(camera="ceiling"),dict(contact_z_mm=135),
    dict(time_s=2),dict(time_s=.7),dict(contact_type="side"),
    dict(bbox_xyxy=[14,15,44,52]),dict(time_s=True)])
def test_reject(bad):
    tr=RivalTracker(CALS)
    assert tr.update([dict(row(),**bad)],ego,1.) is None
    assert len(tr.rejected) and tr.hits==0


def test_pose_brackets():
    p=PoseBuffer()
    p.push(.9,(1200.,1000.,179.))
    p.push(1.,(1300.,1000.,-179.))
    assert not p.push(1.,POSE)
    assert p(1.001) is None and p(.8) is None
    np.testing.assert_allclose(p(.95),[1250.,1000.,180.])
    p.push(1.2,POSE)
    assert p(1.1) is None
    tr=RivalTracker(CALS)
    assert tr.update([row(1.1)],p,1.1) is None and tr.hits==0


def test_multiple_cameras_and_conflicts():
    tr=RivalTracker(CALS)
    def pair(t):
        return [row(t,720,720,"front"),row(t,720,720,"right")]
    assert tr.update(pair(1.),ego,1.) is None
    assert tr.hits==1
    fix=tr.update(pair(1.07),ego,1.07)
    assert fix.cameras==("front","right")
    np.testing.assert_allclose(fix.xy,[2220,1720],atol=.01)
    assert tr.update(pair(1.07),ego,1.1) is None
    assert tr.rejected["duplicate"]==2
    fix=tr.update([pair(1.09)[0],pair(1.15)[1]],ego,1.15)
    assert fix.cameras==("right",) and tr.rejected["skew"]==1
    tr.reset()
    assert tr.update([row(),row(1.,0.,500.,"right")],ego,1.) is None
    assert tr.rejected["conflicting_views"]==1
    assert tr.update([row(1.1),row(1.1,440.,160.)],ego,1.1) is None
    assert tr.rejected["conflicting_boxes"]==1


def test_velocity_gate_expiry_and_clock_reset():
    tr=RivalTracker(CALS)
    for i in range(12):
        t=i*.05
        f=tr.update([row(t,500+400*t)],ego,t+.03)
    assert abs(f.velocity[0]-400.)<30.
    assert tr.update([row(.60,350.,-190.)],ego,.64) is None
    assert tr.rejected["motion_gate"]==1
    assert tr.update([],ego,.8) is None
    assert tr.update([row(1.1)],ego,1.12) is None
    assert tr.hits==1
    with pytest.raises(ValueError,match="clock reversed"): tr.update([],ego,.1)
    tr.reset()
    assert tr.update([row(.1)],ego,.1) is None


class Stub:
    def reset(self, *, golden):
        pass

    def command(self,packet,**kwargs):
        return kwargs


@pytest.mark.parametrize("golden",[False,True])
def test_sensor_loop_clock(golden):
    loop=SensorLoop(Stub())
    loop.reset(golden=golden)
    tr=RivalTracker(CALS)
    def step(t,rows,**kw):
        packet=dict(time_s=t,frame="field",units="mm",pieces=[],views=["front","rear"])
        loop.pose(t,POSE[:2])
        return tr.ingest(loop,rows,ego,t+.03,packet,**kw)
    assert step(.1,[row(.1)]) is None
    assert step(.2,[row(.2)]) is not None
    assert step(.2,[row(.2)]) is None
    assert step(.3,[row(.29)],view_times={"front":.3}) is None
    assert tr.rejected["wrong_exposure"]==1
    assert step(.4,[row(.41)]) is None
    fix=step(.5,[row(.48)],view_times={"rear":.5,"front":.48})
    if golden:
        assert fix is None and "radar" not in loop.data
        assert loop.tick(.53)["camera_opponent_xy"] is None
        assert tr.rejected["gold_unsynced"]==1
    else:
        assert fix.time_s==.48 and loop.data["radar"][0]==.48
        assert "tracker_opponent_xy" in loop.tick(.53)
        step(.7,[])
        assert "tracker_opponent_xy" not in loop.tick(.73)
        step(.95,[])
        assert loop.tick(.98)["decision_reason"]=="radar_timeout"
