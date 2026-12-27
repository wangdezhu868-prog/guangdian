"""CPU-only shape, sign, physical-annotation and paired-log checks."""
from pathlib import Path
import json,csv,math
import numpy as np
import pytest
import cv2
from . import design as d
from . import stations as s
from . import measure as m
from . import hand
from hardware_v3.stop.overhead import GROUND, Bench
from hardware_v3.stop.dryrun import trial

cv2.setNumThreads(1)


def data(name):
    return json.loads((d.HERE/name).read_text("utf8"))


def test_readback_and_cut_plan():
    assert d.check_cuts()==pytest.approx(.432244)
    log=data("inspection.json")
    assert log["target"]["envelope_mm"]==[294,294,260] and log["target"]["pairs"]==231
    assert log["low"]["envelope_mm"]==[294,294,245] and log["low"]["ID6_mm"]==[0,0,240]
    assert log["owner"]["envelope_mm"]==[294,294,260]
    assert sum(log["owner"]["new_fov_occlusion_px2"].values())==0
    assert log["owner"]["stock_holes_measured"] is False
    for n,r in log["prints"].items():
        assert max(r["STL_mm"])<180 and r["wt"] and r["connected"] and r["minimum_mm2"]>0
        for ext in ("step","stl"):
            assert (d.HERE/ext/(n+"."+ext)).stat().st_size>500
    for z,key in ((240,"low"),(260,"target")):
        assert d.shell_at(z)["T1"][-1]==log[key]["ID6_mm"][-1]
    with pytest.raises(ValueError): d.shell_at(250)


def test_plan_and_axes():
    assert GROUND=={0:(0,0),1:(1500,0),2:(1500,1000),3:(0,1000),5:(750,0)}
    plans=list(s.motions())
    assert len(plans)==15 and min(r["X_strip_gap_mm"] for r in plans)==276
    for r in plans:
        assert d.pose(r["dx_forward_mm"],r["dy_left_mm"])==(r["ID6_x"],r["ID6_y"])
        assert d.fit_on_floor(r["ID6_x"],r["ID6_y"])
    assert len(m.table(d.HERE/"stations.csv"))==171
    assert len(m.table(d.HERE/"hand_plan.csv"))==len(plans)


def test_decoder_and_physical_grid():
    camera=s.ideal_camera()
    out=data("projection.json")
    for z,p,q in ((240,386,969),(260,755,969)):
        assert out["intervals"][str(z)]["first_centered_dx_mm"]==p
        for x in (p-1,p,q,q+1):
            assert (s.screen(camera,x,0,z)["status"]=="geometry_pass")==(p<=x<=q)
        for y in (-240,0,240):
            assert s.screen(camera,800,y,z)["status"]=="geometry_pass"
    assert s.screen(camera,570,0,260)["status"]=="decoder_reject"
    assert s.screen(camera,570,0,240)["status"]=="geometry_pass"
    assert s.screen(camera,570,240,240)["status"]=="decoder_reject"
    assert s.screen(camera,750,0,260)["tracker_only"]=="geometry_pass"
    assert s.screen(camera,750,0,260)["status"]=="decoder_reject"
    assert s.station(camera,394,0)["sonar_axis_mm"]==102
    assert s.station(camera,394,-160)["sonar_axis_mm"] is None
    assert s.station(camera,394,320)["shortest_body_mm"]>100


def test_turned_poses_and_rays():
    size=np.array([294,294])
    own=np.array([500,200,math.pi/2])
    target=np.array([550,650,math.pi/2])
    np.testing.assert_allclose(m.relative(own,target),[450,50],atol=.0001)
    assert m.ray_distance(own,target,size,[145,80],0)==pytest.approx(158)
    assert m.ray_distance(own,target,size,[145,-110],0) is None
    target[2]+=math.pi/4
    assert m.ray_distance(own,target,size,[0,50],0)==pytest.approx(450-147*math.sqrt(2))
    assert m.ray_distance(own,target,size,[0,50],180) is None


def write_csv(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_convert_static_and_call_capture_eval(tmp_path):
    # Temporary images only. An injected detector emits an ideal point to
    # check coordinate conventions; this makes no claim about network accuracy.
    from rival_vision.capture_eval import evaluate
    camera=s.ideal_camera()
    sample=tmp_path/"measure.csv"
    returns=tmp_path/"range.csv"
    im=np.full((1080,1920,3),255,np.uint8)
    cv2.imwrite(str(tmp_path/"frame.png"),im)
    r=dict(sample="test",source="measured",image="frame.png",visibility="full",
           id4_x_mm=230,id4_y_mm=500,id4_cw_deg=0,id6_x_mm=1030,id6_y_mm=420,id6_cw_deg=0,
           measured_tag_mm=260,surface="test",station_ref="",own_depth_mm=294,
           own_width_mm=294,dummy_depth_mm=294,dummy_width_mm=294)
    q=dict(sample="test",sensor="sonar",origin_forward_mm=145,origin_left_mm=80,origin_z_mm=157.4,
           beam_left_deg=0,status="return",range_mm=510)
    write_csv(sample,[r])
    write_csv(returns,[q,{**q,"status":"missing","range_mm":""}])
    out=tmp_path/"out"
    assert m.run(sample,returns,out)==(1,2,1)
    report=json.loads((out/"static.json").read_text())
    assert report["placements"][0]["clearance_mm"]==506
    assert report["range_by_surface"][0]["missing_on_axis"]==1
    assert report["range_by_surface"][0]["median_residual_mm"]==2
    cfg=dict(frame="robot",image_size_px=[1920,1080],image_points=camera.cal.source.tolist(),
              plane_points_mm=[[280,-250],[280,250],[950,900],[950,-900]],plane_z_mm=17.,pixels_per_mm=1.)
    (out/"front.json").write_text(json.dumps(cfg),"utf8")
    class Stub:
        threshold=.45
        def detect(self,im,name,t):
            return [dict(camera=name,time_s=t,image_size_px=[1920,1080],detector_size_px=[320,192],
                     confidence=1.,contact_type="center",contact_confidence=1.,contact_uv=s.project([[800,80,0]])[0])]
    dct=evaluate(out/"labels.csv",out,{"front":[116,0,240]},Stub())
    assert dct["accepted"]==1 and dct["rows"][0]["error_mm"]<.1
    with pytest.raises(FileExistsError):m.run(sample,returns,out)
    write_csv(sample,[{**r,"id6_x_mm":235}])
    with pytest.raises(ValueError):m.assess(sample)
    write_csv(sample,[{**r,"id6_x_mm":"NaN"}])
    with pytest.raises(ValueError):m.assess(sample)
    with pytest.raises(ValueError):m.assess(d.HERE/"measurement_template.csv")


def test_overhead_height():
    K=np.array([[1700.,0.,728.],[0.,1700.,544.],[0.,0.,1.]])
    def project(pos,z):
        square=np.array([[-25,-25],[25,-25],[25,25],[-25,25]])
        return (np.array([728.,544.])+1700*(np.array(pos)+square-[750,500])/(2400-z)).astype(np.float32)
    b=Bench([{k:project(v,0.) for k,v in GROUND.items()}]*10,K)
    for marker in (240,260):
        for point in ((230,500),(800,260),(1030,740)):
            config=dict(height_mm=marker,black_mm=50,offset_forward_right_mm=[0,0],yaw_offset_deg=0)
            q=b.body(project(point,marker),config,1.)
            np.testing.assert_allclose(q,[*point,0],atol=.01)


def test_hand_log(tmp_path):
    paths=trial(tmp_path/"disabled",mode="hand_dummy")
    r=hand.evaluate("approach",**paths)
    assert not r["motion_authorized"] and r["source"]=="synthetic"
    values=r["hand"]
    assert abs(values["peak_offset_mm"])<.1 and values["cross_track_abs_max_mm"]>100
    assert values["turn_near_peak_s"][0]<2.75<values["turn_near_peak_s"][1]
    assert values["velocity_reversal"]["ready_minus_turn_ms"][0]>=0
    with pytest.raises(ValueError):hand.evaluate("approach",**trial(tmp_path/"open",mode="open_brake"))


def test_flat_and_unobserved_turns():
    t=np.arange(401)/50
    q=np.tile([1150.,500.,0.],(len(t),1))
    assert hand.summarize("approach",t,q,np.zeros(3),3,[],.01)["reason"]=="turn_not_resolved"
    q[:,0]-=350*np.maximum(0,1-abs(t-3.)/2.)
    a=hand.summarize("approach",t,q,np.zeros(3),3,[],.01)
    assert a["reason"]=="no_return_velocity_after_turn" and a["velocity_reversal"] is None
