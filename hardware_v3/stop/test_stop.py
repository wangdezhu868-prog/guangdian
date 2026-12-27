"""CPU-only replay and fault injection without a camera, serial port, motor or GPU."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import pytest
from hardware_v3.field.session import read
from .dryrun import run,project,pixel_frame
from .analysis import analyze,replay
from .log import load,Recorder
from .geometry import gaps
from .overhead import sheet,extract
from .pairs import pairs,save_pairs
from .repeat import aggregate
from .sync import ClockMap


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    folder=tmp_path_factory.mktemp("stop")
    cv2.setNumThreads(1)
    return folder,run(folder)["results"]


def paths(cases,case="ideal_fixed"):
    p=cases[0]/case
    return dict(body=p/"body.jsonl",log=p/"corners.json",lens=p/"lens.json",settings=p/"settings.json")


def modify(tmp_path,inputs,key,action):
    data=read(inputs[key])
    action(data)
    dest=tmp_path/(key+".json")
    dest.write_text(json.dumps(data),encoding="utf8")
    return {**inputs,key:dest}


def test_rectangles_exact():
    own=np.zeros((4,3))
    other=[[400,0,0],[294+3,294+4,0],[290,0,0],[400,0,np.pi/4]]
    assert gaps(own,other,[294]*2,[294]*2)==pytest.approx([106.,5.,-4.,400-147-147*np.sqrt(2)])
    assert gaps(other,own,[294]*2,[294]*2)==pytest.approx(gaps(own,other,[294]*2,[294]*2))


def test_measurement_order_and_distance(cases):
    b=analyze(**paths(cases))
    assert b["braking"]["from_tx"]["max_advance_mm"]==pytest.approx(90.,abs=.001)
    assert b["braking"]["from_sensor"]["max_advance_mm"]==pytest.approx(120.,abs=.001)
    assert b["braking"]["from_decision"]["max_advance_mm"]==pytest.approx(91.5,abs=.001)
    assert b["braking"]["from_tx"]["until_settled_s"]==pytest.approx(.5,abs=.001)
    assert b["braking"]["pre_feedback_at_receipt_error_mm_s"]["q"]["max"]<.01
    assert b["clearance"]["min_sample_mm"]==pytest.approx(186.,abs=.001)
    assert b["perception"]["sensor_to_ready_ms"]["q"]["p95"]==45.
    assert b["perception"]["sensor_to_tx_ms"]["q"]["p95"]==100.
    assert b["perception"]["sensor_intervals_ms"]["q"]["p95"]==50.
    assert b["perception"]["fresh_publications"]==150
    assert not b["motion_authorized"]
    assert b==read(cases[0]/"ideal_fixed"/"report.json")


def test_sensitivity_axis_and_clock(cases):
    _,cases=cases
    assert cases["open_lateral"]["clearance"] is None
    assert cases["open_lateral"]["velocity_error"]["q"]["max"]<.01
    assert cases["delayed_brake"]["from_tx"]["max_advance_mm"]==pytest.approx(126.,abs=.001)
    assert cases["contact"]["clearance"]["possible_contact_at_samples"]
    assert cases["contact"]["clearance"]["conditional_margin_mm"]<0
    noisy=cases["noise_loss"]
    assert noisy["missing_camera_seq"]==11 and noisy["ref_missing"]==9
    assert 0.<noisy["uncertainty_ms"]<=40.
    assert abs(90-noisy["from_tx"]["max_advance_mm"])<.3*noisy["uncertainty_ms"]+1.


def test_expected_rejections(cases):
    _,entries=cases
    for key in ("missing_command","occlusion","moved_dummy","shifted_anchor","drive_disabled"):
        assert entries[key]["rejected"]
    assert sum(bool(r["rejected"]) for r in entries.values())==5


def test_network_horizons_and_baselines(cases):
    _,entries=cases
    for h,n in [("1.2",16),("3.0",12)]:
        p=entries["hand"]["model"][h]
        assert p["network_mm"]["n"]==n
        assert p["network_mm"]["q"]["max"]==pytest.approx(10.,abs=.001)
        assert p["matched"]["network_mm"]["n"]==p["matched"]["cv_mm"]["n"]==n-1
        q=entries["hand_stress"]["model"][h]
        assert q["network_mm"]["n"]==q["missing_or_stale"]==n
        assert q["matched"]["network_minus_cv_mean_mm"] is None
    assert entries["late"]["model"]["1.2"]["late"]==16
    assert entries["late"]["model"]["1.2"]["network_mm"]["n"]==0
    assert entries["late"]["model"]["3.0"]["network_mm"]["n"]==12


def test_paired_labels_preserve_age_and_drop_future(cases,tmp_path):
    r,ref,s=replay(**paths(cases,"hand"))
    rows=list(pairs(r,ref,s))
    first=rows[0]
    assert first["audit_model_requested"]==1 and first["obs_valid"]==0
    for row in rows:
        if row["obs_valid"]:
            assert row["audit_last_sensor_ns"]<=row["audit_last_ready_ns"]<=row["anchor_ns"]
        assert row["audit_end_ns"]-row["anchor_ns"]==round(row["horizon_s"]*1e9)
        assert row["label_within_reserve"]==0
    save_pairs(tmp_path/"pairs.csv",r,ref,s)
    with (tmp_path/"pairs.csv").open(encoding="utf8") as f:
        assert len(list(csv.DictReader(f)))==len(rows)
    with pytest.raises(FileExistsError):
        save_pairs(tmp_path/"pairs.csv",r,ref,s)


def test_no_claim_without_independent_bound(cases,tmp_path):
    config=modify(tmp_path,paths(cases,"hand"),"settings",
        lambda x:x["analysis"].update(relative_edge_speed_bound_mm_s=None))
    r,ref,s=replay(**config)
    assert r["clearance"]["conditional_margin_mm"] is None
    assert all(v["label_within_reserve"] is None for v in pairs(r,ref,s))


def test_contact_labels(cases):
    r,ref,s=replay(**paths(cases,"contact"))
    rows=list(pairs(r,ref,s))
    assert {row["label_within_reserve"] for row in rows}=={0,1,None}


def test_bad_height_rejected(cases,tmp_path):
    conf=modify(tmp_path,paths(cases),"settings",lambda x:x["dummy"].update(height_mm=20.))
    with pytest.raises(ValueError,match="dummy target"):
        analyze(**conf)


def test_pixels_to_pose_including_printed_sheet(cases):
    text=sheet()
    assert text==Path(__file__).with_name("markers_A4.svg").read_text(encoding="utf8")
    root=ET.fromstring(text)
    assert len(root.findall("{http://www.w3.org/2000/svg}g"))==7
    opts=paths(cases,"pixels")
    log=read(opts["log"])
    lens=read(opts["lens"])
    assert all(len(r["corners"])==7 for r in log["events"][3:13])
    data=extract(log,lens,read(opts["settings"]))
    assert data["events"][3]["own"][:2]==pytest.approx([230,500],abs=2.)
    assert data["events"][3]["dummy"][:2]==pytest.approx([1250,500],abs=2.)
    assert set(pixel_frame({"4":project(4,[200,500])},lens))=={"4"}


def test_clock_feasible_interval_contains_true_clock(cases):
    opts=paths(cases,"dual_clock")
    header,s=load(opts["body"])
    raw=read(opts["log"])
    raw["light"]=[{k:r[k] for k in ("sensor_ns","level","exposure_us")} for r in raw["events"]]
    sync=read(opts["settings"])["sync"]
    fit=ClockMap(header,raw,s["light"],sync)
    for t in range(8):
        nominal,error=fit.map(127_000_000_000+round(t*1.e9/1.00005))
        assert abs(nominal-1_000_000_000_000-t*1.e9)<=error
    with pytest.raises(ValueError,match="unbracketed"): fit.map(100)
    with pytest.raises(ValueError,match="shared clock"):
        ClockMap(header,raw,s["light"],dict(mode="shared_host"))
    with pytest.raises(ValueError,match="missing, extra"):
        ClockMap(header,raw,s["light"][:-60],sync)


def test_body_refuses_future_or_unfinished(cases,tmp_path):
    data=paths(cases)["body"].read_text(encoding="utf8").splitlines()
    p=tmp_path/"partial.jsonl"
    p.write_text("\n".join(data[:-1]),encoding="utf8")
    with pytest.raises(ValueError,match="incomplete"): load(p)
    v=next(i for i,row in enumerate(data) if '"brake":true' in row)
    data[v]=json.dumps(dict(json.loads(data[v]),frame_seq=30))
    p.write_text("\n".join(data),encoding="utf8")
    with pytest.raises(ValueError,match="future"): load(p)


def test_recorder_checksums_and_clean_exit(tmp_path):
    path=tmp_path/"record.jsonl"
    with pytest.raises(ValueError,match="invalid WHEELTEC"):
        with Recorder(path,run_id="Z",source="synthetic") as q:
            q.segment(1,4)
            q.tx(3,bytes(11),2)
    with pytest.raises(ValueError,match="incomplete"): load(path)
    with pytest.raises(FileExistsError):
        with Recorder(path,"Z",source="synthetic"): pass


def test_transformed_coordinate_system(cases,tmp_path):
    opts=modify(tmp_path,paths(cases),"settings",lambda x:x.update(world_from_bench_mm_deg=[14.,32.,90.]))
    result=analyze(**opts)
    assert result["braking"]["pre_world_mm_s"]==pytest.approx([0,300],abs=.001)
    assert result["braking"]["pre_tx_error_mm_s"]["q"]["max"]<.01
    assert result["clearance"]["min_sample_mm"]==pytest.approx(186.,abs=.001)


def test_repeat_fails_closed(cases):
    r1=analyze(**paths(cases))
    r2=analyze(**paths(cases,"delayed_brake"))
    opts=dict(axis_deg=0.,half_angle_deg=10.,speed_band=[295.,305.])
    b=aggregate([r1,r2],**opts)
    assert b["measured"]["from_tx"]["max_advance_mm"]["q"]["max"]==126.
    with pytest.raises(ValueError,match="duplicate"): aggregate([r1,r1],**opts)
    with pytest.raises(ValueError,match="incomparable"):
        aggregate([r1,dict(r2,setup_id="new")],**opts)
    with pytest.raises(ValueError,match="outside"):
        aggregate([r1,r2],**dict(opts,axis_deg=90.))


def test_real_cpu_detector_to_callback(tmp_path):
    from hardware_v3.rival.rig import ideal_calibrations
    from hardware_v3.field.calibrate import lens_spec
    from rival_vision.scenes import scene
    from .hand import Stationary
    K=[[135.,0.,160.],[0.,145.,96.],[0.,0.,1.]]
    lens=dict(camera="front",source="synthetic",reject=[],profile=dict(size=[320,192]),
              K=K,D=[0.]*5,rectified_K=K,model="pinhole")
    plane=dict(ideal_calibrations(plane_z_mm=17.)["front"],profile=lens["profile"],
               source="synthetic",lens_spec=lens_spec(lens),mount="stock")
    rig=Stationary(lens,plane,{"front":[116.,0.,240.]},[230.,500.,0.])
    path=tmp_path/"synthetic.jsonl"
    with Recorder(path,"SYN",source="synthetic") as q:
        q.segment(1,3_000_000_000)
        for i in range(25):
            sensor=(i+1)*50_000_000
            image,_=scene(i,target=True,pose=(675.,0.,0.))
            ready=iter([sensor+30_000_000,sensor+31_000_000])
            rig.frame(q,i,sensor,sensor+10_000_000,image,clock=lambda:next(ready))
    _,stream=load(path)
    cameras=stream["camera"]
    assert cameras[0]["opponent_mm"] is None
    assert any(v["opponent_mm"] is not None for v in cameras)
    assert all(r["ready_ns"]-r["sensor_ns"]==31_000_000 for r in cameras)


def test_static_station_survey(cases,tmp_path):
    from .static import check_stations
    opts=modify(tmp_path,paths(cases),"log",lambda x:x.update(events=x["events"][-20:]))
    survey=tmp_path/"measurement.csv"
    survey.write_text("sample,id4_x_mm,id4_y_mm,id4_cw_deg,id6_x_mm,id6_y_mm,id6_cw_deg\n"
                      "SYN-ideal_fixed,770,500,0,1250,501,-0.2\n",encoding="utf8")
    result=check_stations(survey,[opts["log"]],read(opts["lens"]),read(opts["settings"]))
    assert result["observed_max_mm_deg"]==pytest.approx([1.,.2],abs=.001)
    with pytest.raises(ValueError,match="duplicate station"):
        check_stations(survey,[opts["log"]]*2,read(opts["lens"]),read(opts["settings"]))


def test_regular_light_not_accepted():
    header=dict(clock="CLOCK_BOOTTIME",source="synthetic",run_id="A",boot="B")
    rows=[dict(sensor_ns=100_000_000*i,level=(i//6%2)*255,exposure_us=1000.) for i in range(40)]
    with pytest.raises(ValueError,match="aperiodic"):
        ClockMap(header,dict(header,light=rows),rows,dict(mode="optical",overhead_levels=[30,200],
                    onboard_levels=[30,200],onboard_readout_bound_ms=5.,rate_error_ppm=50.))
