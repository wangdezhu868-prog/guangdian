"""Temporary format fixtures and negative checks. No real-world qualification."""
import csv
import json

import pytest

from src.match_runtime import calibration as cal, control


def edit(path, mutate):
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        keys = reader.fieldnames
    mutate(rows)
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,keys)
        writer.writeheader()
        writer.writerows(rows)


def fixture(tmp_path, *, source="synthetic"):
    root = tmp_path/"forms"
    cal.template(root,setup="fixture")
    for name in ("lenses","plane"):
        (root/name).mkdir()
    # Mock Pi-format records only exercise branch selection in this temporary directory.
    (root/"test.log").write_text("fixture only")
    for c in cal.CAMERAS:
        profile = dict(id=c+"-fixture",size=[320,192],optics="fixture")
        K = [[170.,0.,160.],[0.,170.,96.],[0.,0.,1.]]
        common = dict(source=source,camera=c,profile=profile,rectified_K=K)
        lens = dict(common,model="pinhole",K=K,D=[0.]*5,reject=[])
        points = [[10,10],[300,10],[300,180],[10,180]]
        plane = dict(common,frame="robot",plane_z_mm=17,image_size_px=profile["size"],
                     lens_spec={k:lens[k] for k in ("model","K","D","rectified_K")},
                     image_points=points,plane_points_mm=points)
        for parent,data in (("lenses",lens),("plane",plane)):
            (root/parent/(c+".json")).write_text(json.dumps(data))

    def fill(rows):
        for i,r in enumerate(rows):
            r["evidence"]="test.log"
            if "camera" in r:
                r.update(forward_mm=116 if i==0 else -116,right_mm=0,height_mm=240,
                         exposure_to_ready_p95_ms=84+i)
            elif "retained" in r:
                empty=r["load"]=="empty"
                r.update(pieces=0 if empty else 5,retained="empty" if empty else "yes",
                         command_mm_s=648,ground_mm_s=648,peak_mm=120+i,allowed_mm=180,
                         v0_mm_s=540-i*18,v1_mm_s=180,interval_ms=200)
            elif "encoder_mm_s" in r:
                r.update(command_mm_s=648,ground_mm_s=648,encoder_mm_s=660-i,allowed_residual_mm_s=15)
            else:
                face = r["face"]
                r.update(run_id="trial"+face,paired="yes",command_mm_s=648,
                         direct_decel_mm_s2=1800,neutral_decel_mm_s2=1810,min_ratio=.98,
                         ready_ns=1_000_000,write_ns=2_000_000+i*1_000_000,mcu_trace=face+".csv")
                with (root/r["mcu_trace"]).open("w",newline="") as f:
                    wr = csv.writer(f)
                    wr.writerow(cal.TRACE)
                    for event,ms,speed in (("rx",0,648),("sample",5,648),("rx",10,0),
                                           ("sample",15,0),("rx",20,-648),("sample",25,-648)):
                        wr.writerow([r["run_id"],face,event,ms*1_000_000,speed])

    for name in cal.FIELDS:
        edit(root/(name+".csv"),fill)
    return root


def export(root,*,source="synthetic",reviewer="fixture"):
    path = root/"params.json"
    data = cal.export(root,path,wheel="stock",setup="fixture",source=source,reviewer=reviewer,field_limit=.65)
    assert cal.load(path) == data
    return data,path


def test_template_and_frozen_data(tmp_path):
    root = fixture(tmp_path)
    data,path = export(root)
    assert data["control"]==dict(wheel_limit_m_s=.30,enable_host_neutral_dwell=False)
    with pytest.raises(ValueError):
        control.Controller(calibration=path,enable_host_neutral_dwell=True)
    with pytest.raises(ValueError):
        control.Controller(calibration=path,wheel_limit=.65)
    sim = data["simulation"]
    assert sim["brake_scale"]==pytest.approx(dict(B=1.,F=.95,R=.90,L=.85))
    assert sim["stop_mm"]["loaded"]["F"]==124 and sim["stop_mm"]["empty"]["B"]==121
    assert sim["communication_delay_ms"]==4
    assert sim["vision_delay_ms"]==dict(front=84,rear=85)
    assert sim["slip_residual_mm_s"]["F"]==12 and data["wheel_residuals_mm_s"]["silicone"]["F"]==8
    with pytest.raises(FileExistsError):
        cal.template(root)
    with pytest.raises(FileExistsError):
        export(root)
    data["control"]["wheel_limit_m_s"]=.65
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="digest"):
        cal.load(path)


def test_explicit_opt_in_only(tmp_path):
    data,path = export(fixture(tmp_path,source="pi"),source="pi")
    assert data["control"]==dict(wheel_limit_m_s=.65,enable_host_neutral_dwell=True)
    default = control.Controller(calibration=path)
    assert default.wheel_limit==.30 and not default.enable_host_neutral_dwell
    opt = control.Controller(calibration=path,wheel_limit=.65,enable_host_neutral_dwell=True)
    assert opt.wheel_limit==.65 and opt.enable_host_neutral_dwell


@pytest.mark.parametrize("failure",["unreviewed","delay","stop","residual","slow","unknown","weak","missed"])
def test_gates(tmp_path,failure):
    root = fixture(tmp_path,source="pi")
    if failure=="delay":
        edit(root/"camera.csv",lambda rows:rows[1].update(exposure_to_ready_p95_ms="120"))
    elif failure=="stop":
        edit(root/"braking.csv",lambda rows:rows[7].update(peak_mm="190"))
    elif failure=="slow":
        edit(root/"braking.csv",lambda rows:rows[1].update(ground_mm_s="610"))
    elif failure=="residual":
        edit(root/"slip.csv",lambda rows:rows[2].update(encoder_mm_s="690"))
    elif failure=="unknown":
        edit(root/"neutral.csv",lambda rows:rows[0].update(mcu_trace=""))
    elif failure=="weak":
        edit(root/"neutral.csv",lambda rows:rows[1].update(neutral_decel_mm_s2="1450"))
    elif failure=="missed":
        edit(root/"F.csv",lambda rows:rows.pop(3))
    data,path = export(root,source="pi",reviewer="" if failure=="unreviewed" else "fixture")
    assert not data["control"]["enable_host_neutral_dwell"]
    assert data["control"]["wheel_limit_m_s"]==(.65 if failure in ("unknown","weak","missed") else .30)
    with pytest.raises(ValueError):
        control.Controller(calibration=path,enable_host_neutral_dwell=True)


@pytest.mark.parametrize("form,change",[
    ("camera",lambda r:r[0].update(plane="plane/rear.json")),
    ("braking",lambda r:r.pop()),
    ("braking",lambda r:r[0].update(wheel="silicone")),
    ("braking",lambda r:r[-1].update(retained="no")),
    ("slip",lambda r:r[0].update(encoder_mm_s="NaN")),
    ("neutral",lambda r:r[0].update(mcu_trace="B.csv")),
    ("neutral",lambda r:r[0].update(evidence="missing.bin")),
    ("F",lambda r:r[3].update(event="feedback")),
    ("F",lambda r:r[3].update(ns="5000000")),
    ("F",lambda r:r[3].update(axis_mm_s="648")),
])
def test_mismatched_inputs(tmp_path,form,change):
    root = fixture(tmp_path)
    edit(root/(form+".csv"),change)
    with pytest.raises(ValueError):
        export(root)
    assert not (root/"params.json").exists()
