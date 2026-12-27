"""Synthetic geometry and offline interface tests, not optical acceptance."""
import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from hardware_v3.electronics.calibrate_rig import CAMS, POINTS, target, fit, template, convert
from hardware_v3.electronics.check_hardware import X, SIDE, project, inspect
from strategy_v2.mind_camera import combine
from vision.detect import Calibration


def ideal(name):
    off=0 if name in ("front","rear") else SIDE-X
    return np.array([project(x-off,y) for x,y in POINTS],np.float32)


@pytest.mark.parametrize("name",CAMS)
def test_reprojection(name):
    uv=ideal(name)
    cfg,m=fit(name,uv,1920,1080,1.)
    assert m["max_mm"]<.01
    cal=Calibration(cfg)
    obs=cv2.perspectiveTransform(uv[:,None,:],cal.transform).reshape(-1,2)
    predicted=[cal.to_field(xy,(1500,1000,90)) for xy in obs]
    expected=np.array([(1500.-r,1000.+x) for x,r in target(name)])
    assert np.max(np.abs(predicted-expected))<.01
    uv[-1,1]+=100
    with pytest.raises(ValueError): fit(name,uv,1920,1080,10.)


def test_rig_csv_and_combination(tmp_path):
    src=tmp_path/"targets.csv"
    template(src)
    rows=list(csv.reader(src.read_text().splitlines()))
    for row in rows[1:]:
        row[-2:]=ideal(row[0])[int(row[1])]
    with src.open("w",newline="") as f:csv.writer(f).writerows(rows)
    convert(src,tmp_path/"out",1920,1080,1.,True)
    obs={}
    for key in CAMS:
        poly=(target(key)[:4]+np.array([1500.,1000.])).tolist()
        obs[key]=(0.2,dict(frame="field",units="mm",visible_polygon_mm=poly,pieces=[]))
    group=combine(obs)
    assert len(group["visible_regions_mm"])==4
    assert not group["visible_polygon_mm"]


def test_mass_strict_and_limits():
    ok=dict(max_length_mm=294,max_width_mm=294,max_height_mm=290,mass_g=2450,
            laser_max_mw=.5,converter_loaded_min_v=9.,converter_max_v=12.6,
            motor_branch_peak_a=4,compute_branch_peak_a=3,pack_rated_continuous_a=10,
            latency_p99_ms=75,laser_review=True,power_review=True,stop_button_test=True,
            link_loss_test=True,collision_brake_test=True,cable_sweep=True,yaw_axis_signs=True,
            sensor_coverage_test=True)
    assert inspect(ok)["all_screens_pass"]
    for k,v in [("mass_g",2500),("laser_max_mw",1.1),("max_length_mm",301),("power_review",False)]:
        assert not inspect(ok|{k:v})["all_screens_pass"]
    with pytest.raises(ValueError): inspect(ok|{"mass_g":float("nan")})
