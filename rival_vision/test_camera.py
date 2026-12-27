"""Deterministic geometry and fail-closed contract tests. No physical I/O."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from hardware_v3.rival.rig import ideal_calibrations
from hardware_v3.rival.tracker import NOMINAL
from rival_vision.capture_eval import evaluate
from rival_vision.infer import GroundDetector,decode
from rival_vision.pipeline import CameraStack
from rival_vision.scenes import scene,intrinsics,project
from rival_vision.evaluate import inverse


def test_pixel_convention():
    uv=project(np.array([785.,-135.,0.]),intrinsics())
    meta=np.zeros(15)
    meta[10:13]=[31,240,1.]
    np.testing.assert_allclose(inverse(uv,meta),[785.,-135.],atol=1.e-8)


def test_peak_pixel_and_box_scaling():
    z=np.zeros((1,7,24,40),np.float32)
    z[:,0]=-9.
    z[0,:,7,19]=[8,.25,.625,-3,-4,3,1.]
    d=decode(z,"front",.5,1920,1080,.45)[0]
    assert d["image_size_px"]==[1920,1080]
    np.testing.assert_allclose(d["contact_uv"],[154*6,61*1080/192])
    z[0,3,7,19]=-25
    assert not decode(z,"front",.5,1920,1080,.45)
    z[0,3,7,19]=float("inf")
    assert not decode(z,"front",.5,1920,1080,.45)


def test_bench_same_view_parallel_and_stale():
    cals=ideal_calibrations(plane_z_mm=17.,max_depth_mm=1100)
    for v in cals.values():v["pixels_per_mm"]=.5
    stack=CameraStack(cals)
    pose=lambda t:(470.,950.,0.)
    frames={name:(t,scene(seed,target=present,pose=(650.,15.,.2))[0]) for name,t,seed,present in
            (("front",.12,726161,True),("rear",.117,726166,False),("left",.07,821766,True))}
    seq=stack.infer(frames,pose)
    with ThreadPoolExecutor(max_workers=2) as workers:
        par=stack.infer(frames,pose,pool=workers)
    assert seq==par
    assert set(par[1]["views"])=={"front","rear"} and par[2]
    assert stack.infer(frames,lambda _:None) is None
    class Loop:
        def camera(self,*a):raise AssertionError("old exposure must be discarded")
    assert stack.publish(Loop(),par,pose,.7) is None
    stack.reset()
    assert stack.publish(Loop(),par,pose,.12) is None


def test_real_scoring_api_with_independent_mock_pixels(tmp_path):
    cals=ideal_calibrations(plane_z_mm=17.,max_depth_mm=1200)
    (tmp_path/"front.json").write_text(json.dumps(cals["front"]))
    labels=tmp_path/"labels.csv"
    labels.write_text("image,camera,visibility,x_forward_mm,y_left_mm\na.png,front,full,650,160\nb.png,front,absent,,\n")
    for s in ("a","b"):cv2.imwrite(str(tmp_path/(s+".png")),np.zeros((192,320,3),np.uint8))
    class Ideal:
        threshold=.6
        def detect(self,im,k,t):
            uv=project(np.array([534.,-160.,0.]),intrinsics())
            return [dict(camera=k,time_s=t,image_size_px=[320,192],contact_uv=uv,contact_type="center",
                         confidence=.95,contact_confidence=.95)]
    report=evaluate(labels,tmp_path,NOMINAL,Ideal())
    assert report["within150"]==1 and report["empty_accepted"]==1
    assert report["percentiles_mm"][-1]<.01


def test_calibration_plane_guard():
    with pytest.raises(ValueError):
        CameraStack(ideal_calibrations(plane_z_mm=0.))
    detector=GroundDetector()
    with pytest.raises(ValueError):
        detector.detect(np.empty((60,40),dtype=np.uint8),"front",0.)
