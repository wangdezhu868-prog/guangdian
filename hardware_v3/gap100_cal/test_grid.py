"""Only optical math, synthetic renders and record integrity. No camera access."""
import json,shutil
import cv2
import numpy as np
import pytest
from . import layout,grid,dryrun,audit,drift,marks
from hardware_v3.field import session

cv2.setNumThreads(1)


def test_layout_and_basis():
    assert len(list(audit.points()))==96
    assert marks.codes()==session.read(layout.ROOT/"codes.json")
    for kind in layout.SETS:
        layout.verify(kind)
        fit=layout.dots(kind)
        p=fit[layout.triangles(kind)]
        twice_area=abs(np.linalg.det(p[:,1:]-p[:,:1]))
        longest=np.linalg.norm(np.diff(p[:,[0,1,2,0]],axis=1),axis=2).max(axis=1)
        assert min(twice_area/longest)>3.
        assert len(fit)==66
        assert not {tuple(q) for q in fit}&{tuple(q) for q in layout.checks(kind)}
    for j in range(4):
        np.testing.assert_allclose(audit.local(np.array([layout.turn(124.,-42.,j)]),j),[[124.,-42.]])


@pytest.mark.parametrize("cam",layout.NAMES)
def test_raw_map_projection(cam):
    im,lens,H=dryrun.scene(cam)
    fit=grid.fit(im,lens)
    assert fit["report"]["n_fit"]==66
    assert fit["report"]["held_grid"]["n"]==(18 if layout.family(cam)=="FB" else 16)
    queries=np.array([[279.5,0.],[280.5,120.],[280.5,-147.],[276.1,181.0]])
    uv=grid.world_to_raw(fit,queries)
    np.testing.assert_allclose(uv,grid.project(queries,H),atol=.65)
    np.testing.assert_allclose(grid.raw_to_world(fit,uv),queries,atol=.00001)
    assert np.isnan(grid.world_to_raw(fit,[[200.,0],[300.,-290.]])).all()
    assert np.isnan(grid.raw_to_world(fit,[[-1.,0.],[1920.,200.],[np.nan,10.]])).all()
    nominal=drift.forward(cam,drift.SCENES["nominal"],queries)
    np.testing.assert_allclose(nominal,grid.project(queries,H),atol=1e-8)


def test_valid_native_outside_rectified_canvas():
    im,lens,_=dryrun.scene()
    fit=grid.fit(im,lens)
    q=[[228.,40.],[228.,-40.]]
    uv=grid.world_to_raw(fit,q)
    assert ((uv>0.)&(uv<[1919.,1079.])).all()
    assert (grid.calibrate.rectify_pixels(lens,uv)[:,1]>1080.).all()
    np.testing.assert_allclose(grid.raw_to_world(fit,uv),q,atol=.00001)


def test_lost_node_is_a_hole():
    im,lens,H=dryrun.scene()
    p=layout.dots("FB")[13]
    u,v=np.rint(grid.project([p],H)[0]).astype(int)
    cv2.circle(im,(u,v),8,(255,255,255),-1)
    model=grid.fit(im,lens)
    assert 13 in model["report"]["missing_fit"]
    assert np.isnan(grid.world_to_raw(model,[p])).all()


def test_reject_wrong_sheet_missing_anchors_or_reflected():
    im,lens,_=dryrun.scene()
    with pytest.raises(ValueError):grid.fit(im[:,::-1],lens)
    with pytest.raises(ValueError):grid.fit(np.zeros_like(im),lens)
    with pytest.raises(ValueError):grid.fit(im[:,::2],lens)
    with pytest.raises(ValueError):grid.fit(im,dict(lens,camera="left"))
    with pytest.raises(ValueError):grid.fit(im,dict(lens,reject=["bad calibration"]))


@pytest.mark.parametrize("pitch,yaw",[(29.,0.),(33.,0.),(31.,-2.)])
def test_recalibration_distinguishes_tilt(pitch,yaw):
    for cam in ("front","left"):
        image,lens,_=dryrun.scene(cam,pitch,yaw)
        report=grid.fit(image,lens)["report"]
        assert report["n_fit"]>=55 and report["held_grid"]["p95_mm"]<.35


def test_fisheye_roundtrip():
    _,lens,_=dryrun.scene()
    lens.update(model="fisheye",D=[[0.]]*4)
    uv=np.array([[205.,112.],[1919.,148.],[117.,991.]])
    np.testing.assert_allclose(grid.calibrate.rectify_pixels(lens,grid.raw(lens,uv)),uv,atol=.0001)


def test_record_profile_and_hash(tmp_path):
    raw=tmp_path/"raw";out=tmp_path/"output"
    dryrun.session_fixture(raw,"front")
    grid.from_session(raw,raw/"lens.json","board.png",out)
    sol=grid.restore(out)
    assert sol["report"]["sensor_ns"]==30000000 and "uv" in sol
    model=session.read(raw/"lens.json")
    model["profile"]["id"]="replacement"
    session.write(raw/"bad.json",model)
    with pytest.raises(ValueError):grid.from_session(raw,raw/"bad.json","board.png",tmp_path/"wrong")
    with (out/"map.npz").open("ab") as f:f.write(b"x")
    with pytest.raises(ValueError):grid.restore(out)


@pytest.mark.skipif(shutil.which("pdftoppm") is None,reason="requires Poppler")
def test_printed_roundtrip_and_audit(tmp_path):
    solutions=[dryrun.trial(tmp_path,c,True)[0] for c in layout.NAMES]
    summary,rows=audit.evaluate(solutions)
    assert len(rows)==96
    assert summary["groups"]["99"]["center"]==48==summary["groups"]["100"]["center"]
    assert summary["groups"]["99"]["single_all_samples"]==22
    assert summary["groups"]["100"]["single_all_samples"]==36
    with pytest.raises(ValueError):audit.evaluate(solutions,solutions)
    with pytest.raises(ValueError):audit.registry([tmp_path/("fit_"+cam) for cam in layout.NAMES],"pi")
