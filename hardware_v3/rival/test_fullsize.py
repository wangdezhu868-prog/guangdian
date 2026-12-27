"""CPU-only detector-grid invariance and native threshold regression."""
import cv2
import numpy as np
import pytest

from hardware_v3.rival.rig import ideal_calibrations
from hardware_v3.rival.tracker import RivalTracker
from rival_vision.infer import GroundDetector, decode
from rival_vision.pipeline import CameraStack


cv2.setNumThreads(1)
pose=(900.,950.,0.)
sizes=[(320,192),(640,480),(1920,1080),(160,96),(961,539)]


def front_config(size):
    # Use the detector's full width/height coordinate convention, not
    # independent lenses whose visible edges or principal points may differ.
    cfg=ideal_calibrations(plane_z_mm=17.)["front"]
    ratio=np.array(size)/[320,192]
    scaled=np.asarray(cfg["image_points"])*ratio
    return {"front":dict(cfg,image_size_px=list(size),image_points=scaled.tolist())}


def field(u=154.,v=61.,below=1.,logit=7.):
    z=np.zeros((1,7,24,40),np.float32)
    z[:,0]=-9.
    i,j=int(u//8),int(v//8)
    z[0,:,j,i]=[logit,u/8.-i,v/8.-j,-3,-4,3,-below/8.]
    return z


def observe(size,**kwargs):
    return decode(field(**kwargs),"front",.2,*size,.45)[0]


@pytest.mark.parametrize("size",sizes)
def test_image_grid_preserves_mm_covariance_and_filter(size):
    tr=RivalTracker(front_config(size))
    ref=RivalTracker(front_config((320,192)))
    for i in range(12):
        kwargs=dict(u=147.+2*i,v=61.-.25*i)
        d=observe(size,**kwargs)
        native=observe((320,192),**kwargs)
        assert "detector_size_px" not in native
        if size!=(320,192): assert d["detector_size_px"]==[320,192]
        np.testing.assert_allclose(np.array(d["contact_uv"])*[320,192]/size,native["contact_uv"])
        m=tr.cameras["front"].project(d,pose)
        m0=ref.cameras["front"].project(native,pose)
        np.testing.assert_allclose(m.xy,m0.xy,atol=.005)
        np.testing.assert_allclose(m.covariance,m0.covariance,atol=.02,rtol=1e-5)
        t=(i+1)*.05
        f=tr.update([dict(d,time_s=t)],lambda _:pose,t+.01)
        f0=ref.update([dict(native,time_s=t)],lambda _:pose,t+.01)
        if not i:
            assert f is f0 is None
        else:
            np.testing.assert_allclose(f.xy,f0.xy,atol=.005)
            np.testing.assert_allclose(f.velocity,f0.velocity,atol=.01)
            np.testing.assert_allclose(f.sigma_mm,f0.sigma_mm,atol=.005)


@pytest.mark.parametrize("size",sizes)
def test_scaled_gates(size):
    camera=RivalTracker(front_config(size)).cameras["front"]
    camera.project(observe(size,below=3.),pose)
    # Proposal +4 detector pixels, final projection +3. Do not weaken or
    # tighten earlier native filtering by rounding raw image coordinates.
    with pytest.raises(ValueError,match="center_outside_box"):
        camera.project(observe(size,below=3.5),pose)
    assert decode(field(below=4.),"front",.2,*size,.45)
    assert not decode(field(below=4.125),"front",.2,*size,.45)
    with pytest.raises(ValueError,match="ill_conditioned"):
        camera.project(observe(size,v=35.,logit=.5),pose)
    d=observe(size)
    sx,sy=np.array(size)/[320,192]
    with pytest.raises(ValueError,match="bbox_clipped"):
        camera.project(dict(d,bbox_xyxy=[150*sx,38*sy,157*sx,64*sy]),pose)
    with pytest.raises(ValueError,match="uncalibrated_area"):
        camera.project(dict(d,bbox_xyxy=None,contact_uv=[1.8*sx,61*sy]),pose)


@pytest.mark.parametrize("grid",[(0,192),[320],[-1,1],[320,192.01],[np.nan,192]])
def test_bad_detector_grid(grid):
    c=RivalTracker(front_config((320,192))).cameras["front"]
    with pytest.raises(ValueError,match="detector_size"):
        c.project(dict(observe((320,192)),detector_size_px=grid),pose)


def test_pipeline_threshold_native_and_resized():
    detector=GroundDetector(threads=1)
    assert detector.threshold==.45
    for size in ((320,192),(1920,1080)):
        stack=CameraStack(front_config(size),detector=detector,chess=object())
        tr=stack.tracker
        assert tr.options["min_score"]==detector.threshold
        # Zero logit -> .50. The standalone default of .60 must not leak
        # through CameraStack into a detector explicitly calibrated at .45.
        assert not decode(field(logit=-.3),"front",.2,*size,detector.threshold)
        for t in (.1,.2):
            d=decode(field(logit=0.),"front",t,*size,detector.threshold)[0]
            fix=tr.update([d],lambda _:pose,t+.01)
        assert fix is not None
        with pytest.raises(ValueError,match="confidence"):
            tr.cameras["front"].project(d,pose)
