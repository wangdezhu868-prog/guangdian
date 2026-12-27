"""Interface and geometry checks only. Never label a synthetic frame as measured."""
import numpy as np
import pytest
from hardware_v3.far_gate.optical_test import rows
from hardware_v3.far_gate.native import native,mapping,xy,TO_VIEW
from hardware_v3.far_gate.compare import compare
from hardware_v3.far_gate.second import reconsider
def test_undistorted_geometry_and_wrong_size():
    a=rows("HQ16")
    u,h=mapping(a)
    assert u["max_error_mm"]<.05
    q=np.array([[z["u"],z["v"]] for z in a])
    pts=np.array([[z["x_mm"],z["y_left_mm"]] for z in a])
    np.testing.assert_allclose(xy(q,h),xy(pts,TO_VIEW),atol=.05)
    with pytest.raises(ValueError):native(np.zeros((512,512,3),np.uint8),a)
    with pytest.raises(ValueError):mapping(a[::-1])
def test_reject_wrong_source_and_borders():
    with pytest.raises(ValueError):compare(rows("W31_HD"),None,None,None)
    assert reconsider([dict(x_mm=2070.,y_left_mm=320.)],None,None)==([],[])
def test_one_pass_empty_camera():
    a=rows("W31_HD")
    info,patch=native(np.full((1080,1920,3),130,np.uint8),a)
    assert info["source"]=="synthetic" and patch.shape==(512,512,3)
    assert np.all(patch==130)
