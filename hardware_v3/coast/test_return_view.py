"""Projection and geometry checks only. All inputs, including survey fixtures, are synthetic."""
from copy import deepcopy
import json

import numpy as np
import pytest

from hardware_v3.coast import return_view as rv
from hardware_v3.rival.rig import plane_to_pixel
from hardware_v3.rival.tracker import NOMINAL

CAR = (1500.,1000.)


def test_locked_heading_front_rear_and_blind_zone():
    points = [(1950,1100),(1050,1100),(1319.5,1000),(1680.5,1000),(1500,1600)]
    result = rv.observe(CAR,points,details=True)
    assert result["source"]=="synthetic" and result["scope"]=="geometry_only"
    assert result["visible"]==result["center_visible"]==[0,1]
    assert result["front"]==result["front_center"]==[1]
    assert result["rear"]==result["rear_center"]==[0]
    assert [p["reason"] for p in result["pieces"][2:]]==["outside_roi"]*3
    assert all(p["rectified_uv_px"] is None for p in result["pieces"][2:])
    # A field +Y displacement is left on the west-facing front imager and
    # right on the rear one. Compare against the synthetic renderer directly.
    for i,(name,sign) in enumerate((("rear",1),("front",-1))):
        pix = result["pieces"][i]["rectified_uv_px"]
        xyz = [CAR[0]-points[i][0],CAR[1]-points[i][1],1.]
        q = plane_to_pixel(name,plane_z_mm=17.) @ xyz
        np.testing.assert_allclose(pix,q[:2]/q[2],rtol=0,atol=.001)
        assert sign*(pix[0]-160.)>0
    json.dumps(result,allow_nan=False)


def test_partial_near_far_and_equal_height_tops():
    points = [(1500-d,1000.) for d in (240,350,417,1200,1300,-240,-350,-1200)]
    res = rv.observe(CAR,points)
    assert res["visible"]==[1,2,6]
    assert res["center_visible"]==[0,1,2,3,5,6,7]
    assert res["front_center"]==[0,1,2,3]
    assert res["rear_center"]==[5,6,7]
    assert "pieces" not in res
    with_details = rv.observe(CAR,points,details=True)
    pieces = with_details.pop("pieces")
    assert with_details==res
    assert pieces[0]["reason"]==pieces[3]["reason"]=="rim_outside_roi"
    assert pieces[4]["reason"]=="outside_roi"


@pytest.mark.parametrize("sign",(-1,1))
def test_optional_opponent_hides_center_or_just_rim(sign):
    # With local enemy depth 400 its furthest shadow on the 17 mm plane
    # ends at 116+(547-116)*223/100. Only the 1100 mm rim intersects it.
    points = [(1500+sign*d,1000) for d in (800,1100,1175,-800)]
    opponent = (1500+sign*400,1000)
    assert rv.observe(CAR,points)["visible"]==[0,1,2,3]
    res = rv.observe(CAR,points,opponent_mm=opponent,details=True)
    assert res["center_visible"]==[1,2,3]
    assert res["visible"]==[2,3]
    assert [p["reason"] for p in res["pieces"]]==[
        "center_shadow","rim_shadow","full_disc","full_disc"]
    assert rv.observe(CAR,points)["visible"]==[0,1,2,3]


def _survey():
    # Project the stock field.survey rectangle to make a smaller fitted
    # domain than the default synthetic FOV. No camera or hardware required.
    planes = {}
    for k,sign in (("front",1),("rear",-1)):
        xy = sign*np.array([(280,-250),(280,250),(950,900),(950,-900)],float)
        px = np.column_stack((xy,np.ones(4))) @ plane_to_pixel(k,plane_z_mm=17.).T
        planes[k] = dict(frame="robot",camera=k,source="synthetic",plane_z_mm=17.,
            plane_points_mm=xy.tolist(),image_points=(px[:,:2]/px[:,2:]).tolist(),
            pixels_per_mm=1.,image_size_px=[320,192],mount="stock")
    return planes


def test_supplied_survey_domain_and_multiple_calls():
    planes = _survey()
    before = deepcopy(planes)
    view = rv.ReturnView(planes)
    pts = [(1200.,1000.),(1180.,1000.),(2500.,1000.)]
    assert rv.observe(CAR,pts)["visible"]==[0,1,2]
    res = view.observe(CAR,pts)
    assert res["center_visible"]==[0,1] and res["visible"]==[1]
    assert res==rv.observe(CAR,pts,planes=planes)
    assert view.observe(CAR,[])["visible"]==[]
    assert view.observe(CAR,pts)==res and planes==before
    with pytest.raises(ValueError,match="optical centers"):
        view.observe(CAR,pts,opponent_mm=(2200,1000))
    assert rv.ReturnView(planes,centers=NOMINAL).observe(
        CAR,pts,opponent_mm=(2200.,1000.))["visible"]==[1]


def test_bad_calibration_domain_and_wrong_direction():
    planes = _survey()
    with pytest.raises(ValueError,match="front and rear"):
        rv.ReturnView({"front":planes["front"],"near":planes["rear"]})
    for key,value in (("plane_z_mm",0),("camera","rear"),("source","pi"),
                      ("frame","field"),("plane_points_mm",planes["rear"]["plane_points_mm"])):
        bad = deepcopy(planes)
        bad["front"][key] = value
        with pytest.raises(ValueError):
            rv.ReturnView(bad)


@pytest.mark.parametrize("bad",[None,(1.,),(1,2,3),(np.nan,1.),(1.,np.inf),("1",2)])
def test_invalid_coordinate_never_treated_as_visibility(bad):
    with pytest.raises(ValueError,match="finite"):
        rv.observe(CAR,[bad])
    with pytest.raises(ValueError,match="finite"):
        rv.observe(bad,[])
