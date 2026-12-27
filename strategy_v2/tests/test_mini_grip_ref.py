"""Offline verification of field/body directions and the constrained acceleration."""
import json
import math

import numpy as np
import pytest

from strategy_v2 import mini_grip_ref as g


@pytest.mark.parametrize("side",[0,1])
@pytest.mark.parametrize("mode,body",[(1,(1.,0.)),(2,(-1.,0.)),(3,(0.,1.)),(4,(0.,-1.))])
def test_braking_follows_the_force_not_the_incoming_face(side,mode,body):
    field=np.array(body)*([1,-1] if side==0 else [-1,1])
    dr=np.array(g.PROFILES["lower"],dtype="f")
    regular=1.8*1.8*.8*(.75 if body[1] else 1.)*field
    for m in range(7):
        result=g.force(side,-.25*field,[0,0],dr,m)
        assert result.dtype==np.float32
        np.testing.assert_allclose(result,regular*(.8 if m in (mode,5) else 1.),atol=5e-7)
        # Same acceleration sign, but starting at rest should select drive.
        drive=g.force(side,[0,0],.25*field,dr,m)
        np.testing.assert_allclose(drive,regular*(.8 if m==6 else 1.),atol=5e-7)


def test_original_force_and_diagonal_clipping():
    dr=np.array(g.PROFILES["lower"])
    v=np.array([.02,.35])
    u=np.array([.05,0.])
    error=u-v
    expected=1.8*error*min(1/.035,1.8*.8/math.hypot(*error))*[1.,.75]
    old=g.force(0,v,u,dr,0)
    np.testing.assert_allclose(old,expected,atol=5e-7)
    # Dominant negative field Y = body left for red, even while X speeds up.
    reduced=g.force(0,v,u,dr,3)
    assert reduced[0]==old[0] and abs(reduced[1])<abs(old[1])
    np.testing.assert_array_equal(g.force(1,v,u,dr,4),reduced)
    np.testing.assert_array_equal(g.force(0,v,u,dr,6),old)
    # X is accelerating, Y is braking. The total dot product is negative.
    # A global braking flag would wrongly put X under the brake cap.
    v,u=[.01,.20],[.31,.15]
    assert np.dot(v,np.subtract(u,v))<0
    old=g.force(0,v,u,dr,0)
    np.testing.assert_array_equal(old,g.force(0,v,u,dr,5))
    assert g.force(0,v,u,dr,6)[0]<old[0]
    # A 45 degree error does not hit the 80% per-axis cap.
    v,u=[.324,.324],[-.324,-.324]
    old=g.force(0,v,u,dr,0)
    for mode in range(1,7):
        np.testing.assert_array_equal(g.force(0,v,u,dr,mode),old)


def test_decaying_error_does_not_change_nominal_time_constant():
    dr=g.PROFILES["fixed"]
    for mode in range(7):
        force=g.force(1,[.10,.20],[.09,.21],dr,mode)
        np.testing.assert_allclose(force,1.8*np.array([-.01,.01])/.035,atol=1.e-6)
        np.testing.assert_array_equal(g.force(1,[0.,0.],[0.,0.],dr,mode),[0.,0.])


def test_gmr_reversal_clocks_and_coupling():
    stock=g.trace("brake_and_strafe","fixed",0,False)
    clear=g.trace("brake_and_strafe","fixed",0,True)
    np.testing.assert_allclose(stock["target"][0],[.288,.01],atol=1.e-7)
    np.testing.assert_allclose(clear["target"][0],[0.,.01],atol=1.e-7)
    np.testing.assert_allclose(clear["target"][2],[-.01,.02],atol=1.e-7)
    np.testing.assert_array_equal(clear["target"][:,1],stock["target"][:,1])
    assert clear["velocity"][1,0]>0 and clear["velocity"][1,1]<stock["velocity"][1,1]
    assert g.metrics(clear,"brake_and_strafe")["target_reversed_ms"]==10
    assert g.metrics(clear,"brake_and_strafe")["velocity_reversed_ms"]>10
    white=g.trace("brake_and_strafe","fixed",0,True,1)
    for field in ("force","target","velocity","mm"):
        np.testing.assert_array_equal(clear[field],white[field])
    np.testing.assert_allclose(clear["mm"][1],clear["velocity"][1]*5.,atol=1e-6)


@pytest.mark.parametrize("bad",[
    (2,[0,0],[0,0],g.PROFILES["fixed"],1),
    (1,[0,0],[0,0],g.PROFILES["fixed"],7),
    (1,[0,0],[.1,float("nan")],g.PROFILES["fixed"],0),
    (1,[0],[0,0],g.PROFILES["fixed"],0),
    (1,[0,0],[0,0],[0,1,1],0),
    (1,[0,0],[0,0],[0,1,-1,1],0),
])
def test_bad_inputs(bad):
    with pytest.raises(ValueError):
        g.force(*bad)


def test_reversal_report():
    data=g.report()
    assert data==json.loads(g.ARCHIVE.read_text(encoding="utf8"))
    for profile in data["runs"].values():
        for case,mode in (("forward_to_back","brake_B"),("back_to_forward","brake_F"),
                          ("left_to_right","brake_R"),("right_to_left","brake_L")):
            row=profile[case]
            assert row[mode]==row["brake_all"]
            for other in g.MODES[1:5]:
                if mode!=other:
                    assert row[other]==row["nominal"]
    high=data["runs"]["fixed"]["fast_back"]
    assert high["nominal"]["earlier_ms"]>0
    assert high["brake_B"]["clear"]["overrun_mm"]>high["nominal"]["clear"]["overrun_mm"]
