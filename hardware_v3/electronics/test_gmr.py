"""Pure target checks, plus a local source check when the D/GMR archive exists."""
import os
import struct
import zipfile

import numpy as np
import pytest

from hardware_v3.electronics import chassis_link, gmr


def test_scalar_clamp_is_signed_by_request_and_limited_by_magnitude():
    f = np.float32
    assert isinstance(gmr.smooth(f(0),f(.4)),f)
    assert gmr.smooth(f(0),f(.4)) == f(.01)
    assert gmr.smooth(f(0),f(-.4)) == f(-.01)
    assert gmr.smooth(f(.3),f(.08)) == f(.08)
    assert gmr.smooth(f(.3),f(-.08)) == f(.08)
    assert gmr.smooth(f(-.3),f(.08)) == f(-.08)
    assert gmr.smooth(f(.3),f(-.3)) == f(.3)-f(.01)
    assert gmr.smooth(f(-.18),f(0)) == 0
    assert np.signbit(gmr.smooth(f(-.18),f(0)))
    assert not np.signbit(gmr.smooth(f(.18),f(0)))
    for bad in (np.nan,np.inf,-np.inf):
        with pytest.raises(ValueError):
            gmr.smooth(bad,0)
        with pytest.raises(ValueError):
            gmr.smooth(0,bad)


def test_independent_axes_and_heartbeat_holds():
    # One request held for four 10 ms ticks must still progress every tick.
    x = gmr.replay([(300,-17,2)]*4+[(0,-17,0)])
    assert x.dtype == np.float32
    np.testing.assert_allclose(x[:,0],[.01,.02,.03,.04,0.],atol=1.e-8)
    np.testing.assert_allclose(x[:,1],[-.01,-.017,-.017,-.017,-.017],atol=1.e-8)
    np.testing.assert_allclose(x[:,2],[.002,.002,.002,.002,0.],atol=1.e-8)
    assert gmr.replay([]).shape == (0,3)
    with pytest.raises(ValueError):
        gmr.replay([(0,0)])
    with pytest.raises(TypeError):
        gmr.decode_axis(.2)
    with pytest.raises(ValueError):
        gmr.decode_axis(32768)


def test_reversal_remembers_old_target_until_next_zero_or_sign_crossing():
    forward = [(300,0,0)]*31
    flip = [(-300,0,0)]*61
    x = gmr.replay(forward + flip)[:,0]
    assert x[30] == np.float32(.3)
    assert x[31] == pytest.approx(.29)
    assert x[59] > 0 and x[61] < 0
    assert x[-1] == np.float32(-.3)
    y = gmr.replay(forward + [(0,0,0)] + flip[:1])
    assert y[-2,0] == 0 and y[-1,0] == np.float32(-.01)


def test_frame_axes_and_reflections():
    # At fixed zero heading, +field Y is -body Y. Check the project's actual
    # signed wire encoder and axis exchange independently of the C comparison.
    frame = chassis_link.tx(*chassis_link.body_velocity(.19,.13,0.,0.,.65))
    body = struct.unpack(">hhh",frame[3:9])
    assert body == (190,-130,0)
    np.testing.assert_allclose(gmr.replay([body])[0],[.01,-.01,0])
    rows = np.asarray(gmr.cases())
    rotated = rows[:,[1,0,2]] * [-1,1,1]
    np.testing.assert_array_equal(gmr.replay(rotated),
                                  gmr.replay(rows)[:,[1,0,2]]*[-1,1,1])


def test_unrecognized_source_never_compiles(tmp_path,monkeypatch):
    other = tmp_path/"other.zip"
    with zipfile.ZipFile(other,"w") as z:
        for part in gmr.EXPECTED:
            z.writestr("release/"+part,b"unverified")
    monkeypatch.setattr(gmr,"_native",lambda *a: pytest.fail("must reject before compiling"))
    with pytest.raises(ValueError,match="unknown D/GMR source"):
        gmr.verify(other,"gcc")


@pytest.mark.skipif(not gmr.ARCHIVE.is_file(),reason="local original archive not installed")
def test_release_and_optional_native_parity():
    compiler = os.environ.get("GMR_TEST_CC")
    report = gmr.verify(compiler=compiler)
    assert report["source_lines"] == dict(Smooth_control=698,float_abs=726,
                                          target_limit_float=296,XYZ_Target_Speed_transition=828)
    if compiler:
        assert report["native"]["bitwise_equal"]
        assert report["native"]["axis_values"] == 3*len(gmr.cases())
    else:
        assert report["native"] is None
