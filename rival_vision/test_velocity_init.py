"""Camera geometry, two-exposure initialization, and native Kalman contracts."""
from copy import deepcopy

import numpy as np
import pytest

from hardware_v3.rival.rig import ideal_calibrations, plane_to_pixel
from hardware_v3.rival.tracker import CHI2_GATE_2D_99, NOMINAL, RivalTracker
from .velocity_init import make


KINDS = ("native", "wide", "two")
POSE = (1500., 1000., 0.)


def ego(t):
    return POSE


def row(t, x=750., y=0., cam="front", **edits):
    u,v,w = plane_to_pixel(cam) @ [x,y,1.]
    return dict(dict(camera=cam, time_s=t, image_size_px=[320,192], confidence=.95,
                     contact_confidence=.95, contact_uv=[u/w,v/w], contact_type="center"),
                **edits)


def build(kind, threshold=.45):
    return make(kind, ideal_calibrations(plane_z_mm=17.), NOMINAL, threshold)


def measurement(tracker, obs):
    return tracker.cameras[obs["camera"]].project(obs, POSE, **tracker.options)


def test_factory_keeps_original_tracker_and_detector_cut():
    assert type(build("native")) is RivalTracker
    for kind in KINDS:
        t = build(kind,.75)
        assert isinstance(t,RivalTracker)
        assert (t.sigma_accel,t.max_age,t.skew,t.timeout) == (4500.,.30,.035,.45)
        assert t.update([row(.1,confidence=.7)],ego,.1) is None
        assert t.rejected["confidence"] == 1 and not t.hits
    with pytest.raises(ValueError,match="initialization"):
        build("unknown")


@pytest.mark.parametrize("dt",[.015,.05,.15])
def test_two_point_is_full_linear_error_propagation_at_latest_exposure(dt):
    tr = build("two")
    a,b = row(.1,710.,-72.),row(.1+dt,710.+150.*dt,-72.+480.*dt,confidence=.64)
    m1,m2 = measurement(tr,a),measurement(tr,b)
    # Different processing delays. Only the difference of exposure times sets velocity.
    assert tr.update([a],ego,.11) is None
    fix = tr.update([b],ego,b["time_s"]+.071)
    assert tr.hits == 2 and fix.time_s == b["time_s"] and fix.cameras == ("front",)
    np.testing.assert_allclose(fix.xy,m2.xy,atol=1e-8)
    np.testing.assert_allclose(fix.velocity,(m2.xy-m1.xy)/dt,atol=1e-8)
    np.testing.assert_allclose(fix.sigma_mm,np.sqrt(np.diag(m2.covariance)))
    # Independent [e1, e2, a] errors transformed in a single matrix product.
    cov = np.zeros((6,6))
    I = np.eye(2)
    cov[:2,:2] = m1.covariance
    cov[2:4,2:4] = m2.covariance
    cov[4:,4:] = tr.sigma_accel**2 * I
    J = np.block([[0*I,I,0*I],[-I/dt,I/dt,-I*dt/2.]])
    np.testing.assert_allclose(tr.P,J@cov@J.T,atol=1e-7)
    assert abs(tr.P[0,3]) > 1e-6
    assert np.linalg.eigvalsh(tr.P).min() > 0.
    np.testing.assert_allclose(tr.P,tr.P.T,atol=1e-10)


def test_two_point_uses_fused_measurements_and_counts_a_group_only_once():
    tr = build("two")
    first = [row(.09,720,720,"front"), row(.1,720,720,"right")]
    second = [row(.19,720,720,"front"), row(.2,730,710,"right")]
    assert tr.update(first,ego,.12) is None and tr.hits == 1
    start = tr.x[:2].copy()
    # Native covariance intersection at the most recent accepted time.
    t,z,R = build("native")._joint([measurement(tr,s) for s in second])
    fix = tr.update(second,ego,.22)
    assert fix.time_s == t == .20 and fix.cameras == ("front","right")
    np.testing.assert_allclose(fix.xy,z)
    np.testing.assert_allclose(fix.velocity,(z-start)/.1)
    np.testing.assert_allclose(tr.P[:2,2:],R/.1)


def test_wide_changes_gain_but_keeps_the_native_confirmation_gate():
    tr = build("wide")
    normal = build("native")
    free_prior = build("native")
    for tracker in (tr,normal,free_prior):
        assert tracker.update([row(.1)],ego,.11) is None
    assert tr.P[2,2] == tr.P[3,3] == 1000.**2
    assert normal.P[2,2] == 500.**2
    free_prior.P = tr.P.copy()
    # Construct a point which a widened motion gate would let through.
    outlier = row(.15,y=170.)
    m = measurement(tr,outlier)
    def distance(track):
        x,P = track._predict(.15)
        d = m.xy-x[:2]
        return d@np.linalg.solve(P[:2,:2]+m.covariance,d)
    assert distance(free_prior) < CHI2_GATE_2D_99 < distance(normal)
    for tracker in (tr,normal):
        assert tracker.update([outlier],ego,.16) is None
        assert tracker.rejected["motion_gate"] == 1
        assert tracker.hits == 1 and tracker.last == .1
    second = row(.17,y=35.)
    wide_fix = tr.update([second],ego,.19)
    assert wide_fix == free_prior.update([second],ego,.19)
    np.testing.assert_allclose(tr.P,free_prior.P)
    assert wide_fix.velocity[1] > normal.update([second],ego,.19).velocity[1]


@pytest.mark.parametrize("kind",KINDS)
def test_rejected_samples_timeout_and_restart(kind):
    tr = build(kind)
    assert tr.update([row(.1)],ego,.1) is None
    assert tr.update([row(.1)],ego,.102) is None and tr.rejected["duplicate"] == 1
    assert tr.update([row(.11)],ego,.11) is None and tr.rejected["too_close"] == 1
    assert tr.update([row(.12)],lambda _:None,.12) is None and tr.rejected["pose_missing"] == 1
    assert tr.update([row(.13,occluded=True)],ego,.13) is None
    assert tr.update([row(.15,y=14.)],ego,.17) is not None
    assert tr.update([row(.16)],ego,.46) is None
    assert tr.update([row(.5)],ego,.46) is None
    assert tr.rejected["stale_or_future"] == 2 and tr.hits == 2
    assert tr.update([],ego,.49) is None
    # The first hit of a replacement track may arrive in the timeout call.
    fresh = build(kind)
    for t in (tr,fresh):
        assert t.update([row(.58,y=-100.)],ego,.6) is None
        assert t.hits == 1 and t.last == .58
    np.testing.assert_array_equal(tr.P,fresh.P)
    assert tr.update([row(.64,y=-90.)],ego,.65) == fresh.update([row(.64,y=-90.)],ego,.65)
    np.testing.assert_array_equal(tr.P,fresh.P)
    with pytest.raises(ValueError,match="clock reversed"):
        tr.update([],ego,.1)
    tr.reset()
    assert tr.hits == 0 and tr.x is None and tr.P is None and not tr.rejected
    assert tr.update([row(.01)],ego,.02) is None and tr.hits == 1


@pytest.mark.parametrize("kind",["wide","two"])
def test_after_confirmation_the_original_kalman_update_runs_unchanged(kind):
    tr = build(kind)
    tr.update([row(.1)],ego,.11)
    tr = deepcopy(tr)  # FrontShadow uses an isolated copy during an optional exposure.
    assert tr.update([row(.16,y=24.)],ego,.17) is not None
    ref = build("native")
    for key in ("x","P","last","hits","seen","now","rejected"):
        setattr(ref,key,deepcopy(getattr(tr,key)))
    third = [row(.27,y=53.)]
    fix = tr.update(third,ego,.3)
    assert fix is not None and fix == ref.update(third,ego,.3)
    np.testing.assert_array_equal(tr.P,ref.P)


@pytest.mark.parametrize("kind",KINDS)
def test_ingest_preserves_actual_exposure_and_inhibits_unsynced_gold(kind):
    class Gold:
        golden = True
        def __init__(self):
            self.values = []
        def camera(self,t,packet,xy):
            self.values.append((t,xy))
            return True
    loop = Gold()
    tr = build(kind)
    def ingest(t,front):
        packet = dict(time_s=t,frame="field",units="mm",pieces=[],views=["front","rear"])
        return tr.ingest(loop,[row(front)],ego,t+.01,packet,view_times={"front":front,"rear":t})
    assert ingest(.1,.1) is None and tr.hits == 1
    assert ingest(.2,.18) is None and tr.hits == 2 and tr.last == .18
    assert tr.rejected["gold_unsynced"] == 1 and loop.values == [(.1,None),(.2,None)]
    assert ingest(.2,.19) is None and tr.rejected["packet_age"] == 1
    fix = ingest(.3,.3)
    assert fix.time_s == .3 and loop.values[-1] == (.3,fix.xy)
