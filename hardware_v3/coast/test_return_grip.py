"""Raw force checks and one free MuJoCo step. No observation controller required."""
import numpy as np
import pytest

from strategy_v2 import mini_grip_ref as ref
from hardware_v3.coast import return_grip as grip, short_play as sim


@pytest.fixture(scope="module")
def model():
    return sim.field()


def test_modes_and_reference(model):
    assert grip.MODES == ("fixed","lower","brake_F","brake_B","brake_L","brake_R","brake_all","drive_all")
    for mode in grip.MODES:
        drive = grip.build(model, mode)
        dr = np.asarray(ref.PROFILES["lower" if mode == "lower" else "fixed"], dtype=ref.F)
        index = 0 if mode in ("lower","fixed") else ref.MODES.index(mode)
        for start, goal in (((.35,-.02),(-.2,.25)), ((0.,.40),(0.,.648)),
                            ((.54,0.),(.648,0.)), ((-.15,.2),(0.,0.))):
            v, u = np.array(start), np.array(goal)
            expected = ref.force(1, v, ref._speed_cap(ref.pair(u), dr), dr, index)
            value = drive(v_m_s=v, target_m_s=u)
            np.testing.assert_array_equal(value, expected)
            np.testing.assert_array_equal(v, start)
            np.testing.assert_array_equal(u, goal)
            assert value.dtype == np.float32
    with pytest.raises(ValueError, match="mode"):
        grip.build(model, "stock")


@pytest.mark.parametrize("face,force_axis", [
    ("F",(-1.,0.)), ("B",(1.,0.)), ("L",(0.,1.)), ("R",(0.,-1.))])
def test_west_facing_brake_vs_drive(model, face, force_axis):
    axis = np.asarray(force_axis)
    v, zero = -.25*axis, np.zeros(2)
    nominal = grip.build(model, "fixed")(v, zero)
    np.testing.assert_allclose(nominal, model.body_mass[1]*1.8*axis, atol=5e-7)
    for mode in grip.MODES[2:]:
        drive = grip.build(model, mode)
        scale = ref.SCALE if mode in ("brake_"+face, "brake_all") else 1.
        np.testing.assert_allclose(drive(v, zero), nominal*scale, atol=5e-7)
        scale = ref.SCALE if mode == "drive_all" else 1.
        np.testing.assert_allclose(drive(zero, -v), nominal*scale, atol=5e-7)


def test_lower_speed_cap_before_force(model):
    drive = grip.build(model, "lower")
    # The firmware reference multiplies in float32 before clipping, including
    # when an exact decimal speed would lie on the rounding boundary.
    _, speed, lateral, *_ = np.asarray(ref.PROFILES["lower"],dtype=ref.F)
    # At the profile ceiling a larger smoothed target adds no force.
    for v, target in (((speed,0.),(.648,0.)), ((0.,speed*lateral),(0.,.648))):
        np.testing.assert_allclose(drive(v,target), [0.,0.], atol=1.e-6)
    for bad in ((np.nan,0.), (0.,np.inf), (0.,), (0.,0.,0.)):
        with pytest.raises(ValueError, match="finite planar"):
            drive(bad,[0.,0.])
        with pytest.raises(ValueError, match="finite planar"):
            drive([0.,0.],bad)


def test_single_step_no_double_gmr_or_mass(model):
    drive = grip.build(model, "fixed")
    world = sim.setup(model, 100, "center", False, False)
    world.qpos[:2] = [.86, 1.]
    sim.apply_floor(model, world, ref.PROFILES["fixed"][0])
    before = world.qfrc_applied[2:].copy()
    target = np.array([.03,-.02])
    world.qfrc_applied[:2] = drive(world.qvel[:2], target)
    np.testing.assert_array_equal(world.qfrc_applied[2:], before)
    sim.mj.mj_step(model, world)
    assert not world.ncon
    np.testing.assert_allclose(world.qvel[:2], target*model.opt.timestep/.035, atol=1.e-9)


def test_wrong_physics_or_orientation(monkeypatch):
    m = sim.field()
    m.opt.timestep *= 2
    with pytest.raises(ValueError, match="timestep"):
        grip.build(m,"fixed")
    m.opt.timestep /= 2
    m.body_mass[1] *= 2
    with pytest.raises(ValueError, match="mass"):
        grip.build(m,"fixed")
    m.body_mass[1] /= 2
    m.jnt_axis[1,1] = -1.
    with pytest.raises(ValueError, match="slides"):
        grip.build(m,"fixed")
    m.jnt_axis[1,1] = 1.
    monkeypatch.setattr(grip, "SIDE", 0)
    with pytest.raises(ValueError, match="west-facing"):
        grip.build(m,"fixed")
