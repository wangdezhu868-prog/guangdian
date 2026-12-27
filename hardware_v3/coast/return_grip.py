"""Offline force adapter for the west-facing, fixed-yaw 294 mm return trials.

Use after the controller's GMR target update and after applying disc drag.
Only assign the result to world.qfrc_applied[:2]. The original unmodified
double precision coast replay remains available via drive_force=None.
"""
import math

import mujoco as mj
import numpy as np

from hardware_v3.electronics.chassis_link import body_velocity
from strategy_v2 import mini_grip_ref as ref


# In short_play the first body is named red, but the return controller uses
# yaw pi. Its forward/left directions are -world X / +world Y (ref side 1).
SIDE = 1
MODES = ("fixed", "lower", *ref.MODES[1:])


def _validate(model):
    if ref.F(model.opt.timestep) != ref.DT:
        raise ValueError("expected the Mini reference timestep")
    if model.body(1).name != "red" or ref.F(model.body_mass[1]) != ref.MASS:
        raise ValueError("unexpected first car or mass")
    if not np.array_equal(model.geom("red_plate").size[:2], [.147, .147]):
        raise ValueError("expected 294 mm square plate")
    # There is no chassis yaw joint. The two generalized forces act in world
    # coordinates. The logical heading belongs to the controller, not the box.
    if not (model.body_parentid[1] == 0 and model.body_jntadr[1] == 0 and
            model.body_jntnum[1] == 2 and np.all(model.jnt_type[:2] == mj.mjtJoint.mjJNT_SLIDE)
            and np.array_equal(abs(model.body_quat[1]), [1., 0., 0., 0.])
            and np.array_equal(model.jnt_axis[:2], [[1., 0., 0.], [0., 1., 0.]])):
        raise ValueError("expected fixed world X and Y slides")
    budget = ref.PROFILES["fixed"][1]
    mapping = [body_velocity(x, y, math.pi, math.pi, budget)[:2]
               for x, y in ((budget, 0.), (0., budget))]
    if not np.array_equal(np.sign(np.rint(np.asarray(mapping)*1000)), np.diag(ref.basis(SIDE))):
        raise ValueError("west-facing control axes do not match the grip reference")


def build(model, mode):
    """Return a stateless (field velocity, smoothed field target) -> force in N.

    Both inputs are length-two m/s vectors. Apply the profile's ground speed
    cap once. No extra GMR, delay or integration is performed here. Lower
    uses the complete existing lower profile. Directional stress cases
    change only the corresponding force cap on the fixed profile.
    """
    if mode not in MODES:
        raise ValueError("unknown return grip mode")
    _validate(model)
    profile, limit = (mode, "nominal") if mode in ref.PROFILES else ("fixed", mode)
    dr = np.asarray(ref.PROFILES[profile], dtype=ref.F)
    index = ref.MODES.index(limit)

    def drive_force(v_m_s, target_m_s):
        target = ref._speed_cap(ref.pair(target_m_s), dr)
        return ref.force(SIDE, v_m_s, target, dr, index)

    return drive_force
