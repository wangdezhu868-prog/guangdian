"""Extend the unopposed path backwards in time, not its terminal deadline.

Only a simulation fixture. Call entry(control, early_ms) for the control dict
consumed by return_field.run or return_blind.simulate. Call verify(model,
control, early_ms) with the ORIGINAL control to replay the free disk in
MuJoCo. No action or camera callback is installed by either function.
"""
from copy import deepcopy
import math

import numpy as np

from . import return_field as field


check, sim, d = field.check, field.sim, field.d
EARLY = (0, 50, 100, 150)
STEP = field.STEP


def entry(control, early_ms):
    """Return a new control. All event offsets remain relative to insertion.

    simulation.apply_floor and station_probe.control use free friction and
    semi-implicit Euler. Before standstill, v[j+1] = v[j] - a*dt*u and
    p[j+1] = p[j] + dt*v[j+1]. Inverting n steps subtracts velocities of
    magnitude s, s+a*dt, ..., s+(n-1)*a*dt, not the continuous-time arc.
    """
    check(field._ms(early_ms) and early_ms in EARLY and STEP == 5 and sim.DT == .005,
          "unsupported lead or timestep")
    check(control.get("start_x_mm", 1000.) == 1000. and control["case"] in field.c.CASES
          and control["status"] == "rested_in" and control["entered"] is True
          and control["final_margin_mm"] > 0 and field._ms(control["gate_step"])
          and control["gate_step"] > 0 and field._ms(control["sampled_in_ms"])
          and control["sampled_in_ms"] >= STEP * control["gate_step"], "original scoring control required")
    vx, vy = control["start_velocity_m_s"]
    speed = math.hypot(vx, vy)
    y = control["start_y_offset_mm"]
    check(vx < 0 and math.isfinite(speed) and speed > 1.e-8 and math.isfinite(y),
          "invalid incoming velocity or position")
    z = deepcopy(control)
    n = int(early_ms) // STEP
    if n:
        dv = field.c.CASES[control["case"]][0] * d.MU_G * sim.DT
        backwards = STEP * (n * speed + n * (n - 1) * .5 * dv)
        z.update(start_x_mm=1000. - backwards * vx / speed,
                 start_y_offset_mm=y - backwards * vy / speed,
                 start_velocity_m_s=[q * (1. + n * dv / speed) for q in (vx, vy)],
                 gate_step=control["gate_step"] + n, sampled_in_ms=control["sampled_in_ms"] + n * STEP)
    radius = d.geo.RADIUS
    check(radius < z.get("start_x_mm", 1000.) < 3000. - radius
          and abs(z["start_y_offset_mm"]) < 1000. - radius
          and all(due - z["gate_step"] * STEP > sim.SETUP_MS for due in field.sw.probe.DUE),
          "extended trajectory starts outside the field or preparation window")
    return z


def verify(model, control, early_ms):
    """Check old position AND velocity, old absolute deadlines and final rest.

    Empty test lane follows station_probe.control, including its parked
    bodies. In a populated trial return_field._insert additionally rejects
    overlaps with the actual vehicle, the earlier shot or any new disk.
    """
    z = entry(control, early_ms)
    n = int(early_ms) // STEP
    check(model.opt.timestep == sim.DT and int(model.opt.integrator) == int(sim.mj.mjtIntegrator.mjINT_EULER),
          "expected the original Euler model")
    mu = field.c.CASES[z["case"]][0]
    world = sim.setup(model, 100, "center", False, False)
    world.qpos[:2] = (.35, .20)
    world.qpos[4:6] = (1.60, .45)
    field._insert(model, world, z, [], z.get("start_x_mm", 1000.))
    field._check_field(model, world, 2, True)
    check(not world.ncon, "initial contact in free control")
    states = np.empty((sim.STEPS + 1, 5))
    for k in range(sim.STEPS + 1):
        states[k] = (*world.qpos[7:9], *world.qvel[7:10])
        if k < sim.STEPS:
            sim.apply_floor(model, world, mu)
            sim.mj.mj_step(model, world)
            check(not world.ncon, "contact on extended free path")
    check(np.isfinite(states).all() and not np.any(world.warning.number), "invalid free replay")
    entry_mm = states[n, :2] * 1000.
    pos_error = math.dist(entry_mm, (1000., 1000. + control["start_y_offset_mm"]))
    vel_error = math.dist(states[n, 2:4], control["start_velocity_m_s"])
    check(pos_error < 1.e-6 and vel_error < 1.e-9, "failed to recover old entry state")
    gate = d.first(states[:, 0] <= .4)
    outcome = d.outcome(states[:, :2], states[:, 2:], 0)
    final_error = math.dist(states[-1, :2] * 1000., control["final_mm"])
    check(gate == z["gate_step"] and gate - n == control["gate_step"]
          and outcome["sampled_in_ms"] == z["sampled_in_ms"]
          and outcome["sampled_in_ms"] - int(early_ms) == control["sampled_in_ms"],
          "changed absolute scoring time")
    # The parent control stores terminal mm rounded to four decimal places.
    check(outcome["status"] == "rested_in" and outcome["entered"] and final_error <= .0001
          and abs(outcome["final_margin_mm"] - control["final_margin_mm"]) <= .00011,
          "changed terminal result")
    return dict(early_ms=int(early_ms), start_x_mm=z.get("start_x_mm", 1000.),
                gate_step=gate, sampled_in_ms=outcome["sampled_in_ms"],
                position_error_mm=pos_error, velocity_error_m_s=vel_error, final_error_mm=final_error,
                final_mm=outcome["final_mm"], final_margin_mm=outcome["final_margin_mm"])
