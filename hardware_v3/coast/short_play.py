"""Counterfactual single-piece releases. No actuation, no match strategy changes."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

import mujoco as mj
import numpy as np

from hardware_v3.contact_fit.simulation import apply_floor
from hardware_v3.contact_fit.width import width_mjcf
from hardware_v3.electronics.chassis_link import body_velocity
from strategy_v2.portable.belief import _in_goal_cpu
from strategy_v2.portable.skills import SkillLibraryCPU

DT = .005
PERIOD = 30
STEPS = 600
DWELL = 20
SPEED = {100: 1.15, 200: 1.45, 300: 1.60}
# Matched stress cases, not random samples. Only the released disk gets velocity noise.
ERRORS = {"short": (15, .92, -4), "center": (0, 1., 0), "long": (-15, 1.08, 4)}
TARGETS = {"gate": 440, "forward": 750}
SETUP_MS = 150


def field():
    # Fixed 294 mm square proxy. The segmented CAD variant has a different body count.
    m = mj.MjModel.from_xml_string(width_mjcf("box294", cad={"full_width": 294}))
    if (m.nv != 100 or m.ngeom != 38 or m.opt.timestep != DT or
            m.body(3).name != "disc0" or m.body(4).name != "disc1" or
            not np.allclose(m.geom("red_plate").size[:2], .147)):
        raise ValueError("Recheck Mini model dimensions and object indices")
    return m


def inside(x, y):
    return bool(_in_goal_cpu(float(x)*1000, float(y)*1000, 0))


def marginal_score(incoming, resident, occupied):
    # One arriving friendly pawn, optionally a friendly rook already in the goal.
    return int(incoming) - 5 * int(occupied and not resident)


def stable_suffix_ms(mask):
    bad = np.flatnonzero(~np.asarray(mask, dtype=bool))
    first = int(bad[-1] + 1) if bad.size else 0
    return (first+1)*5 if len(mask)-first >= DWELL else None


def setup(m, dist_mm, error, occupied, release, *, variation=None):
    if variation is None:
        offset, scale, angle = ERRORS[error]
        nominal = SPEED[dist_mm]
    else:
        offset, scale, angle, nominal = variation
        if not (abs(offset)<=15 and .92<=scale<=1.08 and abs(angle)<=4 and 0<nominal<=1.60):
            raise ValueError("outside sensitivity sweep")
    x = .4 + (dist_mm + offset)*.001
    d = mj.MjData(m)
    d.qpos[:4] = (x+.1805, 1., 2.8, .2)
    p = d.qpos[4:].reshape(32, 3)
    for i in range(32):
        p[i, :2] = (1.6 + .11*(i % 8), .45 + .33*(i // 8))
    p[0, :2] = (x, 1.)
    if occupied:
        p[1, :2] = (.240, 1.)
    if release:
        # Hypothetical boundary state at separation. Equal and opposite impulse.
        a = math.radians(angle)
        d.qvel[4:6] = nominal * scale * np.array([-math.cos(a), math.sin(a)])
        d.qvel[:2] = -d.qvel[4:6] * (m.body_mass[3]/m.body_mass[1])
    mj.mj_forward(m, d)
    if d.ncon and np.min(d.contact.dist) < -1e-8:
        raise RuntimeError("Overlapping start")
    return d


def request(skills, xy, target, now, budget):
    # Same sampled waypoint executor for both arms. No opponent in the open test lane.
    skills.best_route[0, :] = (target, 1000.)
    skills.best_aff[0, 0] = 1.
    vx, vy = skills.execute(xy*1000, (-1.,)*5, now, 0, True)
    # Car points toward its own (west) goal. Keep the transport's mm/s rounding.
    x, y, _ = body_velocity(vx, vy, math.pi, math.pi, budget)
    return np.array([-round(x*1000), round(y*1000)])*.001


def can_reverse(x, previous_x):
    """Is the plate due to carry the entire piece past the line while braking?

    Inputs are current and last 150 ms car positions only. The fixed 2 m/s^2
    envelope is an assumption for the linear single-piece approach, not a
    measured limit. Deduct half a physics step for semi-implicit integration.
    """
    if previous_x is None:
        return x <= .539
    dt = PERIOD*DT
    bound = 2.
    lower_speed = max(0., (previous_x-x)/dt - bound*dt/2)
    travel = max(0., lower_speed**2/(2*bound) - lower_speed*DT/2)
    return x-travel <= .539


def trial(m, *, dist_mm, mu, error, occupied, station, release, budget=.65, early=False, variation=None,
          return_loop=None, sample_target=None):
    """Compare a normal push with the post-release return, both starting at rest."""
    if dist_mm not in SPEED or not .24 <= mu <= .40 or budget not in (.30, .65):
        raise ValueError("Outside the diagnostic grid")
    d = setup(m, dist_mm, error, occupied, release, variation=variation)
    skills = SkillLibraryCPU(0)
    target = TARGETS[station]
    moving_to_station = release or station == "gate"
    pos = d.qpos[4:].reshape(32, 3)
    vel = d.qvel[4:].reshape(32, 3)
    rest = np.empty(STEPS, bool)
    ready = np.empty(STEPS, bool)
    touched = set()
    separated = False
    retouch = False
    first_in = None
    previous_x = None
    advance = None
    first_return_tick = None
    pending = None
    due = -1
    cmd = np.zeros(2)
    for tick in range(STEPS):
        if tick % PERIOD == 0:
            # Fixed board can reverse as soon as the plate has cleared the goal line.
            # The 505 mm waypoint's 34 mm tolerance leaves > 8 mm of scoring margin.
            x = float(d.qpos[0])
            if not moving_to_station and (can_reverse(x, previous_x) if early else x <= .539):
                moving_to_station = True
                advance = dict(switch_ms=tick*5, x_mm=round(x*1000., 3), early=x > .539)
            previous_x = x
            if not moving_to_station or return_loop is None:
                cmd = request(skills, d.qpos[:2], target if moving_to_station else 505,
                              tick*DT, budget)
        if moving_to_station and return_loop is not None:
            if first_return_tick is None:
                first_return_tick = tick
            if tick == due:
                cmd,pending = pending,None
            if (tick-first_return_tick) % return_loop.steps == 0:
                if pending is not None or not 0 <= return_loop.delay <= return_loop.steps:
                    raise ValueError("return command overrun")
                pending = return_loop.command(skills,d.qpos[:2].copy(),d.qvel[:2].copy(),
                                              target,tick*DT,budget)
                due = tick + return_loop.delay
                if tick == due:
                    cmd,pending = pending,None
        # Existing contact_fit.width.drive law extended to 2D, with variable floor mu.
        apply_floor(m, d, mu)
        applied = cmd if sample_target is None else sample_target(tick,cmd)
        err = applied-d.qvel[:2]
        d.qfrc_applied[:2] = m.body_mass[1]*err*min(1/.035, 1.8/max(np.linalg.norm(err), 1e-8))
        mj.mj_step(m, d)
        if d.ncon:
            for i, j in m.geom_bodyid[d.contact.geom]:
                a, b = min(i, j), max(i, j)
                if a == 0 and b in (3, 4):
                    touched.add("wall")
                elif a == 1 and b == 3:
                    touched.add("plate")
                    retouch |= separated
                elif a == 3 and b == 4:
                    touched.add("pair")
                elif a == 1 and b == 4:
                    touched.add("resident_plate")
                else:
                    raise RuntimeError(f"Unexpected contact {a}, {b}")
        separated |= d.qpos[0]-pos[0, 0] > .1815
        if first_in is None and inside(*pos[0, :2]):
            first_in = (tick+1)*5
        rest[tick] = (np.max(np.abs(vel[:2, :2])) < .001 and
                      np.max(np.abs(vel[:2, 2])) < .03)
        ready[tick] = (math.hypot(d.qpos[0]*1000-target, d.qpos[1]*1000-1000) < 35
                       and math.hypot(*d.qvel[:2]) < .03)
    if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
        raise RuntimeError("Non-finite simulation")
    settled_ms = stable_suffix_ms(rest)
    in_goal = inside(*pos[0, :2])
    retained = inside(*pos[1, :2])
    gain = marginal_score(in_goal, retained, occupied) if settled_ms is not None else None
    audit = {"reverse": advance} if early else {}
    return dict(net=gain, first_in_ms=first_in, settled_ms=settled_ms, **audit,
                station_ms=stable_suffix_ms(ready), both_ms=stable_suffix_ms(ready & rest),
                contacts=sorted(touched), recontact=bool(retouch),
                final_piece_mm=np.round(pos[0, :2]*1000, 2).tolist(),
                final_car_mm=np.round(d.qpos[:2]*1000, 2).tolist())


def summarize(rows):
    arr = list(rows)
    jointly = []
    stats = dict(pairs=len(arr))
    for arm in ("fixed", "release"):
        states = [r[arm] for r in arr]
        stats[arm] = dict(
            settled=sum(s["net"] is not None for s in states),
            clean_gain=sum(s["net"] == 1 for s in states),
            completed=sum(s["net"] == 1 and s["both_ms"] is not None for s in states),
            net_points_if_all_settled=(sum(s["net"] for s in states)
                                       if all(s["net"] is not None for s in states) else None),
            rook_lost=sum(s["net"] is not None and s["net"] < 0 for s in states),
            pair_hits=sum("pair" in s["contacts"] for s in states),
            wall_hits=sum("wall" in s["contacts"] for s in states),
            plate_recontacts=sum(s["recontact"] for s in states))
    for r in arr:
        a, b = r["fixed"], r["release"]
        if a["net"] == b["net"] == 1 and None not in (a["both_ms"], b["both_ms"]):
            jointly.append(a["both_ms"]-b["both_ms"])
    stats["both_completed"] = len(jointly)
    stats["faster_with_setup"] = {str(cost): sum(t > cost for t in jointly)
                                  for cost in (0, SETUP_MS, 300)}
    stats["median_saved_ms_at_150"] = median(jointly)-SETUP_MS if jointly else None
    if arr and "reverse" in arr[0]["fixed"]:
        stats["early_switches"] = sum(bool((r["fixed"]["reverse"] or {}).get("early")) for r in arr)
    return stats


def study(budget, early=False):
    m = field()
    rows = []
    groups = {}
    for station in (("forward",) if early else TARGETS):
        for occupied in (False, True):
            batch = []
            name = station + ("_occupied" if occupied else "_clear")
            for dist_mm in SPEED:
                for mu in (.24, .32, .40):
                    for error in ERRORS:
                        case = dict(dist_mm=dist_mm, mu=mu, error=error, occupied=occupied,
                                    station=station, budget=budget)
                        a = trial(m, **case, release=False, early=early)
                        b = trial(m, **case, release=True)
                        batch.append(dict(case=case, fixed=a, release=b))
            rows.extend(batch)
            groups[name] = summarize(batch)
    audit = {"control": "fixed plate with predictive braking"} if early else {}
    return dict(scope="simulation only, no actuator, no win probability", mujoco=mj.__version__, **audit,
                budget=budget, setup_ms=SETUP_MS, targets_mm=TARGETS, release_m_s=SPEED,
                perturbation_mm_scale_deg=ERRORS, groups=groups, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, choices=(.30, .65), default=.65)
    parser.add_argument("--early", action="store_true", help="predictive brake, forward station only")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = study(args.budget, args.early)
    if args.out:
        with args.out.open("x", encoding="utf8") as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    print(json.dumps(result["groups"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
