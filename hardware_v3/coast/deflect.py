"""Paired post-contact simulations. Hypothetical planar states, no device access."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from hardware_v3.contact_fit.simulation import MU_G
from . import intercept as geo


c = geo.c
sim = c.sim
LANES = ("out_top", "out_bottom", "in_top", "in_bottom")
DUE = (1200, 2100)
DEPTHS = (280, 340)  # unopposed final x coordinate in mm
MODE, PHASE = "zero", 5
ARMS = ("fixed", "release")
OBS = c.HOLD // c.STEP_MS + 1
HIT = {(1, 4): "plate", (3, 4): "piece", (0, 4): "wall"}


def state_for_control(lane, stop_x, mu):
    """Prescribe a free-disc state, never a rover or mechanism command.

    Integrate the same capped floor drag as apply_floor. The semi-implicit
    displacement over n positive steps is dt*n*(v0 - a*dt*(n+1)/2).
    """
    if lane not in LANES or stop_x not in DEPTHS or mu not in {p[0] for p in c.CASES.values()}:
        raise ValueError("undeclared geometry or friction")
    start_y, line_y = geo.LANES[lane]
    unit = np.array([-600., line_y - start_y])
    unit /= np.linalg.norm(unit)
    distance = (1000. - stop_x) * .001 / -unit[0]
    a, dt = mu * MU_G, sim.DT
    n = math.ceil((math.sqrt(1. + 8. * distance / (a * dt**2)) - 1.) / 2.)
    speed = distance / (n * dt) + .5 * a * dt * (n + 1)
    return np.array([1., 1. + .001 * start_y]), unit * speed


def first(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None


def crossing(xy):
    """Any strictly interior point of the interpolated centre path, in mm."""
    p = np.asarray(xy, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("invalid path")
    lo, hi = np.array([33.5, 733.5]), np.array([366.5, 1266.5])
    step = np.diff(p, axis=0)
    fixed = step == 0.
    start = p[:-1]
    valid = np.all(~fixed | ((start > lo) & (start < hi)), axis=1)
    divisor = np.where(fixed, 1., step)
    a, b = (lo - start) / divisor, (hi - start) / divisor
    enter = np.maximum(0., np.max(np.where(fixed, -np.inf, np.minimum(a, b)), axis=1))
    leave = np.minimum(1., np.min(np.where(fixed, np.inf, np.maximum(a, b)), axis=1))
    return bool(np.any(valid & (enter < leave)))


def outcome(xy, velocity, start_ms):
    if len(xy) < OBS or len(xy) != len(velocity) or not np.isfinite(velocity).all():
        raise ValueError("incomplete trajectory")
    inside = np.array([sim.inside(x, y) for x, y in xy])
    at_rest = ((np.max(np.abs(velocity[:, :2]), axis=1) < .001)
               & (np.abs(velocity[:, 2]) < .03))
    entered = crossing(xy * 1000.)
    index = first(inside)
    if not np.all(at_rest[-OBS:]) or np.any(inside[-OBS:] != inside[-1]):
        status = "unresolved"
    elif inside[-1]:
        status = "rested_in"
    else:
        status = "entered_then_out" if entered else "never_in"
    x, y = xy[-1] * 1000.
    return dict(status=status, entered=entered, sampled_in_ms=None if index is None else
                start_ms + index * c.STEP_MS, final_mm=np.round([x, y], 4).tolist(),
                final_margin_mm=round(float(min(x - 33.5, 366.5 - x, y - 733.5, 1266.5 - y)), 4))


def free_run(model, case, lane, stop_x):
    """Empty lane baseline. Every comparison requires a verified goal at rest."""
    mu = c.CASES[case][0]
    xy, v = state_for_control(lane, stop_x, mu)
    d = sim.setup(model, 100, "center", False, False)
    d.qpos[:2] = (.35, .2)
    d.qpos[4:6] = (1.60, .45)
    d.qpos[7:9], d.qvel[7:9] = xy, v
    history = np.empty((sim.STEPS + 1, 5))
    for k in range(sim.STEPS + 1):
        history[k] = (*d.qpos[7:9], *d.qvel[7:10])
        if k < sim.STEPS:
            sim.apply_floor(model, d, mu)
            sim.mj.mj_step(model, d)
            if d.ncon:
                raise ValueError("free path is not isolated")
    answer = outcome(history[:, :2], history[:, 2:], 0)
    gate = first(history[:, 0] <= .4)
    if (gate is None or answer["status"] != "rested_in"
            or abs(history[-1, 0] * 1000. - stop_x) > .01):
        raise ValueError("control did not reliably reach the goal")
    return history, dict(**answer, gate_step=gate, start_velocity_m_s=v.tolist())


class Return:
    """Same sampled waypoint loop as the archived early-brake skill40 trial."""

    def __init__(self, release):
        self.loop = c.WaitingReturn(0)
        self.plant = c.gmr.Target(MODE, PHASE // c.STEP_MS)
        self.skills = sim.SkillLibraryCPU(0)
        self.start = 0 if release else None
        self.previous = None
        self.held = np.zeros(2)

    def follow(self, d, k):
        now = k * sim.DT
        if self.start is None and k % sim.PERIOD == 0:
            x = float(d.qpos[0])
            if sim.can_reverse(x, self.previous):
                self.start = k
            else:
                self.held = sim.request(self.skills, d.qpos[:2], 505, now, .65)
            self.previous = x
        if self.start is not None and (k - self.start) % self.loop.steps == 0:
            self.held = self.loop.command(self.skills, d.qpos[:2].copy(), d.qvel[:2].copy(),
                                          sim.TARGETS["forward"], now, .65)
        return self.plant(k, self.held)


def face_at(relative):
    x, y = relative
    if min(abs(x), abs(y)) > geo.HALF:
        return "corner"
    if abs(x) > abs(y):
        return "+X" if x > 0 else "-X"
    return "+Y" if y > 0 else "-Y"


def defended(model, case, due, release, free, reference, old):
    """Closed-loop movement. Only the incoming disc is inserted, once."""
    path, baseline = free
    if due not in DUE or baseline["status"] != "rested_in":
        raise ValueError("independent scoring control required")
    spawn = due // c.STEP_MS - baseline["gate_step"]
    prefix = (sim.SETUP_MS if release else 0) // c.STEP_MS
    if spawn <= prefix or c.STEP_MS * spawn > c.HORIZON - c.HOLD:
        raise ValueError("invalid boundary time")
    free_xy = 1000. * path[:sim.STEPS - spawn + 1, :2]
    timeline = np.arange(spawn, sim.STEPS + 1) * c.STEP_MS
    car, own, _ = reference
    prediction = geo.sweep(timeline, free_xy - car[spawn:])
    mu, offset, scale, angle = c.CASES[case]
    d = sim.setup(model, 100, "center", False, release,
                  variation=(offset, scale, angle, c.servo.window(100)["nominal"]))
    controller = Return(release)
    state = np.empty((sim.STEPS + 1, 14))
    contacts = {label: [] for label in HIT.values()}
    for t in range(prefix, sim.STEPS + 1):
        if t == spawn:
            d.qpos[7:9], d.qvel[7:10] = path[0, :2], path[0, 2:]
            sim.mj.mj_forward(model, d)
            if any(4 in pair for pair in model.geom_bodyid[d.contact.geom]):
                raise ValueError("incoming disc overlaps at insertion")
        state[t] = (*d.qpos[:2], *d.qpos[4:6], *d.qpos[7:9], *d.qvel[:2], *d.qvel[4:10])
        if t == sim.STEPS:
            break
        applied = controller.follow(d, t - prefix)
        sim.apply_floor(model, d, mu)
        err = applied - d.qvel[:2]
        d.qfrc_applied[:2] = model.body_mass[1] * err * min(1 / .035, 1.8 / max(np.linalg.norm(err), 1.e-8))
        sim.mj.mj_step(model, d)
        # MuJoCo reports contact geometry at the beginning of this Euler step.
        for a, b in model.geom_bodyid[d.contact.geom]:
            pair = tuple(sorted((int(a), int(b))))
            if pair in HIT:
                contacts[HIT[pair]].append(t)
            elif pair not in ((0, 3), (1, 3)):
                raise ValueError("unplanned object contact")
    if not np.isfinite(state[prefix:]).all():
        raise ValueError("invalid state")
    first_contact = min((t for seq in contacts.values() for t in seq), default=sim.STEPS)
    # No truth from the reference is fed to follow(). Demand common motion up
    # to the first impulse, including the unopposed trajectory of the new disc.
    before = slice(prefix, first_contact + 1)
    for measured, expected in ((state[before, :2] * 1000., car[before]),
                               (state[before, 2:4] * 1000., own[before]),
                               (state[spawn:first_contact+1, 4:6] * 1000.,
                                free_xy[:first_contact-spawn+1])):
        if not np.allclose(measured, expected, rtol=0., atol=1.e-6):
            raise ValueError("pre-contact prefix diverged")
    incoming = outcome(state[spawn:, 4:6], state[spawn:, 11:14], spawn * c.STEP_MS)
    resident = outcome(state[prefix:, 2:4], state[prefix:, 8:11], prefix * c.STEP_MS)
    hit = contacts["plate"][0] if contacts["plate"] else None
    other = min(contacts["wall"] + contacts["piece"], default=sim.STEPS + 1)
    primary = hit is not None and hit < other
    impact = None
    if hit is not None:
        relative = (state[hit, 4:6] - state[hit, :2]) * 1000.
        peak = float(np.max(state[hit+1:min(other + 1, sim.STEPS + 1), 11])) if primary else None
        impact = dict(at_ms=hit * c.STEP_MS, face=face_at(relative), primary=primary,
                      penetration_mm=round(float(geo.RADIUS - np.linalg.norm(
                          np.maximum(0., np.abs(relative) - geo.HALF))), 5),
                      car_mm=np.round(state[hit, :2] * 1000., 4).tolist(),
                      before_m_s=state[hit, 11:13].tolist(), after_step_m_s=state[hit+1, 11:13].tolist(),
                      positive_vx=bool(primary and state[hit, 11] < 0. and peak > .001),
                      peak_vx_before_other_m_s=peak)
    kept = incoming["status"] == "never_in"
    return dict(spawn_ms=spawn * c.STEP_MS, prefix_verified=True, old_constant=old["kind"],
                free_sweep_ms=prediction, impact=impact, incoming=incoming, own=resident,
                hits_ms={k: [t * c.STEP_MS for t in v] for k, v in contacts.items()},
                car_final_mm=np.round(state[-1, :2] * 1000., 4).tolist(),
                car_x_range_mm=np.round([min(state[prefix:, 0]) * 1000.,
                                         max(state[prefix:, 0]) * 1000.], 4).tolist(),
                return_ms=None if controller.start is None else (prefix + controller.start) * c.STEP_MS,
                clean=primary and kept and resident["status"] == "rested_in")


def tally(rows):
    stats = dict(pairs=len(rows), fixed_only=0, release_only=0, both=0, neither=0, unresolved=0)
    for r in rows:
        if any(r[a][k]["status"] == "unresolved" for a in ARMS for k in ("incoming", "own")):
            stats["unresolved"] += 1
        else:
            stats[("neither", "fixed_only", "release_only", "both")[
                int(r["fixed"]["clean"]) + 2 * int(r["release"]["clean"])]] += 1
    for arm in ARMS:
        v = [r[arm] for r in rows]
        touched = [z for z in v if z["impact"] is not None]
        stats[arm] = dict(old_constant=sum(z["old_constant"] == "plate" for z in v),
                          free_sweep=sum(z["free_sweep_ms"] is not None for z in v),
                          contacts=len(touched), clean=sum(z["clean"] for z in v),
                          corner=sum(z["impact"]["face"] == "corner" for z in touched),
                          reversed=sum(z["impact"]["positive_vx"] for z in touched),
                          touched_entered=sum(z["incoming"]["entered"] for z in touched),
                          own_retained=sum(z["own"]["status"] == "rested_in" for z in v),
                          **{k: sum(z["incoming"]["status"] == k for z in v)
                             for k in ("never_in", "entered_then_out", "rested_in", "unresolved")})
    return stats


def summarize(rows):
    result = dict(all=tally(rows))
    for key, choices in (("case", c.CASES), ("lane", LANES), ("due_ms", DUE), ("stop_x", DEPTHS)):
        result[key] = {str(k): tally([r for r in rows if r[key] == k]) for k in choices}
    return result


def study():
    raw = {k: (c.ROOT / (k + ".json")).read_bytes() for k in ("cover", "intercept")}
    digests = {k: sha256(v).hexdigest() for k, v in raw.items()}
    base, old = (json.loads(raw[k]) for k in ("cover", "intercept"))
    if (old["cover_sha256"] != digests["cover"] or base["step_ms"] != c.STEP_MS
            or old["radius_mm"] != geo.RADIUS or old["half_mm"] != geo.HALF
            or old["lanes_mm"] != {k: list(v) for k, v in geo.LANES.items()}):
        raise ValueError("changed geometric reference")
    model = sim.field()
    rows, controls = [], []
    for case in c.CASES:
        def matches(row):
            return row["mode"] == MODE and row["phase_ms"] == PHASE and row["case"] == case
        ref, = (r for r in base["rows"] if matches(r))
        traces = [geo.restore(model, ref, wait) for wait in (None, 0)]
        for lane, stop_x in product(LANES, DEPTHS):
            free = free_run(model, case, lane, stop_x)
            controls.append(dict(case=case, lane=lane, stop_x=stop_x, **free[1]))
            for due in DUE:
                prev, = (r for r in old["rows"] if matches(r) and r["lane"] == lane and r["due_ms"] == due)
                prev_a, prev_b = prev["fixed"], prev["release"]["0"]
                a = defended(model, case, due, False, free, traces[0], prev_a)
                b = defended(model, case, due, True, free, traces[1], prev_b)
                rows.append(dict(case=case, lane=lane, stop_x=stop_x, due_ms=due, fixed=a, release=b))
    return dict(scope="Prescribed free disc, planar contact, no hardware or win claim",
                source_sha256=digests, mujoco=sim.mj.__version__, mode=MODE,
                phase_ms=PHASE, wait_ms=0, step_ms=c.STEP_MS, cases=c.CASES,
                controls=controls, rows=rows, summary=summarize(rows))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    dest = parser.parse_args().out
    if dest.exists():
        raise FileExistsError(dest)
    report = study()
    with dest.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print(json.dumps(report["summary"]["all"], indent=2))
