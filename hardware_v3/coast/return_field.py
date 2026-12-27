"""Causal camera tap on the stock-GMR, 640 mm return experiment.

This is the multi-disk extension of station_wait.run. It keeps the original
MuJoCo step, floor forces, incoming absolute time and termination rules. No
sensor, actuator or detector is opened. A callback is given copies of the
current field positions only. Placement order is for the renderer, never
an observation of identity or velocity for a policy.
"""
from copy import deepcopy
import math
from numbers import Integral

import numpy as np

from . import return_stock as stock


m = stock.m
sw, d, c, sim = m.sw, m.d, m.c, m.sim
check = m.check
INTERVAL, LAG, _, _ = m.DESIGN["one50"]
HOLD = 160
AGE = 150
STEP = c.STEP_MS


def _ms(x):
    return isinstance(x, Integral) and not isinstance(x, (bool, np.bool_))


class Inbox:
    """One irreversible commitment. A pending future result cannot hide a ready one."""
    def __init__(self, sensor):
        check(sensor is None or callable(sensor), "expected a camera callback")
        self.sensor = sensor
        self.requests = []
        self.decision = None

    def expose(self, ms, car, disks):
        if self.sensor is None:
            return
        result = self.sensor(ms, tuple(car), list(disks))
        if result is None:
            return
        check(isinstance(result, dict) and _ms(result.get("ms")) and result["ms"] >= ms
              and _ms(result.get("side")) and result["side"] in (-1, 1), "invalid sensor proposal")
        self.requests.append(dict(capture_ms=ms, ready_ms=int(result["ms"]),
                                  side=int(result["side"]), proposal=deepcopy(result)))

    def at_control(self, now):
        if self.decision is None:
            for event in reversed(self.requests):
                age = now - event["capture_ms"]
                if age > AGE:
                    break
                if 0 <= age and event["ready_ms"] <= now:
                    self.decision = dict(event, ms=now)
                    break
        return self.decision


class Station(sw.probe.st.StationLoop):
    """Original 40 ms station loop with one frozen return_duration waypoint."""
    def __init__(self, origin, inbox):
        super().__init__(sw.TARGET)
        self.origin = origin
        self.inbox = inbox
        self.bias = m.track.TrackingLoop(origin, None, 0)
        self.shift_ms = []

    def command(self, skills, position, velocity, target, now, budget):
        ms = self.origin + round(1000 * now)
        event = self.inbox.at_control(ms)
        if event is not None and ms - event["ms"] < HOLD:
            # The imported tracking loop handles the field sign, skill and
            # wire rounding. Stop calling it after four updates. No global patch.
            if self.resume_ms is None:
                self.resume_ms = ms - self.origin
            self.bias.cue, self.bias.side = event["ms"], event["side"]
            self.shift_ms.append(ms)
            return self.bias.command(skills, position, velocity, self.station, now, budget)
        return super().command(skills, position, velocity, target, now, budget)


def _positions(world, count, appeared):
    xy = world.qpos[4:4 + 3 * count].reshape(count, 3)[:, :2] * 1000.
    return (tuple(float(x) for x in world.qpos[:2] * 1000.),
            [tuple(float(x) for x in p) if i == 0 or appeared else None
             for i, p in enumerate(xy)])


def _insert(model, world, control, extras, start_x_mm=1000.):
    world.qpos[7:9] = .001 * start_x_mm, 1. + .001 * control["start_y_offset_mm"]
    world.qvel[7:9] = control["start_velocity_m_s"]
    for i, (x, y, vx, vy) in enumerate(extras):
        j = 10 + 3 * i
        world.qpos[j:j + 3] = x * .001, y * .001, 0.
        world.qvel[j:j + 3] = vx * .001, vy * .001, 0.
    sim.mj.mj_forward(model, world)
    for pair in model.geom_bodyid[world.contact.geom]:
        if any(4 <= b <= 4 + len(extras) for b in pair):
            raise ValueError("insertion overlap with vehicle, disk, wall or parked body")


def _record(model, world, ms, names, hits, contacts):
    for a, b in model.geom_bodyid[world.contact.geom]:
        i, j = sorted((int(a), int(b)))
        check(i in names and j in names, "contact with a parked or unknown body")
        contacts.setdefault(names[i] + "/" + names[j], []).append(ms)
        if 4 in (i, j):
            channel = "wall" if i == 0 else "plate" if i == 1 else "piece"
            hits[channel].append(ms)


def _check_field(model, world, count, initial=False):
    # Soft wall contacts may overlap slightly, but a centre outside the
    # arena or an invalid state is never a valid clipping/re-entry event.
    x, y = world.qpos[:2]
    check(.147 <= x <= 2.853 and .147 <= y <= 1.853, "vehicle outside field")
    xy = world.qpos[4:4 + 3 * count].reshape(count, 3)[:, :2]
    r = d.geo.RADIUS / 1000. if initial else 0.
    check(np.isfinite(world.qpos).all() and np.isfinite(world.qvel).all()
          and np.all(xy > r) and np.all(xy[:, 0] < 3.-r) and np.all(xy[:, 1] < 2.-r),
          "invalid state or disk outside field")


def run(model, control, arm, due, extras, sensor=None, phase=5, *, drive_force=None, start_x_mm=1000.):
    """Replay a single 3 s episode, with the locked rover front facing -X.

    Extras are (x_mm, y_mm, vx_mm_s, vy_mm_s) at the incoming insertion.
    At 50,100,...,3000 ms, sensor(ms, car_xy_mm, [own, incoming, *extras])
    receives a field snapshot. Absent disks are None. Return None to log
    only, or dict(ms=absolute_ready_ms, side=+1 or -1, ...) for an offer.
    Side is in FIELD Y. A request older than 150 ms is ignored. Decision
    ms is the first eligible return update, never the requested ready time.
    Optional drive_force receives field velocity and target in m/s, returns N.
    The fixture can supply a different insertion X through the control or
    keyword. It is never forwarded as metadata to the sensor or vehicle.
    """
    check(arm in m.FACES and _ms(phase) and phase in stock.PHASES and _ms(due)
          and due in sw.probe.DUE and (drive_force is None or callable(drive_force)), "invalid trial")
    check(model.nq == model.nv == 100 and model.ngeom == 38 and model.opt.timestep == sim.DT
          and np.allclose(model.geom("red_plate").size[:2], .147)
          and model.body(3).name == "disc0" and model.body(4).name == "disc1"
          and m.track.HOLD_MS >= HOLD and INTERVAL == 50 and STEP == 5, "changed field or clock")
    extra = [tuple(map(float, q)) for q in extras]
    check(len(extra) <= 30 and all(len(q) == 4 and all(map(math.isfinite, q)) for q in extra),
          "expected at most 30 finite extra disk states")
    case = control["case"]
    check(start_x_mm == 1000. or control.get("start_x_mm", start_x_mm) == start_x_mm,
          "conflicting entry positions")
    start_x_mm = control.get("start_x_mm", start_x_mm)
    check(math.isfinite(start_x_mm) and d.geo.RADIUS < start_x_mm < 3000.-d.geo.RADIUS,
          "invalid incoming entry X")
    check(case in c.CASES and control["status"] == "rested_in" and control["entered"]
          and control["final_margin_mm"] > 0 and _ms(control["gate_step"]) and control["gate_step"] > 0
          and len(control["start_velocity_m_s"]) == 2
          and all(math.isfinite(x) for x in (*control["start_velocity_m_s"], control["start_y_offset_mm"])),
          "verified scoring control required")
    release = arm == "release"
    setup = sim.SETUP_MS if release else 0
    prefix = setup // STEP
    spawn = int(due) // STEP - int(control["gate_step"])
    check(prefix < spawn < sim.STEPS - c.HOLD // STEP, "invalid arrival clock")
    mu, offset, scale, angle = c.CASES[case]
    world = sim.setup(model, 100, "center", False, release,
                      variation=(offset, scale, angle, c.servo.window(100)["nominal"]))
    _check_field(model, world, 1, True)
    inbox = Inbox(sensor)
    drive = d.Return(release)
    drive.plant = c.gmr.Target("stock", int(phase) // STEP)
    drive.loop = loop = Station(setup, inbox)
    count = 2 + len(extra)
    names = {0: "wall", 1: "plate", 3: "own", 4: "incoming"}
    names.update({5 + i: f"extra{i}" for i in range(len(extra))})
    hits = {name: [] for name in d.HIT.values()}
    contacts = {}
    hist = np.empty((sim.STEPS + 1, 14))
    other = np.empty((sim.STEPS - spawn + 1, len(extra), 5))
    first_request = None
    peak = 0.
    # During the frozen preparation interval only positions are observable.
    # The hypothetical release impulse is not visible as pre-release motion.
    for ms in range(INTERVAL, setup, INTERVAL):
        inbox.expose(ms, *_positions(world, count, False))
    for t in range(prefix, sim.STEPS + 1):
        ms = t * STEP
        if t == spawn:
            _insert(model, world, control, extra, start_x_mm)
        _check_field(model, world, count if t >= spawn else 1, t == spawn)
        hist[t] = (*world.qpos[:2], *world.qpos[4:6], *world.qpos[7:9],
                   *world.qvel[:2], *world.qvel[4:10])
        if extra and t >= spawn:
            other[t-spawn, :, :2] = world.qpos[10:10+3*len(extra)].reshape(-1, 3)[:, :2]
            other[t-spawn, :, 2:] = world.qvel[10:10+3*len(extra)].reshape(-1, 3)
        if sensor is not None and ms >= INTERVAL and ms % INTERVAL == 0:
            inbox.expose(ms, *_positions(world, count, t >= spawn))
        if t == sim.STEPS:
            break
        # Same sampled drive and MuJoCo integration as station_wait.run.
        target = drive.follow(world, t - prefix)
        if loop.resume_ms is not None and first_request is None and np.any(drive.held):
            first_request = ms
        peak = max(peak, float(abs(target[0]) + abs(target[1])))
        sim.apply_floor(model, world, mu)
        if drive_force is None:
            err = target - world.qvel[:2]
            world.qfrc_applied[:2] = model.body_mass[1] * err * min(1/.035, 1.8/max(np.linalg.norm(err), 1.e-8))
        else:
            force = np.asarray(drive_force(world.qvel[:2].copy(), target.copy()), dtype=float)
            check(force.shape == (2,) and np.isfinite(force).all(), "expected finite field force in newtons")
            world.qfrc_applied[:2] = force
        sim.mj.mj_step(model, world)
        _record(model, world, ms, names, hits, contacts)
    check(peak <= .65 and loop.resume_ms is not None and not np.any(world.warning.number),
          "invalid wheel bound, return permission or MuJoCo warning")
    resume = setup + loop.resume_ms
    check(resume == setup + drive.start * STEP, "wrong return phase")
    if inbox.decision:
        start = inbox.decision["ms"]
        check(start >= resume and (start-resume) % 40 == 0 and loop.bias.first == start
              and loop.shift_ms == list(range(start, min(start+HOLD, c.HORIZON), 40)),
              "invalid bias duration")
    own = d.outcome(hist[prefix:, 2:4], hist[prefix:, 8:11], setup)
    incoming = d.outcome(hist[spawn:, 4:6], hist[spawn:, 11:14], spawn * STEP)
    outcomes = [d.outcome(q[:, :2], q[:, 2:], spawn * STEP) for q in other.transpose(1, 0, 2)]
    hit = hits["plate"][0] if hits["plate"] else None
    primary = hit is not None and all(hit < t for t in hits["piece"] + hits["wall"])
    clean = primary and incoming["status"] == "never_in" and own["status"] == "rested_in"
    return dict(setup_ms=setup, wait_ms=0 if release else None, resume_ms=resume,
                first_request_ms=first_request, own=own, incoming=incoming, spawn_ms=spawn*STEP,
                hits_ms=hits, primary=primary, clean=clean, hit_before_permission=primary and hit < resume,
                car_final_mm=np.round(hist[-1, :2] * 1000., 4).tolist(),
                car_at_spawn_mm=np.round(hist[spawn, :2] * 1000., 4).tolist(),
                **sw.timing(hist[prefix:], prefix, resume, due),
                extras=outcomes, contacts_ms=contacts, requests=inbox.requests,
                decision=inbox.decision, shift_ms=loop.shift_ms, phase_ms=int(phase))
