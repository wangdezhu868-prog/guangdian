"""Necessary conditions for a direct plate touch after a two-frame decision.

Offline only. Six unopposed MuJoCo replays recover the state at each cut.
The response envelope permits instant steering and drops smoothing and latency.
A surviving envelope is NOT a feasible trajectory, save or score.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from . import return_clock as clock, station_wait as sw


require = clock.require
probe, sim, d, c = sw.probe, sw.sim, sw.d, sw.c
geo = d.geo
STEP = clock.STEP
DT = STEP * .001
ACCEL = 1800.  # mm/s², vector force cap in station_wait.run
SPEED = 650.   # mm/s, Euclidean relaxation of the component sum bound
PAD = 1.e-5    # mm outward numerical slack, not a hardware allowance
OUT = clock.ROOT / "return_reach.json"


def key(z):
    return tuple(z[k] for k in clock.FIELDS)


def arm_data(row, arm):
    return row["fixed"] if arm == "fixed" else row["release"]["0"]


def restore(model, case, arm, reference):
    """Reproduce station_wait.run without an incoming disk. No policy changes."""
    release = arm == "release"
    prefix = sim.SETUP_MS // STEP if release else 0
    mu, offset, scale, angle = c.CASES[case]
    world = sim.setup(model, 100, "center", False, release,
                      variation=(offset, scale, angle, c.servo.window(100)["nominal"]))
    drive = d.Return(release)
    drive.loop = probe.st.StationLoop(sw.TARGET)
    history = np.full((sim.STEPS + 1, 14), np.nan)
    first = None
    for t in range(prefix, sim.STEPS + 1):
        history[t] = (*world.qpos[:2], *world.qpos[4:6], *world.qpos[7:9],
                      *world.qvel[:2], *world.qvel[4:10])
        if t == sim.STEPS:
            break
        target = drive.follow(world, t - prefix)
        if first is None and drive.loop.resume_ms is not None and np.any(drive.held):
            first = t * STEP
        require(float(np.abs(target).sum()) <= SPEED / 1000, "speed cap changed")
        sim.apply_floor(model, world, mu)
        err = target - world.qvel[:2]
        world.qfrc_applied[:2] = model.body_mass[1] * err * min(1 / .035, 1.8 / max(np.linalg.norm(err), 1.e-8))
        sim.mj.mj_step(model, world)
        for a, b in model.geom_bodyid[world.contact.geom]:
            require(tuple(sorted((int(a), int(b)))) in ((0, 3), (1, 3)), "unexpected reference contact")
    start = prefix * STEP
    resume = start + drive.loop.resume_ms
    observed = dict(setup_ms=start, wait_ms=0 if release else None, resume_ms=resume,
                    first_request_ms=first, car_final_mm=np.round(history[-1, :2] * 1000., 4).tolist(),
                    own=d.outcome(history[prefix:, 2:4], history[prefix:, 8:11], start),
                    **sw.timing(history[prefix:], prefix, resume, None))
    require(observed == reference, "isolated return differs from station_wait")
    # The second rover and unused disks never move in this scene.
    require(world.qpos[2] >= 2.7 and np.min(world.qpos[10::3]) >= 1.5, "unexpected parked obstacle")
    return history


def incoming(control):
    """incoming_choice.free_path with the perturbed station_probe start Y.

    Use the archived unopposed velocity and the semi-implicit free drag from
    contact_fit.simulation.apply_floor. Only this verifier sees the true path.
    """
    start, stop = probe.path(control["lane"], control["start_sign"], control["stop_sign"])
    require(start == control["start_y_offset_mm"] and stop == control["stop_y_offset_mm"],
            "unregistered lane shift")
    vx, vy = control["start_velocity_m_s"]
    speed = math.hypot(vx, vy)
    require(speed > 0 and vx < 0 and math.isfinite(speed), "invalid free velocity")
    decel = c.CASES[control["case"]][0] * d.MU_G
    x, y = 1000., 1000. + start
    xy = [(x, y)]
    for i in range(1, sim.STEPS + 1):
        factor = max(0., speed - decel * i * DT) * STEP / speed
        x += vx * factor
        y += vy * factor
        xy.append((x, y))
    line = next((k for k, (x, _) in enumerate(xy) if x <= geo.GATE), None)
    whole = next((k for k, (x, y) in enumerate(xy) if sim.inside(.001 * x, .001 * y)), None)
    require(line == control["gate_step"] and whole is not None
            and whole * STEP == control["sampled_in_ms"] and control["status"] == "rested_in"
            and math.dist(xy[-1], control["final_mm"]) < .001
            and math.dist(xy[-1], (probe.STOP, 1000. + stop)) < .001, "free path disagreement")
    return xy[:whole + 1]


def plate_gap(relative):
    """Euclidean centre translation needed for instantaneous square/disk tangency."""
    return math.hypot(*(max(0., abs(v) - geo.HALF) for v in relative)) - geo.RADIUS


def sub(a, b):
    return float(a[0] - b[0]), float(a[1] - b[1])


def expand(n):
    """Semi-implicit Euler adds a*dt² on step one and n*a*dt² on step n."""
    require(type(n) is int and n >= 0, "invalid step")
    return ACCEL * DT * DT * n * (n + 1) / 2.


def envelope(a, b, velocity, n):
    """Optimistic full-step bound in coordinates relative to the cut position.

    Measured initial velocity is preserved. For a contact to be possible, the
    segment must hit BOTH enclosing shapes, even allowing different fractions
    within a 5 ms interval. The entire interval gets its end-of-step radius.
    intercept.segment_hit uses the Box2D face-and-corner decomposition.
    """
    require(type(n) is int and n >= 1 and math.hypot(*velocity) <= SPEED, "invalid initial state")
    def drift(k):
        return velocity[0] * DT * k, velocity[1] * DT * k
    speed = geo.segment_hit(a, b, radius=geo.RADIUS + SPEED * n * DT + PAD)
    accelerated = geo.segment_hit(sub(a, drift(n-1)), sub(b, drift(n)),
                                  radius=geo.RADIUS + expand(n) + PAD)
    return speed is not None, accelerated is not None


def inspect_path(ball, own, car, velocity):
    """Test until the first whole-disk sample, up to 5 ms beyond true entry.

    A wall or a third body could give the car an impulse or divert the disk.
    In that case the no-contact force bound alone cannot exclude a touch.
    """
    require(len(own) == len(ball) >= 2 and math.hypot(*velocity) <= SPEED, "invalid response interval")
    speed_first = both_first = external = None
    for n, (p, q) in enumerate(zip(ball, ball[1:]), 1):
        a, b = sub(p, car), sub(q, car)
        speed, accelerated = envelope(a, b, velocity, n)
        if speed and speed_first is None:
            speed_first = (n-1) * STEP
        if speed and accelerated and both_first is None:
            both_first = (n-1) * STEP
        # The parked bodies are all at x >= 1500 mm, treated as solid from
        # x=1350 onward. Check the old piece too, using its solo trajectory.
        clearance = min(car[0], 1350.-car[0], car[1], 2000.-car[1]) - geo.HALF
        car_external = min(SPEED * DT * n, math.hypot(*velocity) * DT * n + expand(n)) + PAD >= clearance
        disk_external = any(min(x, 1350.-x, y, 2000.-y) <= geo.RADIUS + PAD for x, y in (p, q))
        shot_hit = geo.segment_hit(sub(p, own[n-1]), sub(q, own[n]), half=0.,
                                   radius=2 * geo.RADIUS + PAD) is not None
        car_hit = all(envelope(sub(own[n-1], car), sub(own[n], car), velocity, n))
        if external is None and (car_external or disk_external or shot_hit or car_hit):
            external = (n-1) * STEP
    verdict = ("other_contact_possible" if external is not None else
               "speed_excludes" if speed_first is None else
               "acceleration_excludes" if both_first is None else "not_excluded")
    return dict(verdict=verdict, speed_first_interval_ms=speed_first,
                both_first_interval_ms=both_first, other_first_interval_ms=external)


def evaluate(row, source, arm, history, path):
    state = row[arm]
    dispatch = state["ticks_ms"]["two"][0]
    require(dispatch + clock.PERIOD <= row["cutoff_ms"], "partial opportunity")
    archived = arm_data(source, arm)
    spawn = row["spawn_ms"]
    require(spawn == archived["spawn_ms"] and dispatch - 250 >= spawn
            and dispatch < clock.deadline(archived, row["due_ms"]), "invalid pre-contact prefix")
    require(np.round(1000. * history[spawn // STEP, :2], 4).tolist() == archived["car_at_spawn_mm"],
            "position drift before incoming disk")
    index = dispatch // STEP
    car = (history[index, :2] * 1000.).tolist()
    velocity = (history[index, 6:8] * 1000.).tolist()
    require(math.dist(car, (640., 1000.)) < 35 and math.hypot(*velocity) < 30.,
            "replayed rover not ready")
    ball = path[(dispatch - spawn) // STEP:]
    own = (history[index:index + len(ball), 2:4] * 1000.).tolist()
    require(all(sim.inside(x / 1000., y / 1000.) for x, y in own), "delivered disk not retained")
    entry = spawn + STEP * (len(path) - 1)
    remaining = entry - dispatch
    gap = plate_gap(sub(ball[0], car))
    require(gap > 0 and remaining >= clock.PERIOD, "unexpected contact or late decision")
    limit = min(remaining * .001 * SPEED,
                remaining * .001 * math.hypot(*velocity) + expand(remaining // STEP))
    # A fixed plate against the free trajectory is a geometry check only.
    unchanged = any(geo.segment_hit(sub(a, car), sub(b, car)) is not None
                    for a, b in zip(ball, ball[1:]))
    result = inspect_path(ball, own, car, velocity)
    return dict(**{k: row[k] for k in clock.FIELDS}, arm=arm, due_ms=row["due_ms"],
                spawn_ms=spawn, dispatch_ms=dispatch, cutoff_ms=row["cutoff_ms"],
                sampled_whole_ms=entry, available_ms=remaining, archived_clean=state["clean"],
                car_mm=np.round(car, 5).tolist(), v_mm_s=np.round(velocity, 5).tolist(),
                incoming_mm=np.round(ball[0], 5).tolist(), gap_at_cut_mm=round(gap, 5),
                terminal_max_shift_mm=round(limit, 5), frozen_plate_touch=unchanged, **result)


def full(row, arm):
    times = row[arm]["ticks_ms"]["two"]
    return bool(times) and times[0] + clock.PERIOD <= row["cutoff_ms"]


def summary(rows):
    hist = {name: sum(r["verdict"] == name for r in rows)
            for name in ("speed_excludes", "acceleration_excludes", "other_contact_possible", "not_excluded")}
    exclusions = hist["speed_excludes"] + hist["acceleration_excludes"]
    return dict(total=len(rows), archived_clean=sum(r["archived_clean"] for r in rows),
                frozen_plate_touch=sum(r["frozen_plate_touch"] for r in rows),
                excluded=exclusions, unresolved=len(rows) - exclusions, **hist)


def study(root=clock.ROOT):
    report = clock.run(out=root / "return_clock.json", root=root)
    raw = {name: (root / (name + ".json")).read_bytes()
           for name in ("station_wait", "station_probe", "return_clock")}
    data, previous = json.loads(raw["station_wait"]), json.loads(raw["station_probe"])
    require(sim.DT == DT and sw.TARGET == 640 and geo.HALF == 147. and geo.RADIUS == 33.5
            and sim.mj.__version__ == data["mujoco"], "reference physics changed")
    model = sim.field()
    require(not np.any(model.geom_margin) and not np.any(model.dof_damping)
            and int(model.opt.integrator) == int(sim.mj.mjtIntegrator.mjINT_EULER), "invalid velocity bound")
    controls = {key(z): z for z in previous["controls"]}
    source = {(key(z), z["due_ms"]): z for z in data["rows"]}
    paths, summaries, rows = {}, {}, []
    for iso in data["isolated"]:
        case = iso["case"]
        for arm in ("fixed", "release"):
            history = restore(model, case, arm, arm_data(iso, arm))
            for row in report["rows"]["0"]:
                if row["case"] != case or not full(row, arm):
                    continue
                k = key(row)
                if k not in paths:
                    paths[k] = incoming(controls[k])
                result = evaluate(row, source[k, row["due_ms"]], arm, history, paths[k])
                result["extra_over_fixed"] = arm == "release" and not full(row, "fixed")
                rows.append(result)
    base = report["summaries"]["0"]["all"]["clocks"]["two"]
    for arm in ("fixed", "release"):
        group = [r for r in rows if r["arm"] == arm]
        require(len(group) == base[arm]["full"], "missing full opportunity")
        summaries[arm] = dict(all=summary(group))
        for lane in ("in", "out"):
            for due in clock.DUE:
                summaries[arm][f"{lane}_{due}"] = summary(
                    [r for r in group if r["lane"].startswith(lane + "_") and r["due_ms"] == due])
    summaries["extra_over_fixed"] = summary([r for r in rows if r["extra_over_fixed"]])
    require(summaries["extra_over_fixed"]["total"] == base["full_pairs"]["gained"], "missing gain")
    return dict(scope="Zero wait. First full two-frame decision. Direct first plate touch only.",
                assumptions=dict(instant_response=True, heading_locked=True, no_latency=True,
                                 magnitude_cap_mm_s=SPEED, acceleration_mm_s2=ACCEL, dt_ms=STEP,
                                 end="First strict inside sample of unopposed disk, inclusive",
                                 interval_ms="Offset since dispatch to start of first possible step",
                                 unresolved="Neither feasibility nor successful deflection is established"),
                references=["hardware_v3/coast/station_wait.py:run", "hardware_v3/coast/intercept.py:segment_hit",
                            "https://github.com/erincatto/box2d/blob/v3.1.1/src/geometry.c",
                            "https://github.com/google-deepmind/mujoco"],
                source_sha256={name: sha256(blob).hexdigest() for name, blob in raw.items()},
                summaries=summaries, rows=rows)


def run(save=False, out=OUT):
    if save and out.exists():
        raise FileExistsError(out)
    result = study()
    if save:
        with out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write("\n")
    require(json.loads(out.read_bytes()) == result, "return_reach differs from recomputation")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    result = run(args.save, args.out)
    for k, s in result["summaries"].items():
        print(k, s.get("all", s), flush=True)
    for row in result["rows"]:
        if row["extra_over_fixed"]:
            print(row, flush=True)
