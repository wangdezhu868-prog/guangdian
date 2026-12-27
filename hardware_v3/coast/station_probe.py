"""Frozen 640 versus 750 mm return, independently perturbed scoring paths."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from . import incoming_station as st


sim, d, c = st.sim, st.d, st.c
STATIONS = (750, 640)
DUE = (1050, 1950)
STOP = 310
DELTAS = (-1, 1)


def path(lane, start_sign, stop_sign):
    """Signed offsets from y=1000. Both signs are relative to the centreline."""
    if lane not in d.LANES or start_sign not in DELTAS or stop_sign not in DELTAS:
        raise ValueError("undeclared probe")
    y0, y1 = d.geo.LANES[lane]
    mirror = 1 if y0 > 0 else -1
    y2 = y0 + (y1 - y0) * (STOP - 1000.) / (d.geo.GATE - 1000.)
    return y0 + mirror * start_sign * d.geo.RADIUS, y2 + mirror * stop_sign * d.geo.RADIUS / 4.


def control(model, case, lane, start_sign, stop_sign):
    """Construct the new boundary state and verify it in an empty lane."""
    start, stop = path(lane, start_sign, stop_sign)
    mu = c.CASES[case][0]
    direction = np.array([STOP - 1000., stop - start])
    distance = np.linalg.norm(direction) * .001
    # The discrete ground-friction stop equation from deflect.state_for_control.
    a, dt = mu * d.MU_G, sim.DT
    n = math.ceil((math.sqrt(1. + 8. * distance / (a * dt**2)) - 1.) / 2.)
    speed = distance / (n * dt) + .5 * a * dt * (n + 1)
    v = direction * (speed / np.linalg.norm(direction))
    world = sim.setup(model, 100, "center", False, False)
    world.qpos[:2] = (.35, .2)
    world.qpos[4:6] = (1.60, .45)
    world.qpos[7:9] = (1., 1. + .001 * start)
    world.qvel[7:9] = v
    history = np.empty((sim.STEPS + 1, 5))
    for k in range(sim.STEPS + 1):
        history[k] = (*world.qpos[7:9], *world.qvel[7:10])
        if k < sim.STEPS:
            sim.apply_floor(model, world, mu)
            sim.mj.mj_step(model, world)
            if world.ncon:
                raise ValueError("unplanned contact in scoring control")
    answer = d.outcome(history[:, :2], history[:, 2:], 0)
    gate = d.first(history[:, 0] <= .4)
    if (gate is None or answer["status"] != "rested_in"
            or math.dist(answer["final_mm"], (STOP, 1000. + stop)) > .001):
        raise ValueError("unopposed probe did not score as prescribed")
    return dict(case=case, lane=lane, start_sign=start_sign, stop_sign=stop_sign,
                start_y_offset_mm=start, stop_y_offset_mm=stop, gate_step=gate,
                start_velocity_m_s=v.tolist(), **answer)


def pair(model, z, due, arm):
    if due not in DUE or arm not in d.ARMS:
        raise ValueError("unexpected pairing")
    spawn = due - z["gate_step"] * c.STEP_MS
    row = dict(case=z["case"], due_ms=due, **{arm: dict(spawn_ms=spawn)})
    outputs = {}
    prefix = None
    for x in STATIONS:
        p, result = st.run(model, row, arm, z, x, start_y_offset_mm=z["start_y_offset_mm"])
        if prefix is None:
            prefix = p
        elif not np.array_equal(prefix, p):
            raise ValueError("delivery changed")
        outputs[str(x)] = result
    if outputs["640"]["return_ms"] != outputs["750"]["return_ms"]:
        raise ValueError("return time changed")
    return dict(case=z["case"], lane=z["lane"], start_sign=z["start_sign"],
                stop_sign=z["stop_sign"], due_ms=due, spawn_ms=spawn, arm=arm,
                delivery_verified=True, stations=outputs)


def metrics(rows):
    old = st.tally(rows, 750)
    new = st.tally(rows, 640)
    return dict(total=len(rows), baseline=old["clean"], candidate=new["clean"],
                gained=new["gained"], lost=new["lost"], net=new["gained"] - new["lost"],
                both=old["clean"] - new["lost"], neither=len(rows) - old["clean"] - new["gained"],
                **{key: [old[key], new[key]] for key in
                   ("own_retained", "unresolved", "contacts", "touched_entered", "end_station")})


def summarize(rows):
    result = {}
    for arm in d.ARMS:
        group = [r for r in rows if r["arm"] == arm]
        stats = dict(all=metrics(group))
        for due, direction in product(DUE, ("out", "in")):
            stats[f"{direction}_{due}"] = metrics(
                [r for r in group if r["due_ms"] == due and r["lane"].startswith(direction + "_")])
        for a, b in product(DELTAS, repeat=2):
            stats[f"shift_{a}_{b}"] = metrics(
                [r for r in group if r["start_sign"] == a and r["stop_sign"] == b])
        result[arm] = stats
    return result


def study():
    raw = (c.ROOT / "incoming_station.json").read_bytes()
    previous = json.loads(raw)
    if (st.REFERENCE != 750 or previous["summaries"] != st.summarize(previous["rows"])
            or not set(STATIONS) <= set(st.STATIONS)):
        raise ValueError("invalid station reference")
    model = sim.field()
    controls, rows = [], []
    for config in product(c.CASES, d.LANES, DELTAS, DELTAS):
        z = control(model, *config)
        controls.append(z)
        for due, arm in product(DUE, d.ARMS):
            rows.append(pair(model, z, due, arm))
    return dict(scope="Frozen paired perturbation grid; not a match probability",
                source_sha256=sha256(raw).hexdigest(), mujoco=sim.mj.__version__,
                stations_mm=STATIONS, due_ms=DUE, stop_x_mm=STOP, summaries=summarize(rows),
                controls=controls, rows=rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    dest = parser.parse_args().out
    if dest.exists():
        raise FileExistsError(dest)
    data = study()
    with dest.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    for arm, values in data["summaries"].items():
        print(arm, values["all"], {k: (v["gained"], v["lost"])
                                   for k, v in values.items() if k != "all"})
