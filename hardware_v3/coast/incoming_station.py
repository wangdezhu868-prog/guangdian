"""Precommitted longitudinal return points, paired post-contact dynamics."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from . import deflect as d


sim, c = d.sim, d.c
REFERENCE = sim.TARGETS["forward"]
STATIONS = (REFERENCE, 640, 610, 680)


def line_margin(lane, x):
    """Millimetres of projected overlap along the normal to an infinite line."""
    y0, y1 = d.geo.LANES[lane]
    slope = (y1 - y0) / (d.geo.GATE - 1000.)
    offset = y0 + slope * (x - 1000.)
    projected = d.geo.HALF * (1. + abs(slope))
    return d.geo.RADIUS + (projected - abs(offset)) / math.hypot(1., slope)


class StationLoop(c.WaitingReturn):
    def __init__(self, station):
        super().__init__(0)
        if station not in STATIONS:
            raise ValueError("unregistered station")
        self.station = station
        self.peak_request = 0.

    def command(self, skills, position, velocity, target, now, budget):
        if target != REFERENCE:
            raise ValueError("changed original target")
        v = super().command(skills, position, velocity, self.station, now, budget)
        self.peak_request = max(self.peak_request, float(np.abs(v).sum()))
        if self.peak_request > budget:
            raise ValueError("body-axis sum exceeds wheel budget")
        return v


def run(model, row, arm, control, station, *, start_y_offset_mm=None):
    """Change only the target of the 40 ms loop. No teleporting after setup."""
    release = arm == "release"
    prefix = (sim.SETUP_MS if release else 0) // c.STEP_MS
    spawn = row[arm]["spawn_ms"] // c.STEP_MS
    if (spawn <= prefix or (spawn + control["gate_step"]) * c.STEP_MS != row["due_ms"]
            or control["status"] != "rested_in"):
        raise ValueError("invalid scoring control")
    mu, offset, scale, angle = c.CASES[row["case"]]
    world = sim.setup(model, 100, "center", False, release,
                      variation=(offset, scale, angle, c.servo.window(100)["nominal"]))
    drive = d.Return(release)
    drive.loop = loop = StationLoop(station)
    hist = np.empty((sim.STEPS + 1, 14))
    contacts = {k: [] for k in d.HIT.values()}
    peak = 0.
    for t in range(prefix, sim.STEPS + 1):
        if t == spawn:
            y0 = d.geo.LANES[control["lane"]][0] if start_y_offset_mm is None else start_y_offset_mm
            world.qpos[7:9] = 1., 1. + .001 * y0
            world.qvel[7:9] = control["start_velocity_m_s"]
            sim.mj.mj_forward(model, world)
            if any(4 in pair for pair in model.geom_bodyid[world.contact.geom]):
                raise ValueError("insertion overlap")
        hist[t] = (*world.qpos[:2], *world.qpos[4:6], *world.qpos[7:9],
                   *world.qvel[:2], *world.qvel[4:10])
        if t == sim.STEPS:
            break
        v = drive.follow(world, t - prefix)
        peak = max(peak, float(abs(v[0]) + abs(v[1])))
        sim.apply_floor(model, world, mu)
        err = v - world.qvel[:2]
        world.qfrc_applied[:2] = model.body_mass[1] * err * min(1 / .035, 1.8 / max(np.linalg.norm(err), 1.e-8))
        sim.mj.mj_step(model, world)
        for a, b in model.geom_bodyid[world.contact.geom]:
            pair = tuple(sorted((int(a), int(b))))
            if pair in d.HIT:
                contacts[d.HIT[pair]].append(t * c.STEP_MS)
            elif pair not in ((0, 3), (1, 3)):
                raise ValueError("unplanned contact")
    if peak > .65 or not np.isfinite(hist[prefix:]).all():
        raise ValueError("invalid motion")
    incoming = d.outcome(hist[spawn:, 4:6], hist[spawn:, 11:14], spawn * c.STEP_MS)
    own = d.outcome(hist[prefix:, 2:4], hist[prefix:, 8:11], prefix * c.STEP_MS)
    plate = contacts["plate"]
    hit = plate[0] if plate else None
    primary = hit is not None and all(hit < t for t in contacts["piece"] + contacts["wall"])
    clean = primary and incoming["status"] == "never_in" and own["status"] == "rested_in"
    impact = None
    if hit is not None:
        state = hist[hit // c.STEP_MS]
        impact = dict(ms=hit, face=d.face_at((state[4:6] - state[:2]) * 1000.),
                      car_mm=np.round(state[:2] * 1000., 4).tolist())
    final = hist[-1]
    home = (math.hypot(final[0] - .001 * station, final[1] - 1.) < .035
            and math.hypot(*final[6:8]) < .03)
    switch = prefix + drive.start
    return hist[prefix:switch+1].copy(), dict(
        return_ms=switch * c.STEP_MS, clean=clean, primary=primary, impact=impact,
        incoming=incoming, own=own, hits_ms=contacts, final_at_station=home,
        car_at_spawn_mm=np.round(hist[spawn, :2] * 1000., 4).tolist(),
        car_final_mm=np.round(final[:2] * 1000., 4).tolist(),
        peak_return_request_m_s=round(loop.peak_request, 5),
        peak_applied_target_m_s=round(peak, 5))


def compare(model, row, arm, control):
    baseline, standard = run(model, row, arm, control, REFERENCE)
    for key in ("return_ms", "hits_ms", "clean", "incoming", "own", "car_final_mm"):
        if standard[key] != row[arm][key]:
            raise ValueError(f"baseline differs at {key}")
    results = {str(REFERENCE): standard}
    for station in STATIONS[1:]:
        history, z = run(model, row, arm, control, station)
        if z["return_ms"] != standard["return_ms"] or not np.array_equal(history, baseline):
            raise ValueError("delivery has changed")
        results[str(station)] = z
    return dict(case=row["case"], lane=row["lane"], stop_x=row["stop_x"],
                due_ms=row["due_ms"], spawn_ms=row[arm]["spawn_ms"], arm=arm,
                delivery_verified=True, stations=results)


def tally(rows, station):
    pairs = [(r["stations"][str(REFERENCE)], r["stations"][str(station)]) for r in rows]
    return dict(total=len(pairs), clean=sum(y["clean"] for _, y in pairs),
                gained=sum(y["clean"] and not x["clean"] for x, y in pairs),
                lost=sum(x["clean"] and not y["clean"] for x, y in pairs),
                own_retained=sum(y["own"]["status"] == "rested_in" for _, y in pairs),
                unresolved=sum("unresolved" in (y["own"]["status"], y["incoming"]["status"])
                               for _, y in pairs),
                contacts=sum(y["impact"] is not None for _, y in pairs),
                touched_entered=sum(y["impact"] is not None and y["incoming"]["entered"]
                                    for _, y in pairs),
                end_station=sum(y["final_at_station"] for _, y in pairs))


def summarize(rows):
    result = {}
    for arm in d.ARMS:
        group = [r for r in rows if r["arm"] == arm]
        result[arm] = {}
        for station in STATIONS:
            stats = dict(all=tally(group, station))
            for due, direction in product(d.DUE, ("out", "in")):
                stats[f"{direction}_{due}"] = tally(
                    [r for r in group if r["due_ms"] == due and r["lane"].startswith(direction + "_")],
                    station)
            result[arm][str(station)] = stats
    return result


def study():
    raw = (c.ROOT / "deflect.json").read_bytes()
    base = json.loads(raw)
    if base["summary"] != d.summarize(base["rows"]) or base["step_ms"] != c.STEP_MS:
        raise ValueError("invalid archive")
    controls = {(z["case"], z["lane"], z["stop_x"]): z for z in base["controls"]}
    expected = set(product(c.CASES, d.LANES, d.DEPTHS, d.DUE))
    model = sim.field()
    rows = []
    for row in base["rows"]:
        key = row["case"], row["lane"], row["stop_x"]
        expected.remove((*key, row["due_ms"]))
        for arm in d.ARMS:
            rows.append(compare(model, row, arm, controls[key]))
    if expected:
        raise ValueError("missing condition")
    margins = {str(x): {k: round(line_margin(k, x), 4) for k in d.LANES} for x in STATIONS}
    return dict(scope="Preselected stationary targets; dynamic motion; no sensors or hardware",
                source_sha256=sha256(raw).hexdigest(), mujoco=sim.mj.__version__,
                static_margin_mm=margins, summaries=summarize(rows), rows=rows)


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
        for x, stats in values.items():
            print(arm, x, stats["all"], {k: v["clean"] for k, v in stats.items() if k != "all"})
