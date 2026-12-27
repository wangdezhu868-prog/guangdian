"""One causal lateral waypoint after the delivery choice. Offline, no devices."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from . import incoming_choice as obs


d, sim, c = obs.d, obs.d.sim, obs.d.c
HOLD_MS = 600
SHIFT_MM = d.geo.HALF


def decision(frames, clock, error):
    """Stop on the first definite approach. No contact, arm, time-to-go or lane."""
    result = obs.read_stream(frames, clock, error)
    ms = result["first_direction_ms"]
    fixes = [] if ms is None else [z for z in frames if z.ready_ms <= ms][-2:]
    side = 0
    if ms is not None:
        if (len(fixes) != 2 or any(z.velocity is not None for z in fixes)
                or obs.select(fixes, ms, obs.ERRORS[error][0]) != result["direction"]):
            raise ValueError("expected two independent delivered positions")
        if result["direction"] == "in":
            side = 1 if fixes[-1].y > 1000. else -1
    return dict(first_seen_ms=result["first_seen_ms"], first_direction_ms=ms,
                direction=result["direction"], fixes=[vars(z) for z in fixes], side=side)


class TrackingLoop(c.WaitingReturn):
    """The ordinary return skill; change only the temporary Y waypoint."""
    def __init__(self, prefix, decision_ms, side):
        super().__init__(0)
        if side not in (-1, 0, 1) or side and (decision_ms is None or decision_ms < 0):
            raise ValueError("invalid waypoint cue")
        self.prefix = prefix
        self.cue = decision_ms
        self.side = side
        self.first = self.end = None

    def command(self, skills, position, velocity, target, now, budget):
        ms = self.prefix + round(now * 1000.)
        if self.side and ms >= self.cue:
            if self.first is None:
                self.first = ms
            if ms - self.first < HOLD_MS:
                # Same portable executor, task coordinates and wire rounding as
                # short_play.request. The field yaw never changes.
                skills.best_route[0, :] = target, 1000. + self.side * SHIFT_MM
                skills.best_aff[0, 0] = 1.
                vx, vy = skills.execute(position * 1000., (-1.,) * 5, now, 0, True)
                x, y, _ = sim.body_velocity(vx, vy, math.pi, math.pi, budget)
                return np.array([-round(x * 1000), round(y * 1000)]) * .001
            if self.end is None:
                self.end = ms
        return super().command(skills, position, velocity, target, now, budget)


def roll(model, row, arm, control, cue=None, side=0):
    """Replay the full coupled dynamics, including after a new waypoint."""
    release = arm == "release"
    prefix = (sim.SETUP_MS if release else 0) // c.STEP_MS
    spawn = row[arm]["spawn_ms"] // c.STEP_MS
    if spawn <= prefix or (cue is not None and cue < spawn * c.STEP_MS):
        raise ValueError("cue before observation")
    mu, offset, scale, angle = c.CASES[row["case"]]
    world = sim.setup(model, 100, "center", False, release,
                      variation=(offset, scale, angle, c.servo.window(100)["nominal"]))
    drive = d.Return(release)
    drive.loop = loop = TrackingLoop(prefix * c.STEP_MS, cue, side)
    hist = np.empty((sim.STEPS + 1, 14))
    hits = {key: [] for key in d.HIT.values()}
    for t in range(prefix, sim.STEPS + 1):
        if t == spawn:
            y0 = d.geo.LANES[control["lane"]][0]
            world.qpos[7:9] = 1., 1. + y0 * .001
            world.qvel[7:9] = control["start_velocity_m_s"]
            sim.mj.mj_forward(model, world)
            if any(4 in pair for pair in model.geom_bodyid[world.contact.geom]):
                raise ValueError("insertion overlap")
        hist[t] = (*world.qpos[:2], *world.qpos[4:6], *world.qpos[7:9],
                   *world.qvel[:2], *world.qvel[4:10])
        if t == sim.STEPS:
            break
        applied = drive.follow(world, t - prefix)
        sim.apply_floor(model, world, mu)
        err = applied - world.qvel[:2]
        world.qfrc_applied[:2] = model.body_mass[1] * err * min(1 / .035, 1.8 / max(np.linalg.norm(err), 1.e-8))
        sim.mj.mj_step(model, world)
        for a, b in model.geom_bodyid[world.contact.geom]:
            pair = tuple(sorted((int(a), int(b))))
            if pair in d.HIT:
                hits[d.HIT[pair]].append(t * c.STEP_MS)
            elif pair not in ((0, 3), (1, 3)):
                raise ValueError("unplanned contact")
    if not np.isfinite(hist[prefix:]).all():
        raise ValueError("invalid trajectory")
    inbound = d.outcome(hist[spawn:, 4:6], hist[spawn:, 11:14], spawn * c.STEP_MS)
    own = d.outcome(hist[prefix:, 2:4], hist[prefix:, 8:11], prefix * c.STEP_MS)
    hit = hits["plate"][0] if hits["plate"] else None
    primary = hit is not None and all(hit < t for t in hits["wall"] + hits["piece"])
    clean = primary and inbound["status"] == "never_in" and own["status"] == "rested_in"
    last = hist[-1]
    home = (math.hypot(last[0] - .750, last[1] - 1.) < .035
            and math.hypot(*last[6:8]) < .03)
    result = dict(first_waypoint_ms=loop.first, resume_ms=loop.end,
                  return_ms=(drive.start + prefix) * c.STEP_MS,
                  hits_ms=hits, primary=primary, clean=clean, incoming=inbound, own=own,
                  final_at_station=home, car_final_mm=np.round(last[:2] * 1000., 4).tolist(),
                  max_y_offset_mm=round(float(np.max(abs(hist[prefix:, 1] - 1.)) * 1000.), 4))
    return hist[prefix:].copy(), result


def compare(model, row, arm, control):
    """Collect cues on the unmodified trajectory, then replay each distinct cue.

    No frame past the first decisive pair influences a cue. Equality of the
    entire physical prefix through the actual waypoint change is mandatory.
    """
    baseline, standard = roll(model, row, arm, control)
    for key in ("return_ms", "clean", "hits_ms", "incoming", "own", "car_final_mm"):
        if standard[key] != row[arm][key]:
            raise ValueError(f"baseline differs at {key}")
    prefix = sim.SETUP_MS if arm == "release" else 0
    spawn = row[arm]["spawn_ms"]
    path = (baseline[(spawn - prefix) // c.STEP_MS:, 4:6] * 1000.).tolist()
    runs, reports = {"base": standard}, {}
    for clock, error in product(obs.CLOCKS, obs.ERRORS):
        frames = obs.exposures(path, spawn, clock, error)
        z = decision(frames, clock, error)
        side, cue = z["side"], z["first_direction_ms"]
        name = f"{cue}_{side}" if side else "base"
        if name not in runs:
            moved, result = roll(model, row, arm, control, cue, side)
            start = result["first_waypoint_ms"]
            if start is None or start < cue:
                raise ValueError("missing or premature waypoint")
            n = (start - prefix) // c.STEP_MS + 1
            if not np.array_equal(baseline[:n], moved[:n]):
                raise ValueError("pre-intervention dynamics diverged")
            runs[name] = result
        reports.setdefault(clock, {})[error] = dict(**z, run=name)
    return dict(case=row["case"], lane=row["lane"], stop_x=row["stop_x"],
                due_ms=row["due_ms"], spawn_ms=spawn, arm=arm, prefix_verified=True,
                runs=runs, decisions=reports)


def tally(rows, clock, error):
    pairs = [(r["runs"]["base"], r["runs"][r["decisions"][clock][error]["run"]])
             for r in rows]
    return dict(total=len(pairs), shifted=sum(y["first_waypoint_ms"] is not None for _, y in pairs),
                before=sum(x["clean"] for x, _ in pairs), after=sum(y["clean"] for _, y in pairs),
                gained=sum(y["clean"] and not x["clean"] for x, y in pairs),
                lost=sum(x["clean"] and not y["clean"] for x, y in pairs),
                own_retained=sum(y["own"]["status"] == "rested_in" for _, y in pairs),
                unresolved=sum("unresolved" in (y["own"]["status"], y["incoming"]["status"])
                               for _, y in pairs),
                end_station=sum(y["final_at_station"] for _, y in pairs))


def summarize(rows):
    result = {}
    for arm in d.ARMS:
        all_rows = [r for r in rows if r["arm"] == arm]
        late = [r for r in all_rows if r["due_ms"] == 2100 and r["lane"].startswith("in_")]
        result[arm] = {clock: {error: dict(all=tally(all_rows, clock, error),
                                          late_in=tally(late, clock, error))
                               for error in obs.ERRORS} for clock in obs.CLOCKS}
    return result


def study():
    raw = (c.ROOT / "deflect.json").read_bytes()
    base = json.loads(raw)
    if base["summary"] != d.summarize(base["rows"]) or base["step_ms"] != c.STEP_MS:
        raise ValueError("invalid reference")
    lookup = {(z["case"], z["lane"], z["stop_x"]): z for z in base["controls"]}
    expected = set(product(c.CASES, d.LANES, d.DEPTHS, d.DUE))
    model = sim.field()
    rows = []
    for source in base["rows"]:
        key = source["case"], source["lane"], source["stop_x"]
        expected.remove((*key, source["due_ms"]))
        for arm in d.ARMS:
            rows.append(compare(model, source, arm, lookup[key]))
    if expected:
        raise ValueError("missing condition")
    return dict(scope="One new lateral waypoint on visible inward approach; no hardware",
                source_sha256=sha256(raw).hexdigest(), mujoco=sim.mj.__version__,
                shift_mm=SHIFT_MM, hold_ms=HOLD_MS, clocks=obs.CLOCKS, errors=obs.ERRORS,
                summaries=summarize(rows), rows=rows)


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
    for arm, clocks in data["summaries"].items():
        for name, evidence in clocks.items():
            print(arm, name, evidence["exact"]["all"],
                  "late in", {k: v["late_in"]["after"] for k, v in evidence.items()})
