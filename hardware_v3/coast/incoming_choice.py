"""Timing audit for choosing one of two *existing* deflect trajectories."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

from . import deflect as d


# Exposure schedule, delivery lag and decision period, all in ms. These are
# diagnostic clocks, not measurements of a camera or deployment.
CLOCKS = {"arena": (150, 0, 150), "fast": (40, 0, 40), "lagged": (40, 75, 150)}
ERRORS = {"exact": (0, 0), "a5": (5, 1), "b5": (5, -1),
          "a15": (15, 1), "b15": (15, -1)}
FRONT = d.geo.GATE + d.geo.RADIUS


@dataclass(frozen=True)
class Fix:
    capture_ms: int
    ready_ms: int
    x: float
    y: float
    velocity: tuple | None = None  # optional independent (vx, vy, bound) in mm/s


def select(recent, now_ms, error_mm):
    """Classify a visible approach from at most two fixes. No trajectory labels."""
    if not math.isfinite(error_mm) or error_mm < 0 or not math.isfinite(now_ms):
        raise ValueError("invalid observation uncertainty or clock")
    fixes = [z for z in recent if z.ready_ms <= now_ms][-2:]
    if not fixes:
        return "missing"
    for z in fixes:
        if (not all(map(math.isfinite, (z.capture_ms, z.ready_ms, z.x, z.y)))
                or z.capture_ms > z.ready_ms):
            raise ValueError("invalid exposure")
    last = fixes[-1]
    if now_ms - last.capture_ms > 150 or last.x - error_mm <= FRONT:
        return "stale_or_late"
    if last.velocity is not None:
        vx, vy, dv = last.velocity
        if not all(map(math.isfinite, (vx, vy, dv))) or dv < 0:
            raise ValueError("invalid independent velocity")
    elif len(fixes) == 2:
        prev = fixes[0]
        dt = (last.capture_ms - prev.capture_ms) * .001
        if not 0. < dt <= .30:
            return "no_baseline"
        vx, vy = (last.x - prev.x) / dt, (last.y - prev.y) / dt
        dv = 2 * error_mm / dt
    else:
        return "no_velocity"
    if vx + dv >= 0 or abs(vy) <= dv or abs(last.y - 1000.) <= error_mm:
        return "ambiguous"
    return "out" if (last.y - 1000.) * vy > 0 else "in"


def choice(signal):
    return "release" if signal == "out" else "fixed"


def free_path(control):
    """Reconstruct only the free, pre-contact sampled positions for the observer."""
    v = control["start_velocity_m_s"]
    speed = math.hypot(*v)
    a = d.c.CASES[control["case"]][0] * d.MU_G
    step = d.sim.DT
    x, y = 1000., 1000. + d.geo.LANES[control["lane"]][0]
    positions = [(x, y)]
    for k in range(1, d.sim.STEPS + 1):
        travel = max(0., speed - k * a * step) * step * 1000.
        x += travel * v[0] / speed
        y += travel * v[1] / speed
        positions.append((x, y))
    gate = next(k for k, (x, _) in enumerate(positions) if x <= d.geo.GATE)
    if gate != control["gate_step"] or math.dist(positions[-1], control["final_mm"]) > .001:
        raise ValueError("free-path reconstruction disagrees with the archive")
    return positions


def exposures(path, spawn, clock, error):
    interval, lag, _ = CLOCKS[clock]
    e, sign = ERRORS[error]
    frames = []
    for ms in range(0, d.c.HORIZON + 1, interval):
        if ms < spawn or (clock == "arena" and ms // 200 == (ms - 150) // 200):
            continue
        x, y = path[(ms - spawn) // d.c.STEP_MS]
        shift = e * sign * (-1 if len(frames) % 2 else 1)
        # Never pass a free simulation velocity into the classifier.
        frames.append(Fix(ms, ms + lag, x + shift, y + shift))
    return frames


def read_stream(frames, clock, error):
    """The branch is frozen at 0 ms. Later readings are timing diagnostics."""
    period = CLOCKS[clock][2]
    bound = ERRORS[error][0]
    history, cursor = [], 0
    branch = None
    seen = ready = direction = None
    for ms in range(0, d.c.HORIZON + 1, period):
        while cursor < len(frames) and frames[cursor].ready_ms <= ms:
            history.append(frames[cursor])
            history = history[-2:]
            cursor += 1
        hint = select(history, ms, bound)
        if ms == 0:
            branch = choice(hint)
        if seen is None and history:
            seen = ms
        if hint in ("out", "in"):
            ready, direction = ms, hint
            break
    return dict(branch=branch, first_seen_ms=seen, first_direction_ms=ready, direction=direction)


def audit(row, path, clock, error):
    spawn = row["fixed"]["spawn_ms"]
    if (spawn != row["release"]["spawn_ms"] or row["release"]["return_ms"] != 150
            or row["fixed"]["return_ms"] is None
            or not d.c.STEP_MS <= spawn <= d.c.HORIZON):
        raise ValueError("unexpected branch timing")
    # Observe first. Contact labels, lane classes and clean outcomes only
    # grade the recorded decision; none of them can set the chosen branch.
    stream = read_stream(exposures(path, spawn, clock, error), clock, error)
    gate = spawn + next(k for k, (x, _) in enumerate(path) if x <= FRONT) * d.c.STEP_MS
    contact = [ms for a in d.ARMS for hits in row[a]["hits_ms"].values() for ms in hits]
    # Use the earlier continuous plate sweep too, so sub-frame contact does
    # not grant the observer one more frame of uncontested motion.
    contact += [row[a]["free_sweep_ms"] for a in d.ARMS if row[a]["free_sweep_ms"] is not None]
    deadline = min([gate, *contact])
    t = stream["first_direction_ms"]
    timely = t is not None and t < deadline
    # Censor extrapolated readings after either branch could have interfered.
    if not timely:
        stream["first_direction_ms"] = stream["direction"] = None
    if stream["first_seen_ms"] is not None and stream["first_seen_ms"] >= deadline:
        stream["first_seen_ms"] = None
    return dict(**stream, spawn_ms=spawn, common_cutoff_ms=deadline, clock=clock, error=error,
                case=row["case"], stop_x=row["stop_x"], due_ms=row["due_ms"], lane=row["lane"],
                correct=stream["direction"] == row["lane"].split("_")[0] if timely else None,
                clean=row[stream["branch"]]["clean"],
                hindsight_any=any(row[a]["clean"] for a in d.ARMS))


def summarize(rows):
    result = {}
    for clock, error in product(CLOCKS, ERRORS):
        items = [x for x in rows if x["clock"] == clock and x["error"] == error]
        result.setdefault(clock, {})[error] = dict(
            total=len(items), first_fix=sum(x["first_seen_ms"] is not None for x in items),
            direction=sum(x["direction"] is not None for x in items),
            wrong=sum(x["correct"] is False for x in items),
            available_at_zero=sum(x["first_seen_ms"] == 0 for x in items),
            picked_release=sum(x["branch"] == "release" for x in items),
            clean=sum(x["clean"] for x in items),
            hindsight_any=sum(x["hindsight_any"] for x in items))
    return result


def study():
    raw = (d.c.ROOT / "deflect.json").read_bytes()
    base = json.loads(raw)
    expected = set(product(d.c.CASES, d.LANES, d.DEPTHS, d.DUE))
    keys = ("case", "lane", "stop_x")
    paths = {tuple(z[k] for k in keys): free_path(z) for z in base["controls"]}
    rows = []
    for row in base["rows"]:
        key = tuple(row[k] for k in keys)
        expected.remove((*key, row["due_ms"]))
        for clock, error in product(CLOCKS, ERRORS):
            rows.append(audit(row, paths[key], clock, error))
    if expected or base["summary"] != d.summarize(base["rows"]):
        raise ValueError("incomplete reference")
    return dict(scope="Ideal visible positions only. No retrospective branch switches.",
                source_sha256=sha256(raw).hexdigest(), clocks=CLOCKS, errors=ERRORS,
                summary=summarize(rows), rows=rows)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    path = p.parse_args().out
    if path.exists():
        raise FileExistsError(path)
    data = study()
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    for clock, report in data["summary"].items():
        print(clock, report["exact"], {k: v["direction"] for k, v in report.items()})
