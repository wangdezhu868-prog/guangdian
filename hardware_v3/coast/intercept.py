"""First contact with a prescribed incoming disc. No commands or opponent policy."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from . import cover as c
from hardware_v3.contact_fit.simulation import R


HALF = 147.
RADIUS = R * 1000.
GATE = 400.
VX = .5  # positive magnitude, mm per ms towards -X
LEAD = 1200
DUE = (1200, 1500, 1800, 2100, 2400, 2700)
LANES = {"center": (0, 0), "wide_top": (-200, -200), "wide_bottom": (200, 200),
         "out_top": (-140, -240), "out_bottom": (140, 240),
         "in_top": (-370, -130), "in_bottom": (370, 130)}
CUTS = {"edge": -RADIUS / VX, "center": 0., "whole": RADIUS / VX}
EPS = 1.e-8


def segment_hit(a, b, half=HALF, radius=RADIUS):
    """First relative segment fraction against a square dilated by a disc.

    Flat sides plus vertex circles, following the line/circle and capsule
    decomposition in Box2D v3.1.1 src/geometry.c. Initial overlap counts here.
    For two discs use half=0 and radius equal to the sum of their radii.
    """
    x, y = map(float, a)
    u, v = map(float, b)
    if half < 0 or radius <= 0 or not all(map(math.isfinite, (x, y, u, v, half, radius))):
        raise ValueError("invalid segment")
    if math.hypot(max(0., abs(x) - half), max(0., abs(y) - half)) <= radius + EPS:
        return 0.
    dx, dy = u - x, v - y
    dd = dx * dx + dy * dy
    if dd == 0.:
        return None
    first = math.inf
    if half:
        for p, q, dp, dq in ((x, y, dx, dy), (y, x, dy, dx)):
            if dp != 0.:
                for face in (-half - radius, half + radius):
                    f = (face - p) / dp
                    if 0. <= f <= 1. and abs(q + f * dq) <= half + EPS:
                        first = min(first, f)
    corners = product((-half, half), repeat=2) if half else ((0., 0.),)
    for cx, cy in corners:
        px, py = x - cx, y - cy
        foot = -(px * dx + py * dy) / dd
        perpendicular2 = (px * dy - py * dx)**2 / dd
        gap = radius**2 - perpendicular2
        if gap >= -EPS:
            f = foot - math.sqrt(max(0., gap) / dd)
            if -1.e-12 <= f <= 1. + 1.e-12:
                first = min(first, max(0., min(1., f)))
    return None if math.isinf(first) else first


def sweep(times, relative, half=HALF, radius=RADIUS):
    """Continuous contact over linear segments. The bounding square only culls."""
    times = np.asarray(times, dtype=float)
    relative = np.asarray(relative, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or relative.shape != (len(times), 2)
            or not np.isfinite(relative).all() or not np.isfinite(times).all()
            or not np.all(np.diff(times) > 0.) or not math.isfinite(half + radius)
            or half < 0. or radius <= 0.):
        raise ValueError("invalid trajectory")
    a, b = relative[:-1], relative[1:]
    broad = ((np.minimum(a, b) <= half + radius + EPS)
             & (np.maximum(a, b) >= -half - radius - EPS)).all(axis=1)
    for i in np.flatnonzero(broad):
        f = segment_hit(a[i], b[i], half, radius)
        if f is not None:
            return float(times[i] + f * (times[i + 1] - times[i]))
    return None


def restore(model, row, wait):
    """Recover cover's poses. The new virtual disc is never a control input."""
    release = wait is not None
    old = row["release"][str(wait)] if release else row["fixed"]
    mu, offset, scale, deg = c.CASES[row["case"]]
    cfg = dict(dist_mm=100, mu=mu, error="center", occupied=False, station="forward",
               variation=(offset, scale, deg, c.servo.window(100)["nominal"]), budget=.65, early=True)
    loop = c.WaitingReturn(wait if release else 0)
    target = c.gmr.Target(row["mode"], row["phase_ms"] // c.STEP_MS)
    commands = []

    def sample(tick, cmd):
        applied = target(tick, cmd)
        commands.append(applied.copy())
        return applied

    outcome = c.sim.trial(model, **cfg, release=release, sample_target=sample, return_loop=loop)
    state, inside, rest = c._replay(model, cfg, release, commands, outcome)
    delay = c.sim.SETUP_MS if release else 0
    prefix = delay // c.STEP_MS
    local = np.maximum(0, np.arange(c.sim.STEPS + 1) - prefix)
    speed = state[local, 2:4].copy()
    speed[:prefix] = 0.
    spans = c.windows(state[local, :2], speed, inside[local], rest[local])
    resume = loop.resume_ms + delay
    ix = np.flatnonzero((speed[:, 0] >= .03) & (np.arange(len(local)) * c.STEP_MS >= resume))
    outward = int(ix[0]) * c.STEP_MS if ix.size else None
    if (spans != old["spans_ms"] or delay != old["setup_ms"] or resume != old["resume_ms"]
            or outward != old["outward_30_ms"] or outcome["contacts"] != old["local_3s_contacts"]
            or outcome["recontact"] != old["local_3s_recontact"]):
        raise ValueError("different cover replay")
    return state[local, :2] * 1000., state[local, 4:6] * 1000., old


def incoming(lane, due):
    """The centre reaches x=400 at due. Include all three crossing times."""
    if lane not in LANES or due not in DUE:
        raise ValueError("undeclared arrival")
    t = np.unique(np.r_[np.arange(due - LEAD, due + CUTS["whole"], c.STEP_MS),
                        [due + dt for dt in CUTS.values()]])
    y0, y1 = LANES[lane]
    xy = np.column_stack((GATE + VX * (due - t), 1000 + y1 + (y1 - y0) * (t - due) / LEAD))
    if (t[0] < 0 or t[-1] > c.HORIZON or
            np.any(np.abs(xy[t >= due + CUTS["edge"], 1] - 1000) >= 300 - RADIUS)):
        raise ValueError("arrival misses the aperture or horizon")
    return t, xy


def sample_xy(path, times):
    ticks = np.arange(len(path)) * c.STEP_MS
    return np.column_stack([np.interp(times, ticks, axis) for axis in path.T])


def encounter(trajectory, lane, due):
    car, own, old = trajectory
    times, incoming_xy = incoming(lane, due)
    rel = incoming_xy - sample_xy(car, times)
    plate = sweep(times, rel)
    disc = sweep(times, incoming_xy - sample_xy(own, times), 0., 2 * RADIUS)
    if disc is not None and (plate is None or disc <= plate + EPS):
        # A previous or simultaneous disc-disc event invalidates the free
        # projected continuation. Do not credit the later board crossing.
        return dict(kind="piece_first_or_tie", ms=round(disc, 7))
    if plate is None:
        return dict(kind="none", ms=None)
    x, y = (float(np.interp(plate, times, v)) for v in rel.T)
    point = sample_xy(car, [plate])[0]
    if abs(x) > HALF + EPS and abs(y) > HALF + EPS:
        face = "corner"
    elif abs(x) > HALF + EPS:
        face = "+X" if x > 0 else "-X"
    else:
        face = "+Y" if y > 0 else "-Y"
    outward = old["outward_30_ms"]
    moved = outward is not None and outward < plate - EPS
    spans = old["spans_ms"]["plate"]
    # Only use observed earlier samples for the history flag. The current
    # point-on-plate condition uses the interpolated pose at contact.
    held = max(abs(point[0] - 750.), abs(point[1] - 1000.)) < HALF
    gap_seen = not spans or spans[0][0] != 0 or spans[0][1] + c.STEP_MS < plate - EPS
    cover = "gap" if not held else "regained" if gap_seen else "held"
    return dict(kind="plate", ms=round(plate, 7), face=face, outward_before=moved,
                request_before=old["resume_ms"] < plate - EPS, coverage=cover,
                car_mm=np.round(point, 6).tolist(),
                incoming_mm=np.round(point + [x, y], 6).tolist())


def label(event, due, cut, require_return=False):
    """Strictly before the selected threshold. Equality does not count."""
    if event["ms"] is None or event["ms"] >= due + CUTS[cut] - 1.e-7:
        return False
    if event["kind"] == "piece_first_or_tie":
        return None
    return not require_return or event["outward_before"]


def tally(pairs, cut="edge", require_return=False):
    totals = dict(both=0, fixed_only=0, release_only=0, neither=0, unknown=0)
    for due, a, b in pairs:
        x, y = [label(e, due, cut, require_return) for e in (a, b)]
        if x is None or y is None:
            totals["unknown"] += 1
        else:
            totals[("neither", "fixed_only", "release_only", "both")[int(x) + 2 * int(y)]] += 1
    return totals


def summarize(rows):
    result = {}
    for mode, wait in product(c.MODES, c.WAITS):
        pairs = [(r["lane"], r["due_ms"], r["fixed"], r["release"][str(wait)])
                 for r in rows if r["mode"] == mode]
        all_pairs = [r[1:] for r in pairs]
        item = {k: tally(all_pairs, k) for k in CUTS}
        item["after_outward_edge"] = tally(all_pairs, require_return=True)
        item["lanes"] = {lane: tally(r[1:] for r in pairs if r[0] == lane) for lane in LANES}
        item["due"] = {str(t): tally(r[1:] for r in pairs if r[1] == t) for t in DUE}
        for idx, arm in ((2, "fixed"), (3, "release")):
            hits = [r[idx] for r in pairs if label(r[idx], r[1], "edge")]
            item[arm] = dict(hits=len(hits), after_outward=sum(e["outward_before"] for e in hits),
                             corner=sum(e["face"] == "corner" for e in hits),
                             **{k: sum(e["coverage"] == k for e in hits)
                                for k in ("held", "gap", "regained")})
        result.setdefault(mode, {})[str(wait)] = item
    return result


def study():
    raw = (c.ROOT / "cover.json").read_bytes()
    data = json.loads(raw)
    expected = set(product(c.MODES, (5, 10), c.CASES))
    if (data["cases"] != {k: list(v) for k, v in c.CASES.items()}
            or data["waits_ms"] != list(c.WAITS) or data["step_ms"] != c.STEP_MS
            or data["reference_sha256"] != sha256((c.ROOT / "gmr_return.json").read_bytes()).hexdigest()
            or data["summary"] != c.compare(data["rows"])):
        raise ValueError("inconsistent archived inputs")
    model = c.sim.field()
    rows = []
    for r in data["rows"]:
        expected.remove((r["mode"], r["phase_ms"], r["case"]))
        fixed = restore(model, r, None)
        released = {str(w): restore(model, r, w) for w in c.WAITS}
        for lane, due in product(LANES, DUE):
            events = {k: encounter(path, lane, due) for k, path in released.items()}
            rows.append(dict(mode=r["mode"], phase_ms=r["phase_ms"], case=r["case"],
                             lane=lane, due_ms=due, fixed=encounter(fixed, lane, due), release=events))
    if expected:
        raise ValueError("missing return trajectories")
    return dict(scope="Geometric first contact only. No collision response or win prediction.",
                cover_sha256=sha256(raw).hexdigest(), mujoco=c.sim.mj.__version__,
                step_ms=c.STEP_MS, lanes_mm=LANES, due_ms=DUE, lead_ms=LEAD,
                half_mm=HALF, radius_mm=RADIUS, speed_x_mm_s=-VX * 1000, cuts_ms=CUTS,
                summary=summarize(rows), rows=rows)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    path = p.parse_args().out
    if path.exists():
        raise FileExistsError(path)
    report = study()
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    for mode, group in report["summary"].items():
        for wait, item in group.items():
            print(mode, wait, "before leading edge", item["edge"], "after return", item["after_outward_edge"])
