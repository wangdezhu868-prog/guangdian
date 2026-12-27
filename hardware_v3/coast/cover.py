"""Static point coverage after a hypothetical release. Offline MuJoCo only."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median

import numpy as np

from . import gmr_return as gmr


servo = gmr.servo
sim = servo.sim
ROOT = Path(__file__).resolve().parent
MODES = ("stock", "zero")
CASES = {"short": (.40, 15, .92, 4), "center": (.32, 0, 1., 0), "long": (.24, -15, 1.08, 0)}
WAITS = (0, 150, 600, 1050, 1200, 1500)
DEADLINES = tuple(range(300, 3001, 300))
METRICS = ("plate", "near", "station", "goal_rest", "plate_goal", "near_goal", "both")
STEP_MS = 5
HORIZON = 3000
HOLD = 100


class WaitingReturn(servo.ReturnLoop):
    """Suppress return requests before the hypothetical post-separation wait ends."""

    def __init__(self, wait):
        super().__init__("skill40")
        if wait not in WAITS:
            raise ValueError("unregistered wait")
        self.wait = wait
        self.resume_ms = None

    def command(self, skills, position, velocity, target, now, budget):
        ms = round(now * 1000)
        if ms < self.wait:
            return np.zeros(2)
        if self.resume_ms is None:
            self.resume_ms = ms
        return super().command(skills, position, velocity, target, now, budget)


def runs(mask):
    """Inclusive sample times, including t=0. No interpolation across samples."""
    values = np.asarray(mask, dtype=bool)
    if values.ndim != 1:
        raise ValueError("one time series required")
    changes = np.flatnonzero(np.diff(np.r_[False, values, False])).tolist()
    return [[a * STEP_MS, (b - 1) * STEP_MS]
            for a, b in zip(changes[::2], changes[1::2], strict=True)]


def covered(spans, deadline):
    """All 21 samples in the preceding closed 100 ms interval must qualify."""
    if not HOLD <= deadline <= HORIZON or deadline % STEP_MS:
        raise ValueError("deadline outside sampled horizon")
    return any(a <= deadline - HOLD and b >= deadline for a, b in spans)


def sustained(spans):
    """Retrospective onset, never used for a decision at an earlier deadline."""
    if covered(spans, HORIZON):
        return spans[-1][0]
    return None


def windows(xy, velocity, inside, resting):
    """Coordinates in m. All masks share the same absolute start and end."""
    n = 1 + HORIZON // STEP_MS
    if (xy.shape != (n, 2) or velocity.shape != (n, 2)
            or inside.shape != (n,) or resting.shape != (n,)
            or not np.isfinite(xy).all() or not np.isfinite(velocity).all()):
        raise ValueError("invalid absolute trace")
    off = xy * 1000 - [sim.TARGETS["forward"], 1000.]
    plate = np.max(np.abs(off), axis=1) < 147.
    near = np.linalg.norm(off, axis=1) < 35.
    station = near & (np.linalg.norm(velocity, axis=1) < .03)
    goal = inside & resting
    return {name: runs(value) for name, value in zip(
        METRICS, (plate, near, station, goal, plate & goal, near & goal, station & goal),
        strict=True)}


def _state(d):
    return (*d.qpos[:2], *d.qvel[:2], *d.qpos[4:6], *d.qvel[4:10])


def _replay(model, cfg, release, commands, expected):
    """Replay the exact applied targets in a separate data object to recover
    5 ms poses. The archived trial API exposes only outcome times, not poses.
    This observer never feeds the original controller.
    """
    if len(commands) != sim.STEPS:
        raise ValueError("incomplete command trace")
    d = sim.setup(model, 100, "center", False, release, variation=cfg["variation"])
    state = np.empty((sim.STEPS + 1, 12))
    state[0] = _state(d)
    for i, applied in enumerate(commands, 1):
        sim.apply_floor(model, d, cfg["mu"])
        err = applied - d.qvel[:2]
        d.qfrc_applied[:2] = model.body_mass[1] * err * min(1 / .035, 1.8 / max(np.linalg.norm(err), 1.e-8))
        sim.mj.mj_step(model, d)
        state[i] = _state(d)
    if not np.isfinite(state).all():
        raise ValueError("nonfinite replay")
    inside = np.array([sim.inside(x, y) for x, y in state[:, 4:6]])
    rest = ((np.max(np.abs(state[:, [6, 7, 9, 10]]), axis=1) < .001)
            & (np.max(np.abs(state[:, [8, 11]]), axis=1) < .03))
    ready = ((np.linalg.norm(state[:, :2] * 1000 - [750., 1000.], axis=1) < 35.)
             & (np.linalg.norm(state[:, 2:4], axis=1) < .03))
    first = np.flatnonzero(inside)
    replayed = dict(first_in_ms=int(first[0]) * STEP_MS if first.size else None,
                    station_ms=sim.stable_suffix_ms(ready[1:]),
                    settled_ms=sim.stable_suffix_ms(rest[1:]),
                    both_ms=sim.stable_suffix_ms((ready & rest)[1:]),
                    final_car_mm=np.round(state[-1, :2] * 1000, 2).tolist(),
                    final_piece_mm=np.round(state[-1, 4:6] * 1000, 2).tolist())
    if any(expected[k] != v for k, v in replayed.items()):
        raise ValueError("observer diverged from the closed-loop trial")
    return state, inside, rest


def trial(model, case, mode, phase, release, wait, reference):
    if (not release and wait != 0) or case not in CASES or mode not in MODES:
        raise ValueError("unsupported arm")
    if (sim.STEPS * STEP_MS != HORIZON or sim.DT * 1000 != STEP_MS
            or sim.SETUP_MS != 150 or sim.TARGETS["forward"] != 750):
        raise ValueError("reference timing or geometry changed")
    mu, offset, scale, deg = CASES[case]
    cfg = dict(dist_mm=100, mu=mu, error="center", occupied=False, station="forward",
               variation=(offset, scale, deg, servo.window(100)["nominal"]), budget=.65, early=True)
    loop = WaitingReturn(wait)
    target = gmr.Target(mode, phase)
    commands = []

    def sample(tick, cmd):
        applied = target(tick, cmd)
        commands.append(applied.copy())
        return applied

    outcome = sim.trial(model, **cfg, release=release, sample_target=sample, return_loop=loop)
    if wait == 0 and outcome != reference:
        raise ValueError("baseline differs from gmr_return.json")
    if loop.resume_ms is None or (release and loop.resume_ms != 40 * ((wait + 39) // 40)):
        raise ValueError("missing or off-grid return request")
    state, inside, rest = _replay(model, cfg, release, commands, outcome)
    # For the preparation interval assume a stationary car and an unscored
    # stationary disc at the prescribed initial positions. Separation is the
    # boundary state of the archived simulation. Drop the excess tail before
    # evaluating any common-clock condition.
    setup = sim.SETUP_MS if release else 0
    prefix = setup // STEP_MS
    local = np.maximum(0, np.arange(sim.STEPS + 1) - prefix)
    velocity = state[local, 2:4].copy()
    velocity[:prefix] = 0.
    spans = windows(state[local, :2], velocity, inside[local], rest[local])
    resume = loop.resume_ms
    first_target = next((i * STEP_MS + setup for i, u in enumerate(commands)
                         if resume <= i * STEP_MS < HORIZON - setup and u[0] > 0.), None)
    outward = np.flatnonzero((velocity[:, 0] >= .03)
                             & (np.arange(len(local)) * STEP_MS >= setup + resume))
    return dict(setup_ms=setup, wait_ms=wait, resume_ms=setup + resume,
                first_positive_target_ms=first_target,
                outward_30_ms=int(outward[0]) * STEP_MS if outward.size else None,
                first_in_ms=next((i * STEP_MS for i in range(len(local)) if inside[local[i]]), None),
                spans_ms=spans, sustained_ms={k: sustained(v) for k, v in spans.items()},
                archive_match=wait == 0, observer_match=True,
                # Keep local-clock, full-horizon contacts separate from deadlines.
                local_3s_contacts=outcome["contacts"], local_3s_recontact=outcome["recontact"])


def compare(rows):
    summary = {}
    for mode, wait in product(MODES, WAITS):
        pairs = [(r["fixed"], r["release"][str(wait)]) for r in rows if r["mode"] == mode]
        item = {}
        for key in METRICS:
            savings = [a["sustained_ms"][key] - b["sustained_ms"][key] for a, b in pairs
                       if None not in (a["sustained_ms"][key], b["sustained_ms"][key])]
            deadlines = {}
            for t in DEADLINES:
                counts = dict(neither=0, fixed_only=0, release_only=0, both=0)
                for a, b in pairs:
                    x, y = [covered(r["spans_ms"][key], t) for r in (a, b)]
                    counts[("neither", "fixed_only", "release_only", "both")[int(x) + 2 * int(y)]] += 1
                deadlines[str(t)] = counts
            item[key] = dict(joint=len(savings), faster=sum(s > 0 for s in savings),
                             median_saved_ms=median(savings) if savings else None,
                             deadlines=deadlines)
        summary.setdefault(mode, {})[str(wait)] = item
    return summary


def study():
    raw = (ROOT / "gmr_return.json").read_bytes()
    archive = json.loads(raw)
    model = sim.field()
    rows = []
    for mode, phase, case in product(MODES, gmr.PHASE, CASES):
        key = gmr.name("skill40", mode, phase)
        ref = archive["cases"][key][servo.PARAMS.index(CASES[case])]
        if tuple(ref[k] for k in ("mu", "offset_mm", "scale", "deg")) != CASES[case]:
            raise ValueError("reference case ordering changed")
        fixed = trial(model, case, mode, phase, False, 0, ref["fixed"])
        released = {str(wait): trial(model, case, mode, phase, True, wait, ref["release"])
                    for wait in WAITS}
        rows.append(dict(mode=mode, phase_ms=phase * STEP_MS, case=case, fixed=fixed, release=released))
    return dict(scope="Static point and waypoint windows only. No hardware or opponent.",
                mujoco=sim.mj.__version__, reference_sha256=sha256(raw).hexdigest(),
                cases=CASES, waits_ms=WAITS, deadlines_ms=DEADLINES, step_ms=STEP_MS,
                horizon_ms=HORIZON, hold_ms=HOLD, setup_ms=sim.SETUP_MS,
                rows=rows, summary=compare(rows))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    path = parser.parse_args().out
    if path.exists():
        raise FileExistsError(path)
    result = study()
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    for mode, group in result["summary"].items():
        for wait, item in group.items():
            print(mode, wait, "paired ms", {k: item[k]["median_saved_ms"]
                                           for k in ("plate", "near", "near_goal", "both")},
                  "at 900 ms", item["near_goal"]["deadlines"]["900"])
