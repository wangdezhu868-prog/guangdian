"""Causal, offline plate-contact prediction from dual-camera fixes and two odometry stamps."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from hardware_v3.coast import short_play as sim
from hardware_v3.contact_fit.width import MU
from hardware_v3.stop.log import check
from strategy_v2.portable_runtime import _camera_coverage

ROOT = Path(__file__).resolve().parent / "results" / "consumption"
RADIUS = 33.5


def inputs(packets, samples, ticks_ns):
    """Project the replay onto available sensor signals. Never expose the future step."""
    check(len(samples) == len(ticks_ns) == len(packets)+1 and len(packets), "incomplete samples")
    for i, packet in enumerate(packets):
        a = samples[i]["exposure"]
        b = samples[i+1]["motion"]
        t = packet["ms"]
        check(a["sensor_ns"] == ticks_ns[0]+t*1_000_000 and
              ticks_ns[i+1] == a["sensor_ns"]+100_000_000, "unpaired odometry")
        yield dict(ms=t, pieces=packet["pieces"], regions=packet["regions"],
                   start=a["odom_mm"], end=b["odom_mm"], decision=t+100)


def points(items):
    xy = np.asarray([[h["x"], h["y"]] for h in items], dtype=float).reshape(-1, 2)
    check(np.isfinite(xy).all(), "invalid measurement")
    return xy


def pack(xy, hits):
    return [dict(x=float(x), y=float(y), team=h["team"], kind=h["kind"])
            for (x, y), h in zip(xy, hits, strict=True)]


def assign(pred, hits):
    """Minimize planar distance, allowing a private dummy for every predicted disk."""
    n = len(pred)
    costs = np.linalg.norm(pred[:, None, :]-hits[None, :, :], axis=-1)
    fallback = np.full((n, n), RADIUS)
    # No identity, class or simulator metadata is used in association.
    r, c = linear_sum_assignment(np.column_stack((costs, fallback)))
    observed = c < len(hits)
    return r[observed], c[observed]


class PushMemory:
    """One isolated push, fixed cohort initialized by the first real detection list."""
    def __init__(self, mode="full", mu=MU, scale=1.):
        check(mode in {"free", "all", "full"} and np.isfinite([mu, scale]).all()
              and mu >= 0 and scale > 0, "bad predictor")
        self.mode = mode
        self.mu = mu
        self.scale = scale
        self.model = sim.field()
        self.data = sim.mj.MjData(self.model)
        self.time = None

    def initialize(self, ms, origin, hits):
        n = len(hits)
        check(0 <= n <= 32, "bad cohort size")
        self.origin = origin.copy()
        self.labels = pack(points(hits), hits)
        d = self.data
        d.qpos[:4] = (*(.001*origin), 4., 2.6)
        disks = d.qpos[4:].reshape(32, 3)
        self.xy = disks[:n, :2]
        self.xy[:] = points(hits)/1000
        disks[n:, 0] = 5. + np.arange(32-n)*.1
        disks[n:, 1] = 1.
        sim.mj.mj_forward(self.model, d)
        self.time = ms

    def propagate(self, ms, odom):
        # Reconstruct each already elapsed leg using its two *known* endpoints.
        n = (ms-self.time)//5
        check(0 < n <= 30 and self.time+5*n == ms, "missing or out-of-order odometry")
        d = self.data
        a = d.qpos[:2].copy()
        b = .001*(self.origin + self.scale*(odom-self.origin))
        v = (b-a)/(sim.DT*n)
        for k in range(n):
            d.qpos[:2] = a+v*(sim.DT*k)
            d.qvel[:2] = v
            sim.apply_floor(self.model, d, self.mu)
            sim.mj.mj_step(self.model, d)
        d.qpos[:2] = b
        self.time = ms
        check(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all(), "unstable forecast")

    def update(self, row):
        t, u = row["ms"], row["decision"]
        check(type(t) is int and type(u) is int and u == t+100, "wrong latency")
        odo = np.asarray([row["start"], row["end"]], dtype=float)
        check(odo.shape == (2, 2) and np.isfinite(odo).all(), "bad odometry")
        hits = row["pieces"]
        corrections = 0
        if self.time is None:
            self.initialize(t, odo[0], hits)
            self.prior_mm = self.xy.copy()*1000
        else:
            self.propagate(t, odo[0])
            self.prior_mm = self.xy.copy()*1000
            if self.mode != "free":
                obs = points(hits)
                if self.mode == "full":
                    fields = [_camera_coverage(dict(visible_polygon_mm=p)) for p in row["regions"]]
                    obs = obs[[any(f(*q) for f in fields) for q in obs]]
                r, c = assign(self.xy*1000, obs)
                self.xy[r] = obs[c]*.001
                corrections = len(c)
        self.propagate(u, odo[1])
        return pack(self.xy*1000, self.labels), corrections


TRIALS = {
    "free": dict(mode="free"),
    "all": dict(mode="all"),
    "full": dict(mode="full"),
    "low_mu": dict(mu=.75*MU),
    "high_mu": dict(mu=1.25*MU),
    "under": dict(scale=.95),
    "over": dict(scale=1.05),
}


def forecast(stream):
    memory = {k:PushMemory(**config) for k, config in TRIALS.items()}
    for row in stream:
        hits = row["pieces"]
        shift = np.asarray(row["end"])-row["start"]
        positions = {"hold":pack(points(hits), hits), "translate":pack(points(hits)+shift, hits)}
        corrections = {}
        for key, predictor in memory.items():
            positions[key], corrections[key] = predictor.update(row)
        yield dict(ms=row["decision"], positions=positions, corrections=corrections)


def stock(row):
    return [dict(x=r[0], y=r[1], team="unknown", kind="unknown")
            for r in row["policy_execution"]["plan"]["tracks"] if r[4] >= 0 and r[5] >= .14]


def replay(data):
    rec = data["record"]
    check(rec["rows"][-1]["policy_execution"] is None, "expected terminal row")
    live = rec["rows"][:-1]
    stream = inputs(data["packets"], rec["moving_samples"], [r["tick_ns"] for r in live])
    frames = list(forecast(stream))
    for row, frame in zip(live[1:], frames, strict=True):
        frame["positions"]["stock"] = stock(row)
    return frames


def measure(data, frames):
    """Scoring only. Match to truth at *decision time*, including straddling frames."""
    from . import contact_view as cv
    audit = cv.audit(data)
    ref = data["reference"]
    group = set(audit["first_plate_disks"])
    first = audit["first_plate_ms"]
    out = {}
    for name in frames[0]["positions"]:
        table = {phase:{key:dict(n=0, hits=0, correct=0, errors=[]) for key in
                        ("all","covered","first")} for phase in ("before","straddling","after")}
        for section in table.values():
            section["all"]["extra"] = 0
        for i, (frame, annotation) in enumerate(zip(frames, audit["rows"], strict=True)):
            target = ref["snapshots"][2*i+1]
            check(target["ms"] == frame["ms"] == annotation["decision_ms"], "wrong clock")
            pos = frame["positions"][name]
            matches, extra = cv.centers(pos, target)
            phase = ("after" if annotation["exposure_ms"] > first else
                     "before" if target["ms"] <= first else "straddling")
            for key, choose in (("all", lambda d:True), ("covered", lambda d:d["covered"]),
                                ("first", lambda d:d["disk"] in group)):
                z = table[phase][key]
                if key == "all":
                    z["extra"] += extra
                for det, disk in zip(matches, annotation["discs"], strict=True):
                    if choose(disk):
                        z["n"] += 1
                        if det["error"] is not None:
                            z["hits"] += 1
                            if name != "stock":
                                z["correct"] += int(det["pred"] == disk["label"])
                            z["errors"].append(det["error"])
        for section in table.values():
            for counts in section.values():
                if name == "stock":
                    counts["correct"] = None  # the existing belief stores value, not species
                counts["matched_mm"] = cv.stats(counts.pop("errors"))
        out[name] = table
    for phase in ("before", "straddling", "after"):
        for key, base in (("all","all"), ("covered","full_disc"), ("first","first_plate_group")):
            check(out["stock"][phase][key]["matched_mm"] == audit[phase][base]["planning"],
                  "baseline mismatch")
        check(out["stock"][phase]["all"]["extra"] == audit[phase]["unmatched_slots"],
              "baseline extras mismatch")
    return out


def evaluate(raw):
    data = json.loads(raw)
    frames = replay(data)
    return dict(schema="push_memory_1", source="synthetic", sent_frames=0,
                input_sha256=sha256(raw).hexdigest(), trials=TRIALS, mu=MU,
                scores=measure(data, frames), frames=frames)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=ROOT/"contact_red.json")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--check", type=Path)
    args = cli.parse_args()
    report = evaluate(args.input.read_bytes())
    if args.out:
        from .contact_view import write
        write(args.out, report, compact=True)
    if args.check:
        check(json.loads(args.check.read_bytes()) == report, "changed archive")
    for arm, score in report["scores"].items():
        z = score["after"]
        print(arm, score["before"]["all"]["hits"], score["straddling"]["all"]["hits"],
              *(z[k]["hits"] for k in ("all","covered","first")),
              z["all"]["correct"], z["all"]["extra"], z["all"]["matched_mm"]["p95"])
