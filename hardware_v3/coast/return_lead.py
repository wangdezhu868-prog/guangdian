"""When does the optimistic touch window close? No hardware or new commands.

Look back only for the archived two-frame full opportunities. Shadows use
the original vehicle motion up to each possible cut. The geometry labels
are retrospective, never a signal for choosing a dispatch time.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from . import return_reach as reach


c = reach.clock
require = reach.require
OUT = c.ROOT / "return_lead.json"
PRIMARY_LAG = c.READY - c.EXPOSURE
# (main frame interval, capture-to-ready lag, decision interval), ms.
# FrontProbe.offsets has an optimistic 25 ms intermediate front-only result.
# Neither that budget for a main pair nor a 50 ms paired pipeline is measured.
SCENARIOS = {
    "base": (150, PRIMARY_LAG, 150),
    "loop40": (150, PRIMARY_LAG, 40),
    "camera50": (50, PRIMARY_LAG, 150),
    "camera50_loop40": (50, PRIMARY_LAG, 40),
    "camera50_lag25": (50, 25, 150),
    "camera50_lag25_loop40": (50, 25, 40),
}


def stable_since(spans, at):
    """Start of the *current uninterrupted* dwell, once it is confirmable."""
    return next((a for a, b in spans if a + c.HOLD <= at <= b), None)


def windows(times):
    """Closed grid intervals. Never assume the reach test is monotone."""
    out = []
    for t in times:
        if not out or t != out[-1][1] + c.STEP:
            out.append([t, t])
        else:
            out[-1][1] = t
    return out


def frame_pair(t, spawn, config):
    """The latest two consecutive delivered main exposures after spawn."""
    period, lag, _ = config
    latest = c.EXPOSURE + ((t - lag - c.EXPOSURE) // period) * period
    older = latest - period
    if older < max(spawn, c.EXPOSURE):
        return None
    return [older, latest]


def dispatches(spans, spawn, resume, cutoff, config):
    """No geometry or future contact labels in the availability test.

    150 ms is measured from the start of the scene. The existing 40 ms
    return loop is instead phase locked to its first permitted command.
    """
    period, lag, loop = config
    require(period in (50, 150) and lag >= 0 and loop in (40, 150), "unsupported clock")
    first = resume if loop == 40 else 150
    for t in range(first, cutoff, loop):
        frames = frame_pair(t, spawn, config)
        start = stable_since(spans, t)
        if (frames and start is not None and start >= resume
                and start + c.HOLD <= frames[-1]):
            yield t, frames


def allowance(times, spans, spawn, interval):
    """Best lag and phase slack if the first exposure coincides with spawn.

    A negative result means even instantaneous processing with perfect phase
    cannot fit two captures. The older frame can precede return confirmation.
    """
    if not times:
        return None
    return max(t - max(spawn + interval, stable_since(spans, t) + c.HOLD) for t in times)


def clock_result(spans, spawn, resume, cutoff, config, verdicts):
    opportunities = list(dispatches(spans, spawn, resume, cutoff, config))
    times = [t for t, _ in opportunities]
    survivors = [t for t in times if verdicts[t] == "not_excluded"]
    other = [t for t in times if verdicts[t] == "other_contact_possible"]
    # Record the *first* eligible decision before considering whether geometry
    # would have let it reach. No search result is fed back to the controller.
    first, frames = opportunities[0] if opportunities else (None, None)
    return dict(first_dispatch_ms=first, first_exposures_ms=frames,
                first_ready_ms=None if frames is None else frames[-1] + config[1],
                first_verdict=verdicts.get(first), not_excluded_ms=survivors,
                other_contact_ms=other)


def sweep(row, history, ball, spans):
    """Scan 5 ms starts through the common pre-contact cutoff, not just camera ticks."""
    spawn, cutoff = row["spawn_ms"], row["cutoff_ms"]
    last = row["sampled_whole_ms"] // c.STEP
    require(spawn + (len(ball) - 1) * c.STEP == row["sampled_whole_ms"] and
            spawn < cutoff < row["sampled_whole_ms"], "mismatched free trajectory")
    verdicts = {}
    own = (history[:, 2:4] * 1000.).tolist()
    for t in range(spawn, cutoff, c.STEP):
        if stable_since(spans, t) is None:
            continue
        k = t // c.STEP
        car, velocity = (history[k, :2] * 1000.).tolist(), (history[k, 6:8] * 1000.).tolist()
        require(np.linalg.norm(velocity) < 30. and np.linalg.norm(history[k, :2] * 1000. - [640., 1000.]) < 35.,
                "decision before vehicle settled")
        shot = own[k:last + 1]
        require(all(reach.sim.inside(x * .001, y * .001) for x, y in shot),
                "original disk not retained in isolated scene")
        result = reach.inspect_path(ball[(t-spawn)//c.STEP:], shot, car, velocity)
        verdicts[t] = result["verdict"]
    require(verdicts.get(row["dispatch_ms"]) == row["verdict"], "original decision mismatch")
    return verdicts


def evaluate(row, source, history, ball):
    archived = reach.arm_data(source, row["arm"])
    spans = archived["usable_spans_ms"]
    spawn, cutoff = row["spawn_ms"], row["cutoff_ms"]
    resume = archived["resume_ms"]
    require(spawn == archived["spawn_ms"] and cutoff <= c.deadline(archived, row["due_ms"]),
            "unpaired arrival or previous impact")
    require(archived["own"]["status"] == "rested_in" and all(a >= resume for a, _ in spans),
            "own piece or return permission missing")
    # Until another body intervenes, the solo trajectory must agree at every
    # eligible sample, including all samples preceding the old dispatch.
    prefix = 0 if row["arm"] == "fixed" else reach.sim.SETUP_MS // c.STEP
    solo = reach.sw.timing(history[prefix:], prefix, resume, None)["usable_spans_ms"]
    require(all(stable_since(solo, t) == stable_since(spans, t) for t in range(spawn, cutoff, c.STEP)),
            "pre-contact readiness changed")
    verdicts = sweep(row, history, ball, spans)
    possible = [t for t, verdict in verdicts.items() if verdict == "not_excluded"]
    other = [t for t, verdict in verdicts.items() if verdict == "other_contact_possible"]
    latest = possible[-1] if possible else None
    clocks = {k: clock_result(spans, spawn, resume, cutoff, cfg, verdicts) for k, cfg in SCENARIOS.items()}
    require(clocks["base"]["first_dispatch_ms"] == row["dispatch_ms"], "camera replay mismatch")
    return dict(**{k: row[k] for k in (*c.FIELDS, "arm", "due_ms", "spawn_ms", "cutoff_ms",
                                       "sampled_whole_ms", "dispatch_ms", "extra_over_fixed")},
                resume_ms=resume, ready_windows_ms=windows(verdicts),
                not_excluded_windows_ms=windows(possible), other_contact_windows_ms=windows(other),
                latest_not_excluded_ms=latest,
                lead_vs_dispatch_ms=None if latest is None else row["dispatch_ms"] - latest,
                lead_to_due_ms=None if latest is None else row["due_ms"] - latest,
                ideal_phase_slack_ms={str(p): allowance(possible, spans, spawn, p) for p in (50, 150)},
                clocks=clocks)


def stats(values):
    x = [t for t in values if t is not None]
    return dict(n=len(x), min=min(x) if x else None, median=median(x) if x else None,
                max=max(x) if x else None)


def summarize(rows):
    clocks = {}
    for mode in SCENARIOS:
        lines = [r["clocks"][mode] for r in rows]
        clocks[mode] = dict(
            with_pair=sum(z["first_dispatch_ms"] is not None for z in lines),
            first_not_excluded=sum(z["first_verdict"] == "not_excluded" for z in lines),
            any_not_excluded=sum(bool(z["not_excluded_ms"]) for z in lines),
            other_contact_uncertain=sum(bool(z["other_contact_ms"]) for z in lines))
    ideal = {}
    for period in ("50", "150"):
        slacks = [r["ideal_phase_slack_ms"][period] for r in rows]
        ideal[period] = dict(slack_ms=stats(slacks),
                             **{f"lag_{lag}": sum(x is not None and x >= lag for x in slacks)
                                for lag in (0, 25, PRIMARY_LAG)})
    return dict(n=len(rows), with_geometric_window=sum(bool(r["not_excluded_windows_ms"]) for r in rows),
                uncertain_other=sum(bool(r["other_contact_windows_ms"]) for r in rows),
                lead_vs_dispatch_ms=stats([r["lead_vs_dispatch_ms"] for r in rows]),
                lead_to_due_ms=stats([r["lead_to_due_ms"] for r in rows]), ideal_phase=ideal,
                clocks=clocks)


def study(root=c.ROOT):
    # Rebuild the old decision at its own cut with the very same snapshots
    # that are used for the earlier times. Reject a different parent archive.
    clock = c.run(out=root / "return_clock.json", root=root)
    recorded = (root / "return_reach.json").read_bytes()
    parent = json.loads(recorded)
    raw = {key: (root / (key + ".json")).read_bytes()
           for key in ("station_wait", "station_probe", "return_clock")}
    require(parent["source_sha256"] == {k: sha256(v).hexdigest() for k, v in raw.items()},
            "changed source digest")
    wait, probe = json.loads(raw["station_wait"]), json.loads(raw["station_probe"])
    require(reach.sim.mj.__version__ == wait["mujoco"] and reach.sim.DT == c.STEP * .001
            and reach.sw.TARGET == 640 and reach.geo.HALF == 147. and reach.geo.RADIUS == 33.5,
            "reference physics changed")
    model = reach.sim.field()
    require(not np.any(model.geom_margin) and not np.any(model.dof_damping)
            and int(model.opt.integrator) == int(reach.sim.mj.mjtIntegrator.mjINT_EULER), "changed model")
    controls = {reach.key(r): r for r in probe["controls"]}
    sources = {(reach.key(r), r["due_ms"]): r for r in wait["rows"]}
    rows, old = [], []
    for sample in wait["isolated"]:
        for arm in ("fixed", "release"):
            history = reach.restore(model, sample["case"], arm, reach.arm_data(sample, arm))
            for r in clock["rows"]["0"]:
                if r["case"] != sample["case"] or not reach.full(r, arm):
                    continue
                source = sources[reach.key(r), r["due_ms"]]
                ball = reach.incoming(controls[reach.key(r)])
                z = reach.evaluate(r, source, arm, history, ball)
                z["extra_over_fixed"] = arm == "release" and not reach.full(r, "fixed")
                old.append(z)
                rows.append(evaluate(z, source, history, ball))
    require(old == parent["rows"], "return_reach rows changed")
    summaries = {"extra_over_fixed": summarize([r for r in rows if r["extra_over_fixed"]])}
    for arm in ("fixed", "release"):
        subset = [r for r in rows if r["arm"] == arm]
        require(reach.summary([r for r in old if r["arm"] == arm]) == parent["summaries"][arm]["all"],
                "parent totals disagree")
        summaries[arm] = dict(all=summarize(subset))
        for lane in ("in", "out"):
            for due in c.DUE:
                group = [r for r in subset if r["due_ms"] == due and r["lane"].startswith(lane + "_")]
                if group:
                    summaries[arm][f"{lane}_{due}"] = summarize(group)
    return dict(scope="Retrospective necessary conditions for direct plate contact. No interventions.",
                source_sha256=sha256(recorded).hexdigest(),
                assumptions=dict(
                    step_ms=c.STEP, dwell_ms=c.HOLD, first_exposure_ms=c.EXPOSURE,
                    phase="150 ms global from zero. 40 ms low-level from return permission.",
                    exposure="Two consecutive main pairs since spawn. Perfect detection, no drops.",
                    readiness="Uninterrupted permission, own disk and vehicle settled for 100 ms by latest frame.",
                    clocks={k: dict(interval_ms=p, processing_ms=l, decision_ms=d)
                            for k, (p, l, d) in SCENARIOS.items()},
                    lag="85 ms main-pair reference. 25 ms optimistic front-only budget, not measured.",
                    throughput="50 ms at 85 ms latency assumes parallel pipeline capacity.",
                    mechanics="Zero additional command delay. Instant acceleration, direction unrestricted.",
                    latest="Last 5 ms cut not excluded by return_reach. Unknown third-body effects separate.",
                    ideal_phase="Max total lag after second exposure, ignoring frame and control phase.",
                    interpretation="Neither a feasible interception nor a verified detection."),
                references=["hardware_v3/coast/return_reach.py:inspect_path",
                            "hardware_v3/coast/deflect.py:Return.follow",
                            "rival_vision/cross_probe_score.py:audit_tracker",
                            "rival_vision/front_probe.py:offsets",
                            "https://github.com/erincatto/box2d/blob/v3.1.1/src/geometry.c",
                            "https://github.com/google-deepmind/mujoco"],
                summaries=summaries, rows=rows)


def run(save=False, out=OUT):
    if save and out.exists():
        raise FileExistsError(out)
    result = study()
    if save:
        with out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    require(json.loads(out.read_bytes()) == result, "return_lead differs from recomputation")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    result = run(args.save, args.out)
    for k, s in result["summaries"].items():
        print(k, s.get("all", s), flush=True)
    for r in result["rows"]:
        if r["extra_over_fixed"]:
            print(r["lane"], r["stop_sign"], r["spawn_ms"], r["not_excluded_windows_ms"],
                  r["ideal_phase_slack_ms"], flush=True)
