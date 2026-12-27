"""Locked 640 mm station. Vary the wait after separation on a shared clock."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median

import numpy as np

from . import station_probe as probe


sim, d, c = probe.sim, probe.d, probe.c
TARGET = 640
WAITS = (0, 150, 600, 1050, 1200, 1500)
TIMES = ("stable_ms", "usable_ms", "confirmed_ms")


def timing(history, prefix, resume, due):
    """Post-hoc suffixes and a first causal 100 ms confirmation, in absolute ms."""
    if (len(history) + prefix != sim.STEPS + 1 or not np.isfinite(history).all()
            or resume < prefix * c.STEP_MS or resume > c.HORIZON):
        raise ValueError("invalid shared clock")
    at_station = (np.linalg.norm(history[:, :2] * 1000 - [TARGET, 1000.], axis=1) < 35.) & (
        np.linalg.norm(history[:, 6:8], axis=1) < .03)
    inside = np.array([sim.inside(x, y) for x, y in history[:, 2:4]])
    still = (np.max(np.abs(history[:, 8:10]), axis=1) < .001) & (np.abs(history[:, 10]) < .03)
    physical = np.r_[np.zeros(prefix, dtype=bool), at_station & inside & still]
    usable = physical & (np.arange(sim.STEPS + 1) * c.STEP_MS >= resume)
    a, b = c.runs(physical), c.runs(usable)
    confirmed = next((start + c.HOLD for start, end in b if end - start >= c.HOLD), None)
    return dict(stable_ms=c.sustained(a), usable_ms=c.sustained(b), confirmed_ms=confirmed,
                ready_at_due=None if due is None else c.covered(b, due),
                physical_spans_ms=a, usable_spans_ms=b)


def run(model, case, wait, control=None, due=None):
    """Each invocation owns its MuJoCo state, skill library, plant and clock."""
    release = wait is not None
    if (release and wait not in WAITS) or ((control is None) != (due is None)):
        raise ValueError("unexpected trial")
    setup = sim.SETUP_MS if release else 0
    prefix = setup // c.STEP_MS
    spawn = None
    if control is not None:
        if (control["case"] != case or due not in probe.DUE or control["status"] != "rested_in"
                or not control["entered"] or control["final_margin_mm"] <= 0):
            raise ValueError("verified scoring path required")
        spawn = due // c.STEP_MS - control["gate_step"]
        if not prefix < spawn < sim.STEPS:
            raise ValueError("arrival is outside the simulated interval")
    mu, offset, scale, deg = c.CASES[case]
    world = sim.setup(model, 100, "center", False, release,
                      variation=(offset, scale, deg, c.servo.window(100)["nominal"]))
    drive = d.Return(release)
    drive.loop = loop = probe.st.StationLoop(TARGET)
    # StationLoop delegates the time gate to cover.WaitingReturn. Keep the
    # plant running with zero requests while the disk and vehicle still move.
    loop.wait = wait if release else 0
    hist = np.empty((sim.STEPS + 1, 14))
    contacts = {k: [] for k in d.HIT.values()}
    first_request = None
    peak = 0.
    for t in range(prefix, sim.STEPS + 1):
        if t == spawn:
            world.qpos[7:9] = 1., 1. + .001 * control["start_y_offset_mm"]
            world.qvel[7:9] = control["start_velocity_m_s"]
            sim.mj.mj_forward(model, world)
            if any(4 in pair for pair in model.geom_bodyid[world.contact.geom]):
                raise ValueError("insertion overlap")
        hist[t] = (*world.qpos[:2], *world.qpos[4:6], *world.qpos[7:9],
                   *world.qvel[:2], *world.qvel[4:10])
        if t == sim.STEPS:
            break
        target = drive.follow(world, t - prefix)
        if release and loop.resume_ms is None and (np.any(target) or np.any(drive.held)):
            raise ValueError("control active during the declared hold")
        if loop.resume_ms is not None and first_request is None and np.any(drive.held):
            first_request = t * c.STEP_MS
        peak = max(peak, float(abs(target[0]) + abs(target[1])))
        sim.apply_floor(model, world, mu)
        err = target - world.qvel[:2]
        world.qfrc_applied[:2] = model.body_mass[1] * err * min(1 / .035, 1.8 / max(np.linalg.norm(err), 1.e-8))
        sim.mj.mj_step(model, world)
        for a, b in model.geom_bodyid[world.contact.geom]:
            pair = tuple(sorted((int(a), int(b))))
            if pair in d.HIT:
                contacts[d.HIT[pair]].append(t * c.STEP_MS)
            elif pair not in ((0, 3), (1, 3)):
                raise ValueError("unplanned contact")
    if peak > .65 or loop.resume_ms is None:
        raise ValueError("invalid plant or missing permission")
    resume = setup + loop.resume_ms
    expected = setup + 40 * ((wait + 39) // 40) if release else drive.start * c.STEP_MS
    if resume != expected:
        raise ValueError("control phase mismatch")
    own = d.outcome(hist[prefix:, 2:4], hist[prefix:, 8:11], setup)
    result = dict(setup_ms=setup, wait_ms=wait, resume_ms=resume, first_request_ms=first_request,
                  own=own, car_final_mm=np.round(hist[-1, :2] * 1000., 4).tolist(),
                  **timing(hist[prefix:], prefix, resume, due))
    if spawn is None:
        if any(contacts.values()):
            raise ValueError("non-isolated reference")
        return result
    incoming = d.outcome(hist[spawn:, 4:6], hist[spawn:, 11:14], spawn * c.STEP_MS)
    hit = contacts["plate"][0] if contacts["plate"] else None
    primary = hit is not None and all(hit < t for t in contacts["piece"] + contacts["wall"])
    clean = primary and incoming["status"] == "never_in" and own["status"] == "rested_in"
    return dict(**result, spawn_ms=spawn * c.STEP_MS, hits_ms=contacts,
                hit_before_permission=primary and hit < resume,
                incoming=incoming, clean=clean, primary=primary,
                car_at_spawn_mm=np.round(hist[spawn, :2] * 1000., 4).tolist())


def check_baseline(row, replay):
    ref = row["stations"][str(TARGET)]
    if (row["spawn_ms"] != replay["spawn_ms"] or ref["return_ms"] != replay["resume_ms"]
            or any(ref[k] != replay[k] for k in ("hits_ms", "incoming", "own", "clean", "primary",
                                                "car_final_mm", "car_at_spawn_mm"))):
        raise ValueError("old 640 mm trajectory changed")


def savings(pairs):
    result = {}
    for key in TIMES:
        diffs = [a[key] - b[key] for a, b in pairs if None not in (a[key], b[key])]
        result[key] = dict(joint=len(diffs), earlier=sum(t > 0 for t in diffs),
                           tied=sum(t == 0 for t in diffs),
                           median_saved_ms=median(diffs) if diffs else None,
                           range_ms=[min(diffs), max(diffs)] if diffs else None)
    return result


def tally(group, wait):
    pairs = [(r["fixed"], r["release"][str(wait)]) for r in group]
    base = sum(a["clean"] for a, _ in pairs)
    proposed = sum(b["clean"] for _, b in pairs)
    return dict(total=len(pairs), fixed=base, release=proposed, net=proposed - base,
                gained=sum(b["clean"] and not a["clean"] for a, b in pairs),
                lost=sum(a["clean"] and not b["clean"] for a, b in pairs),
                wait_interceptions=sum(b["clean"] and b["hit_before_permission"] for _, b in pairs),
                during_wait_at_due=sum(b["resume_ms"] > r["due_ms"] for r, (_, b) in zip(group, pairs)),
                **{label: [sum(condition(p[i]) for p in pairs) for i in (0, 1)]
                   for label, condition in (
                       ("ready_at_due", lambda z: z["ready_at_due"]),
                       ("own_retained", lambda z: z["own"]["status"] == "rested_in"),
                       ("unresolved", lambda z: "unresolved" in (z["own"]["status"], z["incoming"]["status"])),
                       ("touched_entered", lambda z: z["primary"] and z["incoming"]["entered"]))},
                savings=savings(pairs))


def summarize(rows, isolated):
    report = {}
    for wait in WAITS:
        refs = [(r["fixed"], r["release"][str(wait)]) for r in isolated]
        section = dict(resume_ms=refs[0][1]["resume_ms"], isolated=savings(refs),
                       all=tally(rows, wait))
        for due, direction in product(probe.DUE, ("out", "in")):
            section[f"{direction}_{due}"] = tally(
                [r for r in rows if r["due_ms"] == due and r["lane"].startswith(direction + "_")], wait)
        report[str(wait)] = section
    return report


def study():
    raw = (c.ROOT / "station_probe.json").read_bytes()
    previous = json.loads(raw)
    if (previous["summaries"] != probe.summarize(previous["rows"]) or c.WAITS != WAITS
            or previous["due_ms"] != list(probe.DUE) or previous["stop_x_mm"] != probe.STOP
            or sim.SETUP_MS != 150 or c.HORIZON != 3000 or c.STEP_MS != 5):
        raise ValueError("changed design")
    names = ("case", "lane", "start_sign", "stop_sign")
    def key(z):
        return tuple(z[name] for name in names)
    controls = {key(z): z for z in previous["controls"]}
    references = {(key(r), r["due_ms"], r["arm"]): r for r in previous["rows"]}
    expected = set(product(c.CASES, d.LANES, probe.DELTAS, probe.DELTAS))
    if (set(controls) != expected or set(references) != set(product(expected, probe.DUE, d.ARMS))
            or len(controls) != len(previous["controls"]) or len(references) != len(previous["rows"])):
        raise ValueError("incomplete paired design")
    model = sim.field()
    isolated, rows = [], []
    for case in c.CASES:
        isolated.append(dict(case=case, fixed=run(model, case, None),
                             release={str(w): run(model, case, w) for w in WAITS}))
    for k, z in controls.items():
        for due in probe.DUE:
            fixed = run(model, z["case"], None, z, due)
            check_baseline(references[k, due, "fixed"], fixed)
            release = {str(w): run(model, z["case"], w, z, due) for w in WAITS}
            check_baseline(references[k, due, "release"], release["0"])
            if any(r["spawn_ms"] != fixed["spawn_ms"] for r in release.values()):
                raise ValueError("shifted opponent timing")
            rows.append(dict(zip(names, k), due_ms=due, fixed=fixed, release=release))
    return dict(scope="Fixed arrival clock, post-separation wait only, no hardware",
                source_sha256=sha256(raw).hexdigest(), mujoco=sim.mj.__version__, station_mm=TARGET,
                waits_ms=WAITS, summaries=summarize(rows, isolated), isolated=isolated, rows=rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    path = parser.parse_args().out
    if path.exists():
        raise FileExistsError(path)
    data = study()
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    for delay, z in data["summaries"].items():
        a = z["all"]
        print(delay, z["resume_ms"], {k: a[k] for k in (
              "fixed", "release", "gained", "lost", "wait_interceptions", "ready_at_due")},
              "saved", [a["savings"][k]["median_saved_ms"] for k in TIMES],
              "isolated", [z["isolated"][k]["median_saved_ms"] for k in TIMES])
