"""Red-side indoor synthetic push. No devices, ground-truth inputs or command transmission."""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path

import cv2
import numpy as np

from hardware_v3.stop.log import check
from strategy_v2.portable_runtime import _camera_coverage
from . import closed_loop, moving_view as m, near_eval, paired_fix
from .contact_view_scene import COUNT, MU, RIVAL_V, ContactMotion, ContactScene, sim
from .policy_trace import override


def generate(root, ticks=18, layout="center", *, fusion=None):
    from .live_shadow import LiveShadow
    check(type(ticks) is int and 10 <= ticks <= 27, "10 to 27 decisions required")
    cv2.setNumThreads(1)
    world = ContactScene(layout)
    clock = [m.BEGIN]
    shadow = LiveShadow(*world.rig, root, team="red", golden=True, timed_gold=True, trace_plan=True,
                        synthetic_clock=lambda: clock[0], run_id="red-contact")
    bot = shadow.car.sprint
    bot.skills = m.PushSkillLibraryCPU(bot.side)
    check(bot.opponent_source == "camera" and
          bot.onnx_single.sess.get_providers() == ["CPUExecutionProvider"], "camera-only CPU actor")
    weights = dict(actor=closed_loop.digest(root/"ppo_generalist.onnx"))
    frames, packets = [], []
    infer = shadow.stack.infer

    def observe(*args, **kwargs):
        batch = infer(*args, **kwargs)
        packet = batch[1]
        hits = [dict(x=float(p["x"]), y=float(p["y"]), team=p["team"], kind=p["kind"],
                     view=p["view"]) for p in packet["pieces"]]
        packets.append(dict(ms=round(packet["time_s"]*1000), pieces=hits,
                            regions=[np.asarray(p, float).tolist() for p in packet["visible_regions_mm"]]))
        if fusion is not None:
            fusion.observe(packets[-1], frames[-1]["pose"][:2])
        return batch

    with ExitStack() as scope:
        if fusion is not None:
            scope.enter_context(fusion.install(bot))
        paired_fix.observe_stack(shadow.stack, frames, weights, scope)
        scope.enter_context(override(shadow.stack, "infer", observe))
        record = m.commit_trace.record(shadow.car, lambda: m.drive(
            shadow, world, clock, ticks, .30, world.factory))
    record["filter_events"] = None
    # Only after the entire rollout, join references and the isolated shadow log.
    return dict(schema="contact_view_1", ticks=ticks, mu=MU, mujoco=sim.mj.__version__,
                **({"layout": layout} if layout != "center" else {}),
                weights=weights, frames=frames, packets=packets, record=record,
                reference=dict(initial_mm=world.pieces, labels=world.labels,
                               snapshots=world.motion.history, contacts=world.motion.contacts))


def centers(hits, state):
    """Use the same greedy one-to-one radius and ordering as the existing near-view benchmark."""
    truth = [dict(x=x-near_eval.POSE[0], y=y-near_eval.POSE[1]) for x, y in state["xy_mm"]]
    return near_eval.score({"pieces": hits}, truth)


def stats(errors):
    values = [e for e in errors if e is not None]
    check(all(math.isfinite(v) and v >= 0 for v in values), "nonfinite error")
    return dict(n=len(values), mean=round(float(np.mean(values)), 3) if values else None,
                p95=round(float(np.percentile(values, 95)), 3) if values else None)


def sample(packet, row, exposure, decision, labels, plate):
    """Pixel fixes use exposure truth. The actual planning state uses decision truth."""
    t = exposure["ms"]
    stamp = m.BEGIN+t*m.MS
    check(t == packet["ms"] and decision["ms"] == t+100 and
          row["tick_ns"] == stamp+100*m.MS and len(packet["pieces"]) == row["observation"]["pieces"],
          "wrong capture or decision")
    use, fix = row["policy_use"], row["observation"]["fix"]
    ex = row["policy_execution"]
    check(ex is not None and use and use["camera"] and
          use["camera"]["exposure_ns"] == dict.fromkeys(("front", "rear"), stamp)
          and (use["fix"] is None) == (fix is None), "unconsumed observation")
    pos = velocity = None
    if fix is not None:
        check(round(fix["time_s"]*1e9) == t*m.MS and use["fix"]["exposure_ns"] == stamp,
              "rival exposure mismatch")
        pos = math.dist(fix["xy"], exposure["rival_mm"])
        velocity = math.dist(fix["velocity"], RIVAL_V)
    plan = ex["plan"]
    kin = plan["opp_kin"]
    prediction = (math.dist(kin[:2], decision["rival_mm"]) if kin[0] >= 0 and kin[4] < 1.8 else None)
    covered = [_camera_coverage(dict(visible_polygon_mm=p)) for p in packet["regions"]]
    measured, extra = centers(packet["pieces"], exposure)
    active = [dict(x=tr[0], y=tr[1], team="unknown", kind="unknown")
              for tr in plan["tracks"] if tr[4] >= 0 and tr[5] >= .14]
    tracks, unmatched = centers(active, decision)
    discs = []
    for i, (p, b) in enumerate(zip(measured, tracks, strict=True)):
        xy = exposure["xy_mm"][i]
        discs.append(dict(disk=i, touched=i in plate, covered=any(fn(*xy) for fn in covered),
            movement_mm=math.dist(xy, decision["xy_mm"][i]), label=labels[i], predicted=p["pred"],
            exposure_error_mm=p["error"], planning_error_mm=b["error"]))
    return dict(exposure_ms=t, decision_ms=t+100, active_skill=ex["execute"]["active_skill"],
                forward=ex["forward"] is not None, rival_error_mm=pos, rival_v_error_mm_s=velocity,
                planning_rival_error_mm=prediction, extra_hits=extra, unmatched_slots=unmatched,
                discs=discs)


def counts(discs):
    return dict(n=len(discs), hits=stats(d["exposure_error_mm"] for d in discs),
                correct=sum(d["predicted"] == d["label"] for d in discs),
                unknown=sum("unknown" in (d["predicted"] or "") for d in discs),
                planning=stats(d["planning_error_mm"] for d in discs),
                movement_100ms_mm=stats(d["movement_mm"] for d in discs))


def summarize(rows, first_group=()):
    discs = [d for row in rows for d in row["discs"]]
    cohort = [d for d in discs if d["disk"] in first_group]
    return dict(pairs=len(rows), forwards=sum(r["forward"] for r in rows),
                rival_mm=stats(r["rival_error_mm"] for r in rows),
                rival_mm_s=stats(r["rival_v_error_mm_s"] for r in rows),
                planning_rival_mm=stats(r["planning_rival_error_mm"] for r in rows),
                longest_without_fix=m.longest(r["rival_error_mm"] is None for r in rows),
                extra_hits=sum(r["extra_hits"] for r in rows),
                unmatched_slots=sum(r["unmatched_slots"] for r in rows),
                all=counts(discs), full_disc=counts([d for d in discs if d["covered"]]),
                first_plate_group=counts(cohort),
                first_plate_covered=sum(d["covered"] for d in cohort),
                touched=counts([d for d in discs if d["touched"]]),
                touched_covered=sum(d["touched"] and d["covered"] for d in discs))


def audit(data, *, verify_pixels=False):
    """Rebuild dynamics, sampled gate, portable execution and all comparison clocks."""
    cv2.setNumThreads(1)
    ticks, record, ref = data["ticks"], data["record"], data["reference"]
    check(data["schema"] == "contact_view_1" and 10 <= ticks <= 27 and data["mu"] == MU
          and record["team"] == "red" and record["end_reason"] == "horizon"
          and len(ref["labels"]) == COUNT and set(ref["labels"]) == set(near_eval.CLASSES)
          and set(data["weights"]) == {"actor", "chess", "rival"}
          and all(len(bytes.fromhex(s)) == 32 for s in data["weights"].values()),
          "wrong contact protocol")
    if verify_pixels:
        world = ContactScene(data.get("layout", "center"))
        check(world.pieces == ref["initial_mm"] and world.labels == ref["labels"], "different fixture")
        lenses = world.rig[0]
        profiles = {k:v["profile"] for k,v in lenses.items()}
        session = dict(profiles=profiles, source="synthetic")
        maps = {k:closed_loop.calibrate.prepare(session, k, v) for k,v in lenses.items()}
        model = world.motion
        factory = world.factory
    else:
        model = ContactMotion(.30, pieces=ref["initial_mm"])
        factory = lambda limit: model
    summary = m.inspect(record, "push", .30, ticks, factory)
    check(ref["contacts"] == model.contacts and ref["snapshots"] == model.history,
          "MuJoCo trajectory does not reproduce")
    events = [c for c in model.contacts if c["plate"]]
    check(events and len(data["frames"]) == 2*(ticks-1) and
          len(data["packets"]) == ticks-1, "missing contact or incomplete pixels")
    first = events[0]["ms"]
    group = sorted(set(events[0]["plate"]))
    rows = []
    for i, packet in enumerate(data["packets"]):
        exposure, decision = model.history[2*i:2*i+2]
        t = exposure["ms"]
        image = record["moving_samples"][i]["exposure"]
        if verify_pixels:
            raw = world.draw(exposure, t/1000)
            check({k:sha256(v.tobytes()).hexdigest() for k,v in raw.items()} == image["image_sha256"],
                  "raw BGR images do not reproduce")
        frames = data["frames"][2*i:2*i+2]
        check({f["camera"] for f in frames} == {"front", "rear"} and
              all(f["elapsed_ns"] == t*m.MS and f["pose"][:2] == exposure["own_mm"]
                  for f in frames), "wrong detector clock")
        if verify_pixels:
            for f in frames:
                k = f["camera"]
                rectified = cv2.remap(raw[k], *maps[k], cv2.INTER_LINEAR)
                check(sha256(rectified.tobytes()).hexdigest() == f["image_sha256"],
                      "detector input pixels do not reproduce")
        touched = {j for c in events if c["ms"] < t for j in c["plate"]}
        rows.append(sample(packet, record["rows"][i+1], exposure, decision, ref["labels"], touched))
    before = [r for r in rows if r["decision_ms"] <= first]
    crossed = [r for r in rows if r["exposure_ms"] <= first < r["decision_ms"]]
    after = [r for r in rows if r["exposure_ms"] > first]
    check(before and after, "insufficient coverage around first collision")
    return dict(source="synthetic", sent_frames=0, weights=data["weights"], mujoco=data["mujoco"],
                decisions=ticks, new_fixes=summary["new_fixes"], first_plate_ms=first,
                first_disk_pair_ms=next((c["ms"] for c in model.contacts if c["pairs"]), None),
                touched_disks=sorted({j for c in events for j in c["plate"]}), first_plate_disks=group,
                before=summarize(before, group), straddling=summarize(crossed, group),
                after=summarize(after, group), rows=rows)


def write(path, data, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, allow_nan=False, indent=None if compact else 2)
        f.write("\n")


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", type=Path)
    mode.add_argument("--archive", type=Path)
    parser.add_argument("--ticks", type=int, default=18)
    parser.add_argument("--verify-pixels", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    src = args.generate or args.archive
    check(not args.out or (not args.out.exists() and args.out.resolve() != src.resolve()), "output exists")
    if args.generate:
        check(not src.exists(), "record already exists")
        with closed_loop.models() as root:
            recording = generate(root, args.ticks)
        write(src, recording, compact=True)
    raw = src.read_bytes()
    report = dict(input_sha256=sha256(raw).hexdigest(),
                  **audit(json.loads(raw), verify_pixels=args.verify_pixels))
    if args.out:
        write(args.out, report)
    print(json.dumps({k:v for k,v in report.items() if k != "rows"}, allow_nan=False))


if __name__ == "__main__":
    main()
