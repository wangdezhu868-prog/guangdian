"""One synthetic gold recording, two CPU policy runs. No device or transmission."""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from . import closed_loop as c
from . import reaction
from .infer import DEFAULT as RIVAL_MODEL
from strategy_v2.portable.skills import SKILL_NAMES
from strategy_v2.whole294_stream import check


def fingerprint(value):
    def plain(v):
        if isinstance(v, (np.generic, np.ndarray)):
            return v.tolist()
        raise TypeError(type(v).__name__)
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"),
                             default=plain).encode()).hexdigest()


def observe_stack(stack, frames, weights, context):
    """Attach to the two actual detectors. Never supply cached results to them."""
    chess, rival = stack.chess, stack.detector
    check(chess.runtime == rival.net.get_providers() == ["CPUExecutionProvider"],
          "CPU detectors required")
    weights.update(chess=c.digest(chess.model_path), rival=c.digest(RIVAL_MODEL/"foot.onnx"))
    view, boxes = stack._view, chess.boxes
    proposals = []

    def capture_boxes(*args, **kwargs):
        result = boxes(*args, **kwargs)
        proposals.append((len(result), fingerprint(result)))
        return result

    def capture_view(name, t, im, pose):
        image = sha256(im.tobytes()).hexdigest()
        result = view(name, t, im, pose)
        check(len(proposals) == 1 and result[:2] == (name, t), "unexpected camera pipeline")
        count, raw = proposals.pop()
        frames.append(dict(camera=name, elapsed_ns=round(t*1e9), image_sha256=image,
                           pose=list(pose), proposals=count, boxes_sha256=raw,
                           chess_sha256=fingerprint(result[2]), rival_count=len(result[3]),
                           rival_sha256=fingerprint(result[3])))
        return result

    # Break bound-method cycles on all exits. A long test session can otherwise
    # retain multiple detector sessions until Python next collects cycles.
    context.enter_context(patch.object(chess, "boxes", capture_boxes))
    context.enter_context(patch.object(stack, "_view", capture_view))


def run(folder, motion, config, root, latency_ms, *, with_fix, board=False):
    """Keep outer InputTrace intact. Intervene only at the portable sprint input."""
    check(type(with_fix) is bool and motion["source"] == "synthetic" and motion["golden"] is True
          and c.scalar(latency_ms, "fixed replay latency") > 0, "fixed synthetic gold only")
    car = c.WholePolicy(motion["team"], record_only=True, models_root=root)
    bot = car.sprint
    net = bot.onnx_single
    check(bot.opponent_source == "camera" and net.sess.get_providers() == ["CPUExecutionProvider"],
          "camera-only gold ONNX required")
    weights = dict(sprint=c.digest(root/"ppo_generalist.onnx"))
    frames, calls, forwards = [], [], []
    factory, command, step = c.camera_stack, bot.command, net.step

    def camera_stack(*args):
        maps, stack = factory(*args)
        observe_stack(stack, frames, weights, context)
        return maps, stack

    def forward(obs, mask):
        skill, switch = step(obs, mask)
        forwards.append(dict(skill=SKILL_NAMES[skill], switch=bool(switch),
                             memory_valid=bool(obs[22] > .5),
                             obs_sha256=fingerprint(obs), mask_sha256=fingerprint(mask)))
        return skill, switch

    def sprint(packet, **kw):
        check(car.golden and bot.golden and kw["opponent_vxy"] is None and "_camera_fix" not in packet,
              "unexpected velocity or tracker channel")
        offered = kw["opponent_xy"]
        shared = dict(elapsed_ns=round(kw["elapsed_s"]*1e9), own_xy=list(kw["own_xy"]),
                      new_cam=bool(kw["new_cam"]), offered_xy=None if offered is None else list(offered),
                      packet_sha256=fingerprint(packet), pieces_sha256=fingerprint(packet["pieces"]),
                      pieces=len(packet["pieces"]))
        if board:
            shared["rear_xy_mm"] = [[hit["x"], hit["y"]] for hit in packet["pieces"]
                                    if hit["view"] == "rear"]
        if not with_fix:
            kw["opponent_xy"] = None
        result = command(packet, **kw)
        check(len(forwards) <= 1, "multiple forwards in one request")
        calls.append(dict(inputs=shared, applied=bool(shared["new_cam"] and kw["opponent_xy"] is not None),
                          forward=forwards.pop() if forwards else None))
        return result

    # Process-local recording scope. Restore the original factory even on error.
    with ExitStack() as context:
        context.enter_context(patch.object(c, "camera_stack", camera_stack))
        context.enter_context(patch.object(bot, "command", sprint))
        context.enter_context(patch.object(net, "step", forward))
        report = c.replay(folder, motion, *config, car, latency_ms, timed_gold=False, trace_policy=True)
    check(not forwards and car.setting == "observe" and not car.released, "observation only")
    return dict(report=report, frames=frames, calls=calls, weights=weights)


def align(arm, with_fix):
    """Check exposure, delivery, policy and both offline gate schedules."""
    report = arm["report"]
    check(report["source"] == "synthetic" and report["golden"] and not report["timed_gold"]
          and report["assumed_latency_ms"] is not None, "fixed synthetic gold only")
    audit = reaction.audit(report)
    start = audit["start_ns"]
    samples = {(v["camera"], v["elapsed_ns"]) for v in arm["frames"]}
    expected = {(k, ns-start) for job in report["jobs"] for k, ns in job["camera_ns"].items()}
    check(expected == samples and len(samples) == len(arm["frames"]) == 2*len(report["jobs"]),
          "unmatched detector exposure")
    for job in report["jobs"]:
        check(job["ready_ns"] - job["begin_ns"] == round(report["assumed_latency_ms"]*1e6),
              "variable replay time")
    uses = [row for row in report["rows"] if row["policy_use"] is not None]
    received = {}
    for row in report["rows"]:
        if row["fix"] is not None:
            received[row["decision_ns"]] = list(row["fix"]["xy"])
    for row, call in zip(uses, arm["calls"], strict=True):
        inp, use = call["inputs"], row["policy_use"]
        recorded, seen = row["policy_execution"]["forward"], call["forward"]
        check((recorded is None) == (seen is None), "head and ONNX call disagree")
        if recorded is not None:
            check((SKILL_NAMES[recorded["skill"]], recorded["switch"], recorded["opponent_memory_valid"])
                  == (seen["skill"], seen["switch"], seen["memory_valid"]), "different model output")
        check(inp["elapsed_ns"] == row["decision_ns"]-start and
              inp["new_cam"] == (use["camera"] is not None), "wrong consumer time")
        fix = use["fix"]
        if fix is not None:
            check(inp["new_cam"] and inp["offered_xy"] == received[fix["delivered_ns"]],
                  "different tracker fix offered")
        check((inp["new_cam"] and inp["offered_xy"] is not None) == (fix is not None)
              and call["applied"] == (with_fix and fix is not None), "incorrect intervention")
        if not with_fix and call["forward"] is not None:
            check(not call["forward"]["memory_valid"], "opponent memory leaked into masked policy")
    return start, audit["used"]


def compare(a, b):
    start, offered = align(a, True)
    check((start, offered) == align(b, False), "different delivery timeline")
    for key in ("frames", "weights"):
        check(a[key] == b[key], "different "+key)
    ra, rb = a["report"], b["report"]
    for key in ("session_sha256", "assumed_latency_ms", "phase_ms", "alternate_chess",
                "team", "fixes", "dropped", "rejected", "processed"):
        check(ra[key] == rb[key], "different "+key)
    jobs = [{k:v for k,v in job.items() if k != "measured_ns"} for job in ra["jobs"]]
    check(jobs == [{k:v for k,v in job.items() if k != "measured_ns"} for job in rb["jobs"]],
          "different image scheduling")
    trace = []
    idx = 0
    first = None
    for x, y in zip(ra["rows"], rb["rows"], strict=True):
        for key in ("decision_ns", "camera_ns", "ready_ns", "pose_ns", "feedback_ns", "fix",
                    "preview_ns", "preview_pose_ns", "preview_feedback_ns", "pieces", "policy_use"):
            check(x[key] == y[key], "different "+key)
        tick = x["decision_ns"]
        use = x["policy_use"]
        c1 = c2 = None
        if use is not None:
            c1, c2 = a["calls"][idx], b["calls"][idx]
            idx += 1
            check(c1["inputs"] == c2["inputs"], "different chess, pose or incoming opponent")
            check((c1["forward"] is None) == (c2["forward"] is None), "different PPO clock")
            if first is None and c1["applied"]:
                first = tick

        def outcome(row, call):
            return dict(action=row["action"], request_m_s=row["request_m_s"], gate=row["preview_gate"],
                        reason=row["reason"], forward=call["forward"] if call else None)
        on, off = outcome(x, c1), outcome(y, c2)
        if first is None or use is None:
            check(on == off, "different outcome before input or while stopped")
        trace.append(dict(decision_ns=tick, offered=use, inputs=c1["inputs"] if c1 else None,
                          with_fix=on, without_fix=off, action_changed=on["action"] != off["action"],
                          request_changed=on["request_m_s"] != off["request_m_s"],
                          request_delta_mm_s=round(1000*math.dist(on["request_m_s"], off["request_m_s"]), 5),
                          both_preview_ok=on["gate"] == off["gate"] == "ok"))
    check(idx == len(a["calls"]) == len(b["calls"]), "unmatched policy call")
    changed = [r for r in trace if r["request_changed"]]
    fw = [r for r in trace if r["with_fix"]["forward"] is not None]
    first_change = changed[0]["decision_ns"] if changed else None
    summary = dict(decisions=len(trace), policy_calls=idx, delivered_fixes=ra["fixes"],
                   applied_with=offered, applied_without=0, forwards=len(fw),
                   forward_skill_changes=sum(r["with_fix"]["forward"]["skill"] !=
                                             r["without_fix"]["forward"]["skill"] for r in fw),
                   action_changes=sum(r["action_changed"] for r in trace), request_changes=len(changed),
                   changes_on_new_fix=sum(r["offered"]["fix"] is not None for r in changed),
                   changes_both_preview_ok=sum(r["both_preview_ok"] for r in changed),
                   max_request_delta_mm_s=max((r["request_delta_mm_s"] for r in changed), default=0.),
                   first_applied_ns=first, first_changed_ns=first_change,
                   from_first_fix_to_first_change_ms=None if first_change is None else (first_change-first)/1e6)
    return dict(scope="synthetic fixed-input replay only", transmitted=0, start_ns=start,
                session_sha256=ra["session_sha256"], weights=a["weights"],
                assumed_latency_ms=ra["assumed_latency_ms"], frames=a["frames"], jobs=jobs,
                summary=summary, rows=trace)


def board_scene(folder, setup, config):
    """A static diagnostic variant. Replace the rear fixture only, before either run."""
    from hardware_v3.rival.rig import from_homography, plane_to_pixel
    from . import near_eval
    from .near_eval import SIZE
    font = Path("C:/Windows/Fonts/simfang.ttf")
    entries, images = near_eval.render(11, near_eval.make_bank([font]))
    width, height = SIZE
    lenses, planes, centers = config
    obj = c.session.load(folder)
    profile = obj["profiles"]["rear"] = dict(obj["profiles"]["rear"], size=list(SIZE))
    # Same pinhole as near_eval.H("front"), rotated by 180 degrees about the rover.
    matrix = [[width/2/math.tan(math.radians(51)), 0., width/2],
              [0., height/2/math.tan(math.radians(33.5)), height/2], [0., 0., 1.]]
    lens = lenses["rear"] = dict(lenses["rear"], profile=profile, K=matrix, rectified_K=matrix)
    front = near_eval.example("front")
    h = plane_to_pixel("rear", width, height, centers=centers, plane_z_mm=17.)
    rear = from_homography(h, list(SIZE), front["image_points"], plane_z_mm=17.)
    check(np.allclose(rear["plane_points_mm"], -np.asarray(front["plane_points_mm"]), atol=1e-6),
          "rear projection must reverse both local axes")
    planes["rear"] = dict(rear, source="synthetic", camera="rear", profile=profile,
                          lens_spec=c.calibrate.lens_spec(lens))
    target = folder/"board"
    target.mkdir()
    for e in obj["events"]:
        if e["camera"] == "rear":
            c.session.save_image(target/e["image"], images["front"])
        else:
            copyfile(folder/e["image"], target/e["image"])
    c.session.write(target/"session.json", obj)
    pose = [1500., 1000., 0.]
    # Keep all 14 centres away from goals and the car. Never give these labels to inference.
    xy = [[pose[0]-p["x"], pose[1]-p["y"]] for p in entries]
    check(len(xy) == 14 and all(433.5 < x < pose[0]-147.-33.5 and 33.5 < y < 1966.5
                               for x, y in xy), "chess outside the diagnostic corridor")
    reference = dict(seed=11, pose=pose, font_sha256=c.digest(font), rear_size=list(SIZE),
                     expected_xy_mm=xy, original_session_sha256=setup["session_sha256"])
    motion = dict(setup, poses=[dict(p, pose=pose) for p in setup["poses"]],
                  session_sha256=c.digest(target/"session.json"))
    return target, motion, reference


def verify_board(data, reference):
    """Match centres for diagnosis only, after both policy runs have completed."""
    fresh = [r["inputs"] for r in data["rows"] if r["inputs"] and r["inputs"]["new_cam"]]
    matches = []
    for obs in fresh:
        seen = set()
        for point in obs["rear_xy_mm"]:
            d, j = min((math.dist(point, p), j) for j,p in enumerate(reference["expected_xy_mm"]))
            if d <= 25.:  # near_eval.score centre tolerance
                seen.add(j)
        matches.append(len(seen))
    check(matches and min(matches) > 0 and data["summary"]["applied_with"] > 0,
          "no paired evidence with real detector output in this synthetic scene")
    data["board"] = dict(reference, fresh_camera_calls=len(matches), matched_per_call=matches,
                         min_matched=min(matches), max_matched=max(matches))
    print("fresh chess calls", len(matches), "distinct matched centres per call", min(matches), max(matches))


def demo(root, latency_ms=75., *, board=False):
    check(c.scalar(latency_ms, "latency") > 0, "use a fixed positive replay latency")
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        setup, *config = c.synthetic(folder)
        if board:
            folder, setup, reference = board_scene(folder, setup, config)
        motion = dict(setup, golden=True)
        data = compare(*(run(folder, motion, config, root, latency_ms, with_fix=flag, board=board)
                         for flag in (True, False)))
        if board:
            verify_board(data, reference)
        return data


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path)
    p.add_argument("--board", action="store_true", help="use the synthetic rear chess strip")
    p.add_argument("--latency-ms", type=float, default=75.)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    check(not args.out.exists(), "choose a new output file")
    cv2.setNumThreads(1)
    with c.models(args.models) as root:
        data = demo(root, args.latency_ms, board=args.board)
    c.session.write(args.out, data)
    print(json.dumps(data["summary"], allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
