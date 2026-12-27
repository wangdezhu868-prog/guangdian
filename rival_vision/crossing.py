"""Two synthetic camera-only golden replays. The stationary ego never actuates."""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from hardware_v3.stop.log import check
from . import moving_view as m, closed_loop, route_evidence as route, crossing_judge
from .scenes import scene

OWN = (450., 1000.)
TICKS = 13
ARMS = ("continue", "return")
SPEED = 650.
ACCEL = 1800.
TURN = .50


def path(arm, dx, t):
    """A shared transverse pass until TURN, followed by braking at bounded acceleration."""
    check(arm in ARMS and 320 <= dx <= 510 and 0. <= t <= TICKS*.15, "unsupported motion")
    start = TURN if arm == "return" else 1.
    span = (2 if arm == "return" else 1)*SPEED/ACCEL
    u = max(0., t-start)
    duration = min(u, span)
    y = -40.+SPEED*t-ACCEL*duration*(u-.5*duration)
    check(150. < OWN[1]+y < 1850., "out of field")
    return [OWN[0]+dx, OWN[1]+y]


def transverse_speed(arm, t):
    elapsed = max(0., t-(TURN if arm == "return" else 1.))
    return max(-SPEED if arm == "return" else 0., SPEED-ACCEL*elapsed)


class Stand(m.Motion):
    """Counterfactual requests are recorded but cannot move the fixture."""
    def __init__(self, limit):
        super().__init__(limit)
        self.xy = list(OWN)

    def advance(self, cmd, tick, n=15):
        receipt, _ = super().advance(cmd, tick, n=0)
        receipt.update(held=True, field_targets_mm_s=[[0.,0.] for _ in range(n)])
        return receipt, [self.xy.copy() for _ in range(n)]


class Rig:
    def __init__(self, dx, arm, seed=726161):
        self.dx, self.arm, self.seed = dx, arm, seed
        with TemporaryDirectory() as tmp:
            _, *self.rig = closed_loop.synthetic(Path(tmp))
        self.rear = scene(726166, target=False, pose=(310.,0.,0.))[0]

    def boundary(self, xy, t_s):
        check(tuple(xy) == OWN and path(self.arm, self.dx, t_s)[0]-xy[0] > 300., "fixture moved")

    def frames(self, xy, t_s):
        x, y = path(self.arm, self.dx, t_s)
        fx, fy, _ = self.rig[2]["front"]
        front, _ = scene(self.seed, target=True, pose=(x-xy[0]-fx, y-xy[1]-fy, 0.))
        return dict(front=front, rear=self.rear.copy())


def record(root, dx, arm, seed=726161):
    from .live_shadow import LiveShadow
    from .paired_fix import observe_stack
    world = Rig(dx, arm, seed)
    clock = [m.BEGIN]
    shadow = LiveShadow(*world.rig, root, team="red", golden=True, timed_gold=True, trace_plan=True,
                        synthetic_clock=lambda: clock[0], run_id="crossing")
    bot = shadow.car.sprint
    check(bot.opponent_source == "camera" and
          bot.onnx_single.sess.get_providers() == ["CPUExecutionProvider"], "camera-only CPU actor")
    bot.skills = m.PushSkillLibraryCPU(bot.side)
    weights = dict(actor=closed_loop.digest(root/"ppo_generalist.onnx"))
    frames = []
    with ExitStack() as scope:
        observe_stack(shadow.stack, frames, weights, scope)
        report = m.commit_trace.record(shadow.car, lambda:m.drive(shadow, world, clock, TICKS, .30, Stand))
    return dict(report, filter_events=None, frame_trace=frames, weights=weights)


def inspect(recording, dx, arm):
    check(recording["team"] == "red" and recording["end_reason"] == "horizon" and
          len(recording["rows"]) == TICKS+1, "wrong fixture")
    motion = m.inspect(recording, "push", .30, TICKS, Stand)
    timing = route.audit(recording)["calls"]
    calls = []
    anchor = None
    for row, event, q in zip(recording["rows"][1:-1], motion["calls"][1:], timing, strict=True):
        ex = row["policy_execution"]
        car, kin = route.inputs(ex, 0)
        now = event["now_ms"]
        truth = path(arm, dx, now/1000)
        steering = route.locked_route(ex, 0, car, kin, ref_xy=truth, request=event["request_m_s"])
        check(tuple(car[:2]) == OWN and event["new_fix"] == q["new_fix"] and
              q["visual_evidence"] != "no_new_pair" and not q["cached_seen"], "bad sensor state")
        actual = bool(steering and steering["local_detour"])
        ref = bool(steering and steering["reference"]["would_detour"])
        search = crossing_judge.planning(ex, truth) if ex["selected_skill"] == 8 else None
        historic = bool(not event["new_fix"] and q["local_memory_valid"] and
                        q["fix_age_ms"] is not None and q["fix_age_ms"] > 100)
        current_segment = steering and steering["phase"] == 0 and steering["target_mm"] == [750.,1000.]
        wrong_turn = bool(historic and actual and not ref and steering["request_matches_local"] and
                     q["route_status"] == "continued" and current_segment and
                     abs(truth[1]-OWN[1]) > 328.)
        if event["new_fix"]:
            anchor = row["observation"]["fix"]
        if anchor is not None:
            check(list(anchor["xy"]) == q["fix_xy_mm"] and
                  round(anchor["time_s"]*1000) == now-q["fix_age_ms"], "different camera anchor")
        future = [path(arm, dx, ms/1000) if ms <= TICKS*150 else None
                  for ms in (now, now+150, now+300)]
        fixed = crossing_judge.replay_segment(car, kin, [750.,1000.], anchor, q["fix_age_ms"], future)
        if current_segment:
            check(actual == fixed["local_detour"] and ref == fixed["blocked_now"] and
                  fixed["estimate_m_s"] == event["request_m_s"], "current and fixed segment disagree")
        prior, after = ex["plan"]["before"], ex["plan"]["after"]
        calls.append(dict(ms=now, skill=event["active_skill"], new=event["new_fix"], age=q["fix_age_ms"],
                          truth=truth, estimate=q["estimate_xy_mm"], status=q["route_status"],
                          observed=q["fix_xy_mm"], forward=event["forward"], historical=historic,
                          proposal=event["proposal"], speed_y=transverse_speed(arm, now/1000),
                          local_pad_margin_mm=abs(truth[1]-OWN[1])-328.,
                          historical_detour=wrong_turn, search=search, fixed_plus_x=fixed,
                          prior_deadline_s=prior["meta"][1], deadline_s=after["meta"][1],
                          target=None if not steering else steering["target_mm"],
                          actual=actual, reference=ref, matches=bool(steering and steering["request_matches_local"]),
                          velocity=event["request_m_s"]))
    return calls


def line(c):
    pair = lambda p:"-" if p is None else ",".join(str(round(v)) for v in p)
    return (f'{c["ms"]:4} skill={c["skill"]} {c["status"][:3]} target={pair(c["target"])} '
            f'age={c["age"]} est={pair(c["estimate"])} true={pair(c["truth"])} '
            f'detour={int(c["actual"])}/{int(c["reference"])} v={c["velocity"]}')


def scan(offsets, seed, count):
    """Cheap frontal-camera screening. Returned hypotheses need independent full-policy verification."""
    from hardware_v3.rival.tracker import RivalTracker
    from .infer import GroundDetector
    check(1 <= count <= 128, "invalid texture count")
    world = Rig(offsets[0], "continue", seed)
    lenses, planes, centers = world.rig
    context = dict(profiles={k:v["profile"] for k,v in lenses.items()}, source="synthetic")
    maps = closed_loop.calibrate.prepare(context, "front", lenses["front"])
    detector = GroundDetector(threads=1)
    tracker = RivalTracker(planes, centers=centers, min_score=detector.threshold, sigma_accel=4500.)
    for dx in offsets:
        world.dx = dx
        found = []
        for k in range(count):
            tracker.reset()
            world.seed = seed+k
            fixes = []
            for t in (.05, .20, .35, .50):
                frame = cv2.remap(world.frames(OWN,t)["front"], *maps, cv2.INTER_LINEAR)
                result = tracker.update(detector.detect(frame, "front", t), lambda _: (*OWN,0.), t+.085)
                if result is not None:
                    fixes.append((round(t*1000), *[round(z) for z in result.xy]))
            if fixes and fixes[-1][0] < 500 and fixes[-1][1] < OWN[0]+510:
                found.append((world.seed, fixes))
        print("dx",dx,"candidates",len(found),"/",count,found[:8],flush=True)


def paired(root, dx, seed):
    return dict(schema="crossing_1", source="synthetic", sent_frames=0, dx=dx, seed=seed,
                arms={arm:record(root, dx, arm, seed) for arm in ARMS})


def audit(data, *, verify_pixels=False):
    check(data["schema"] == "crossing_1" and data["source"] == "synthetic" and
          data["sent_frames"] == 0 and set(data["arms"]) == set(ARMS), "paired fixture required")
    dx, seed = data["dx"], data["seed"]
    left, right = (data["arms"][key] for key in ARMS)
    check(left["weights"] == right["weights"] and set(left["weights"]) == {"actor", "rival", "chess"},
          "different models")
    # Both branches share four exposures at 50, 200, 350 and 500 ms. Only
    # after 600 ms may the actor receive the first different sensor packets.
    shared = 4
    for key, n in (("frame_trace", 2*shared), ("rows", shared+1), ("commit_heads", shared)):
        check(left[key][:n] == right[key][:n], "different prefixes")
    check(left["frame_trace"][2*shared]["image_sha256"] != right["frame_trace"][2*shared]["image_sha256"],
          "expected camera divergence at 650 ms")
    summary = {}
    for arm, recording in data["arms"].items():
        if verify_pixels:
            crossing_judge.verify_frames(Rig(dx, arm, seed), recording, m.BEGIN, m.MS)
        calls = inspect(recording, dx, arm)
        ex = recording["rows"][shared]["policy_execution"]
        car, kin = route.inputs(ex, 0)
        # A separate assessment of the 600 ms committed segment. Later decisions
        # may actually use other waypoints. This is never sent to the actor.
        for c in calls[shared-1:]:
            test = route.locked_route(ex, 0, car, kin, ref_xy=c["truth"])
            c["original_route_risk"] = None if test is None else test["reference"]["would_detour"]
        summary[arm] = dict(
            detours_ms=[c["ms"] for c in calls if c["actual"]],
            historical_detours_ms=[c["ms"] for c in calls if c["historical_detour"]],
            stale_planner_rejections_ms=[c["ms"] for c in calls if c["historical"] and
                                         c["search"] and c["search"]["rejects_clear_alternative"]],
            committed_rejections_ms=[c["ms"] for c in calls if c["historical"] and
                                     c["search"] and c["search"]["rejects_clear_alternative"] and
                                     c["status"] == "committed" and c["skill"] == c["proposal"]],
            original_route_risk_ms=[c["ms"] for c in calls if c.get("original_route_risk")],
            fixed_328_after_ms=[c["ms"] for c in calls[shared-1:] if c["fixed_plus_x"]["within_328"]],
            fixed_294_after_ms=[c["ms"] for c in calls[shared-1:] if c["fixed_plus_x"]["within_294"]],
            unavoided_actual_route_ms=[c["ms"] for c in calls if
                                       c["reference"] and not c["actual"] and c["matches"]],
            reconfirmed_ms=next((c["ms"] for c in calls[shared:] if c["new"]), None),
            calls=calls)
    return dict(source="synthetic", sent_frames=0, dx=dx, seed=seed, weights=left["weights"],
                common_exposure_through_ms=500, common_decision_through_ms=600,
                first_changed_exposure_ms=650, arms=summary)


def write(path, obj, compact):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, allow_nan=False, indent=None if compact else 2)
        f.write("\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--scan", type=int)
    mode.add_argument("--generate", type=Path)
    mode.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify-pixels", action="store_true")
    parser.add_argument("--dx", type=int, nargs="+")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--both", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.generate or args.archive:
        src = args.generate or args.archive
        check(not args.out or (not args.out.exists() and args.out.resolve() != src.resolve()), "output exists")
        if args.generate:
            check(not src.exists() and (args.dx is None or len(args.dx) == 1), "need one new record")
            with closed_loop.models() as root:
                recording = paired(root, (args.dx or [475])[0], args.seed if args.seed is not None else 726161)
            write(src, recording, True)
        raw = src.read_bytes()
        report = dict(input_sha256=sha256(raw).hexdigest(),
                      **audit(json.loads(raw), verify_pixels=args.verify_pixels))
        if args.out:
            write(args.out, report, False)
        for arm, item in report["arms"].items():
            print(arm, {k:v for k,v in item.items() if k != "calls"})
        raise SystemExit
    args.dx = args.dx or [420,450,475,495]
    args.seed = args.seed if args.seed is not None else 726161
    if args.scan is not None:
        scan(args.dx, args.seed, args.scan)
        raise SystemExit
    with closed_loop.models() as root:
        for dx in args.dx:
            for arm in (ARMS if args.both else ARMS[:1]):
                runs = inspect(record(root, dx, arm, args.seed), dx, arm)
                print(dx, arm, *(line(c) for c in runs), sep="\n", flush=True)
