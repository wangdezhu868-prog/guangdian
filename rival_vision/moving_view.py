"""Contact-free, fixed-heading dual-camera feedback fixture. No vehicle or device access."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from hardware_v3.electronics import chassis_link as chassis, gmr
from hardware_v3.stop.log import actual_velocity, check
from . import commit_trace
from .commit_playback import ARMS, Gate, install
from .plan_evidence import compare_call
from .policy_trace import override
from .route_evidence import audit as audit_routes
from strategy_v2.mini_push import BLITZ, PushSkillLibraryCPU

MS = 10**6
STEP = 150*MS
BEGIN = 10**9
ORIGIN = (1500., 1000.)


class Motion:
    """Ideal odometry follows the smooth body setpoint. The heading stays zero."""
    def __init__(self, wheel_limit):
        check(.002 < wheel_limit <= .65, "wheel limit")
        self.limit = wheel_limit
        self.xy = list(ORIGIN)
        self.body = [0., 0.]

    def advance(self, cmd, tick, n=15):
        check(0 <= n <= 15, "controller sample count")
        now = tick*.15
        fb = chassis.State(False, *self.body, 0., (0,0,0), (0,0,0), 12.)
        frame, status = chassis.command_frame(cmd, now=now, cmd_time=now, feedback_time=now,
            pose_time=now, yaw_cw=0., heading_cw=0., feedback=fb,
            permit=True, stopped=False, wheel_limit=self.limit)
        wire = actual_velocity(frame)
        check(wire[2] == 0 and status in ("ok", "stationary"), "invalid synthetic request")
        initial = self.xy.copy()
        targets, positions = [], []
        for _ in range(n):
            self.body = [float(gmr.smooth(v, gmr.decode_axis(q))) for v,q in zip(self.body, wire[:2])]
            vx, vy = self.body[0]*1000., -self.body[1]*1000.
            targets.append([vx, vy])
            self.xy = [self.xy[0]+vx*gmr.TICK_S, self.xy[1]+vy*gmr.TICK_S]
            positions.append(self.xy)
        return dict(odom_mm=initial, status=status, wire_body=list(wire),
                    field_targets_mm_s=targets, end_mm=self.xy.copy()), positions


def drive(shadow, world, clock, ticks, limit, motion_factory=Motion):
    """Order is decision, held request, exposure at +50 ms, ready at +135 ms, next decision."""
    commands, samples = [], []
    tick_policy, infer = shadow.trace.tick, shadow.stack.infer
    model = motion_factory(limit)

    def capture(*args, **kwargs):
        cmd = tick_policy(*args, **kwargs)
        commands.append({k:cmd[k] for k in ("action", "vx_m_s", "vy_m_s")})
        return cmd

    def image_work(*args, **kwargs):
        batch = infer(*args, **kwargs)
        clock[0] += 75*MS
        return batch

    shadow.begin()
    reason = "horizon"
    with override(shadow.trace, "tick", capture), override(shadow.stack, "infer", image_work):
        for i in range(ticks):
            t = BEGIN+i*STEP
            clock[0] = t
            check(shadow.pose(t, *model.xy, 0.) and shadow.poll() and len(commands) == i+1,
                  "missing decision")
            cmd = commands[-1]
            motion, positions = model.advance(cmd, i)
            # Stop before an unsupported contact. No controller call ever sees
            # positions after that boundary or receives the reason for the cutoff.
            hit = None
            for j, point in enumerate(positions, 1):
                hit = world.boundary(point, (150*i+10*j)/1000)
                if hit:
                    reason = hit
                    motion["field_targets_mm_s"] = motion["field_targets_mm_s"][:j-1]
                    motion["end_mm"] = positions[j-2] if j > 1 else motion["odom_mm"]
                    if "sampled_body" in motion:
                        motion["sampled_body"] = motion["sampled_body"][:j-1]
                        motion["slots"] = [s for s in motion["slots"] if s["slot_ns"] < t+(j-1)*10*MS]
                    break
            samples.append(dict(cmd=cmd, motion=motion, exposure=None))
            if hit or i == ticks-1:
                clock[0] = t+len(motion["field_targets_mm_s"])*10*MS
                break
            sensor = t+50*MS
            xy = positions[4]
            frames = world.frames(xy, (sensor-BEGIN)/1e9)
            clock[0] = t+60*MS
            check(shadow.pose(sensor, *xy, 0.), "unavailable exposure pose")
            digests = {}
            for name in ("front", "rear"):
                image = frames[name]
                digests[name] = sha256(image.tobytes()).hexdigest()
                event = dict(camera=name, sensor_ns=sensor, received_ns=t+55*MS, copied_ns=clock[0])
                check(shadow.image(event, shadow.profiles[name], image), "missing raw image")
            check(shadow.process() and clock[0] == t+135*MS, "missing image result")
            samples[-1]["exposure"] = dict(sensor_ns=sensor, odom_mm=xy, image_sha256=digests)
    return dict(shadow.finish(), moving_samples=samples, end_reason=reason)


def run_arm(root, world, team, arm, ticks, wheel_limit, motion_factory=Motion):
    from .live_shadow import LiveShadow
    clock = [BEGIN]
    observer = LiveShadow(*world.rig, root, team=team, golden=True, timed_gold=True, trace_plan=True,
                          synthetic_clock=lambda:clock[0], run_id=f"moving-{team}-{arm}")
    bot = observer.car.sprint
    bot.skills = PushSkillLibraryCPU(bot.side)
    with install(bot, arm) as events:
        record = commit_trace.record(observer.car, lambda:drive(observer, world, clock, ticks, wheel_limit, motion_factory))
    return dict(record, filter_events=events)


def demo(root, team="white", *, ticks=22, wheel_limit=.30, conservative=False):
    from .moving_view_scene import Scene
    check(type(ticks) is int and 3 <= ticks <= 60, "3 to 60 decisions")
    world = Scene()
    reports = {arm:run_arm(root, world, team, arm, ticks, wheel_limit)
               for arm in (ARMS if conservative else ARMS[:2])}
    return dict(version=1, team=team, ticks=ticks, wheel_limit=wheel_limit,
                actor_sha256=sha256((root/"ppo_generalist.onnx").read_bytes()).hexdigest(), arms=reports)


def longest(bits):
    length = best = 0
    for bit in bits:
        length = length+1 if bit else 0
        best = max(best, length)
    return best


class _ReplayPush(PushSkillLibraryCPU):
    def execute(self, *args, **kwargs):
        velocity = super().execute(*args, **kwargs)
        self.request = [round(float(v), 5) for v in velocity]
        return velocity


def inspect(report, arm, limit, ticks, motion_factory=Motion):
    check(report["source"] == "synthetic" and report["shadow_only"] and report["golden"]
          and report["timed_gold"] and report["commit_library"] == "push"
          and report["start_ns"] == BEGIN and report["sent_frames"] == 0, "synthetic observation only")
    truth_free = audit_routes(report)
    model = motion_factory(limit)
    rows, samples = report["rows"][:-1], report["moving_samples"]
    check(1 <= len(samples) <= ticks and (report["end_reason"] != "horizon" or len(samples) == ticks),
          "incomplete motion")
    gate, epoch, calls = Gate(arm), None, []
    filters = report["filter_events"]
    check((filters is None) == (arm == "push"), "wrong controller")
    heads = report["commit_heads"]
    check(len(heads) == len(truth_free["calls"]) and (filters is None or len(filters) == len(heads)),
          "unmatched forward log")
    index = 0
    for i,(row,sample) in enumerate(zip(rows,samples,strict=True)):
        t = BEGIN+i*STEP
        check(row["tick_ns"] == t == row["done_ns"], "unexpected decision clock")
        cmd, movement = sample["cmd"], sample["motion"]
        n = len(movement["field_targets_mm_s"])
        last = i == len(rows)-1
        check(n == 15 if not last or report["end_reason"] == "horizon" else n < 15, "truncated step")
        rebuilt, positions = model.advance(cmd, i, n)
        check(rebuilt == movement and cmd["action"] == row["action"], "odometry or control mismatch")
        image = sample["exposure"]
        check((image is None) == last, "missing camera result")
        if image is not None:
            hashes = image["image_sha256"]
            check(image["sensor_ns"] == t+50*MS and image["odom_mm"] == positions[4] and
                  set(hashes) == {"front","rear"} and all(len(bytes.fromhex(v)) == 32 for v in hashes.values()),
                  "wrong exposure position")
            obs = rows[i+1]["observation"]
            check(obs and obs["exposure_ns"] == dict.fromkeys(("front","rear"), t+50*MS)
                  and obs["begin_ns"] == t+60*MS and obs["ready_ns"] == t+135*MS, "wrong image clock")
        event = dict(now_ms=i*150, odom_mm=movement["odom_mm"], request_m_s=[cmd["vx_m_s"],cmd["vy_m_s"]],
                     wire_body=movement["wire_body"], active_skill=None, proposal=None, forced=False,
                     new_fix=False, pieces=None, fix_age_ms=None, forward=False)
        ex = row["policy_execution"]
        if ex is None:
            check(row["action"] == "stop" and event["request_m_s"] == [0.,0.], "uncontrolled command")
        else:
            if ex["epoch"] != epoch:
                epoch = ex["epoch"]
                skills = _ReplayPush(int(report["team"] == "white"))
            timing = truth_free["calls"][index]
            verified = compare_call(ex, skills)
            check(skills.request == event["request_m_s"], "motion differs from executed skill")
            plan, fw, action = ex["plan"], ex["forward"], ex["execute"]
            tap = heads[index]
            check(timing["tick_ns"] == t and tap["call"] == ex["call"] and
                  tap["now_s"] == plan["now_s"] and round(plan["now_s"]*1e9) == t-BEGIN and
                  (tap["head"] is None) == (fw is None), "forward on wrong decision")
            check(all(abs(x-y) < .001 for x,y in zip(plan["car_v2"][:2], movement["odom_mm"])),
                  "policy used another position")
            if fw is not None:
                commit_trace.switch_signal(tap["head"], fw)
                mask = (skills.best_aff[:,0] > .5).astype(float)
                if not mask.any():
                    mask[8] = 1.
                check(tap["head"]["mask"] == mask.tolist(), "actor mask differs from candidate search")
            fix = row["policy_use"]["fix"]
            fix_ns = None if fix is None else fix["exposure_ns"]-BEGIN
            native = False if fw is None else fw["switch"]
            decision = gate.step(ex["call"], fw is not None, ex["selected_skill"], native,
                action["gold_blitz_feasible"], plan["before"], plan["car_v2"][:2], plan["now_s"], fix_ns)
            check((arm == "push" or filters[index] == decision) and action["switch"] is
                  (native or decision["forced"]) and action["proposed_skill"] == ex["selected_skill"],
                  "unexplained intervention")
            check(not decision["forced"] or (verified["active_skill"] == BLITZ and
                  verified["route"] == "committed"), "forced switch not committed")
            event.update(active_skill=verified["active_skill"], proposal=verified["proposed_skill"],
                         forced=decision["forced"], new_fix=fix is not None,
                         pieces=row["observation"]["pieces"], fix_age_ms=timing["fix_age_ms"],
                         forward=fw is not None)
            index += 1
        calls.append(event)
    check(index == len(heads) and report["rows"][-1]["tick_ns"] == t+n*10*MS, "wrong ending")
    flags = [c["new_fix"] for c in calls]
    return dict(end_reason=report["end_reason"], decisions=len(rows), camera_pairs=len(rows)-1,
                new_fixes=sum(flags), longest_consecutive_fixes=longest(flags),
                first_fix_ms=next((c["now_ms"] for c in calls if c["new_fix"]), None),
                forced_ms=[c["now_ms"] for c in calls if c["forced"]], calls=calls)


def compare(a, b, left, right):
    """Pair by decision time only until either branch leaves the supported domain."""
    changed = {k:[] for k in ("active_skill","request_m_s","wire_body","odom_mm","image_sha256")}
    first_force = first_target = None
    for x,y,s,t in zip(a["calls"], b["calls"], left["moving_samples"], right["moving_samples"]):
        now = x["now_ms"]
        check(now == y["now_ms"], "unpaired tick")
        if y["forced"] and first_force is None:
            first_force = now
        for key in ("active_skill","request_m_s","wire_body","odom_mm"):
            if x[key] != y[key]:
                check(first_force is not None, "output changed before intervention")
                changed[key].append(now)
        for j,(u,v) in enumerate(zip(s["motion"]["field_targets_mm_s"], t["motion"]["field_targets_mm_s"])):
            if u != v and first_target is None:
                first_target = now+j*10
        if s["exposure"] and t["exposure"]:
            same_xy = s["exposure"]["odom_mm"] == t["exposure"]["odom_mm"]
            if s["exposure"]["image_sha256"] != t["exposure"]["image_sha256"]:
                check(not same_xy and first_force is not None, "different inputs at identical pose")
                changed["image_sha256"].append(now+50)
    first_image = changed["image_sha256"][0] if changed["image_sha256"] else None
    return dict(common_decisions=min(len(a["calls"]), len(b["calls"])), first_forced_ms=first_force,
                first_smoothed_target_change_ms=first_target,
                first_integrated_position_change_ms=None if first_target is None else first_target+10,
                first_changed_pair_ready_ms=None if first_image is None else first_image+85,
                first_changed_pair_decision_ms=None if first_image is None else first_image+100,
                first_change_ms={k:v[0] if v else None for k,v in changed.items()}, changed_ms=changed)


def audit(data):
    reports = data["arms"]
    check(data["version"] == 1 and set(reports) in (set(ARMS), set(ARMS[:2])) and
          all(r["team"] == data["team"] for r in reports.values()), "wrong comparison arms")
    arms = {name:inspect(report, name, data["wheel_limit"], data["ticks"])
            for name,report in reports.items()}
    comparison = {name:compare(arms["push"], arms[name], reports["push"], reports[name])
                  for name in arms if name != "push"}
    return dict(team=data["team"], source="synthetic", sent_frames=0, wheel_limit=data["wheel_limit"],
                actor_sha256=data["actor_sha256"], arms=arms, comparison=comparison)


def main():
    p = ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--demo", choices=("red","white"))
    action.add_argument("--archive", type=Path)
    p.add_argument("--ticks", type=int, default=22)
    p.add_argument("--wheel-limit", type=float, default=.30)
    p.add_argument("--conservative", action="store_true")
    p.add_argument("--models", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a new file")
    if args.archive:
        raw = args.archive.read_bytes()
        out = dict(input_sha256=sha256(raw).hexdigest(), **audit(json.loads(raw.decode("utf8"))))
        result = out
    else:
        import cv2
        from .closed_loop import models
        cv2.setNumThreads(1)
        with models(args.models) as root:
            out = demo(root, args.demo, ticks=args.ticks, wheel_limit=args.wheel_limit,
                       conservative=args.conservative)
        result = audit(out)
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(out, f, allow_nan=False, indent=2)
        f.write("\n")
    print({k:{m:n for m,n in v.items() if m != "calls"} for k,v in result["arms"].items()})
    print(result["comparison"])


if __name__ == "__main__":
    main()
