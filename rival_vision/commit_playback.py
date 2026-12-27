"""Offline comparison of the original push policy, mode-3 twice, and two fresh fixes."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from hardware_v3.stop.log import check
from strategy_v2.mini_push import BLITZ, PushSkillLibraryCPU
from strategy_v2.portable.skills import WAYPOINTS
from . import commit_trace
from .plan_evidence import compare_call
from .plan_trace import state
from .policy_trace import override
from .route_evidence import audit as audit_routes

ARMS = ("push", "twice", "two_fixes")


class Gate:
    """CPU mirror of mini_commit_kernel.gate, mode 3, on successful head calls."""
    def __init__(self, arm):
        check(arm in ARMS, "unknown interruption arm")
        self.arm = arm
        self.previous = None
        self.clear()

    def clear(self):
        self.count = 0
        self.fix = self.route = None

    def step(self, call, forward, proposal, native, feasible, before, car, now, fix_ns):
        if call == 0:
            self.clear()
        else:
            check(self.previous is not None and call == self.previous+1, "missing decision")
        self.previous = call
        check(forward or not native, "unexpected switch on reuse")
        skill, phase, push = before["skill"], before["phase"], before["push_phase"]
        birth, deadline = before["meta"][:2]
        at, x, y = before["stall"]
        stalled = now-at > 1.35 and math.hypot(car[0]-x, car[1]-y) < 35.
        alive = skill >= 0 and phase < WAYPOINTS and now < deadline and not stalled
        pushing = phase >= push and push < 5
        key = (skill, birth)
        if not alive or key != self.route:
            self.clear()
        # Reuse never confirms a second proposal or a second fix. A real
        # intervening forward that does not qualify ends the streak.
        denied = forward and proposal == BLITZ and feasible and alive and not native and skill != BLITZ
        fresh_pair = False
        if denied:
            self.count += 1
            fresh_pair = self.fix is not None and fix_ns is not None and fix_ns > self.fix
            self.route, self.fix = key, fix_ns
        elif forward:
            self.clear()
        eligible = denied and self.count >= 2 and not pushing
        forced = eligible and (self.arm == "twice" or (self.arm == "two_fixes" and fresh_pair))
        return dict(call=call, forward=forward, proposal=proposal, native=native, fix_ns=fix_ns,
                    alive=alive, pushing=pushing, denied=denied, count=self.count,
                    two_fixes=fresh_pair, eligible=eligible, forced=forced)


@contextmanager
def install(bot, arm, *, intervention=None):
    """One scoped filter. The native arm has no interception or registration."""
    check(type(bot.skills) is PushSkillLibraryCPU and bot.action_filter is None and
          bot.onnx_single is not None, "unmodified push actor required")
    if arm == "push":
        check(intervention is None, "native arm cannot take an intervention")
        yield None
        return
    gate = Gate(arm)
    events = []
    head = bot.onnx_single
    select = head.step
    pending = None

    def forward(obs, mask):
        nonlocal pending
        result = select(obs, mask)
        check(pending is None, "two head calls in one decision")
        pending = (int(bot.tick_count), int(result[0]), bool(result[1]))
        return result

    def apply(car, summary, post, kin, now, chosen, switch):
        nonlocal pending
        call = int(bot.tick_count)
        real = pending is not None
        check(not real or pending == (call, int(chosen), bool(switch)), "unmatched actor result")
        pending = None
        # GoldClock exposes the consumed fix during the synchronous command.
        # Use the original exposure, not a positive memory bit or the decision clock.
        fix = bot.opp_model.fresh
        check(bool(car[6] > .5) == (fix is not None) and (fix is None or bot.new_cam),
              "timed gold fixes required")
        fix_ns = None if fix is None else round(fix.time_s*1e9)
        event = gate.step(call, real, int(chosen), bool(switch), bool(bot.skills.best_aff[BLITZ,0] > .5),
                          state(bot.skills), car[:2].tolist(), now, fix_ns)
        if intervention is not None:
            event = intervention(event, bot.skills, car, now)
            check(not event["forced"] or event["denied"] and not event["pushing"],
                  "unprotected override")
        events.append(event)
        return chosen, bool(switch) or event["forced"]

    with override(head, "step", forward), override(bot, "action_filter", apply):
        yield events
        check(pending is None, "forward never reached the action filter")


def run(root, folder, motion, rig, lag_ms=75., *, alternate=False, phase_ms=0.):
    """Replay identical saved input in three independent record-only controllers."""
    from . import closed_loop as loop
    check(motion["golden"] is True and lag_ms is not None, "fixed-clock golden recording required")
    reports = {}
    for arm in ARMS:
        car = loop.WholePolicy(motion["team"], record_only=True, models_root=root)
        bot = car.sprint
        bot.skills = PushSkillLibraryCPU(bot.side)
        with install(bot, arm) as events:
            report = commit_trace.record(car, lambda:loop.replay(
                folder, motion, *rig, car, lag_ms, alternate=alternate, phase_ms=phase_ms,
                trace_plan=True, timed_gold=True))
        check(bot.action_filter is None and not car.released, "filter escaped playback")
        reports[arm] = dict(report, filter_events=events)
    return dict(playback_version=1, actor_sha256=loop.digest(root/"ppo_generalist.onnx"), arms=reports)


def demo(root, team):
    from . import closed_loop as loop
    from .paired_fix import board_scene
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        setup, *rig = loop.synthetic(folder)
        folder, setup, _ = board_scene(folder, setup, rig)
        return run(root, folder, dict(setup, team=team, golden=True), rig)


def inspect(arm, report):
    """Recompute the filter from raw head calls and receipts. Never trust its own counter."""
    check(report.get("offline_only") and report.get("timed_gold") and report["golden"]
          and report.get("plan_trace_version") == report.get("commit_trace_version") == 1
          and report["commit_library"] == "push" and report["assumed_latency_ms"] is not None
          and report["sent_frames"] == 0, "fixed-clock, no-transmission push record required")
    evidence = audit_routes(report)
    start = report["heartbeat"]["trace"][0]["slot_ns"]
    samples = report["filter_events"]
    check((samples is None) == (arm == "push"), "wrong filter installation")
    if arm == "push":
        samples = [None]*len(evidence["calls"])
    gate, epoch, result = Gate(arm), None, []
    rows = (row for row in report["rows"] if row["policy_use"] is not None)
    for row, timing, sample, tap in zip(rows, evidence["calls"], samples, report["commit_heads"], strict=True):
        ex = row["policy_execution"]
        plan, action, fw = ex["plan"], ex["execute"], ex["forward"]
        if epoch != ex["epoch"]:
            epoch = ex["epoch"]
            skills = PushSkillLibraryCPU(int(report["team"] == "white"))
        tick = row["decision_ns"]
        verified = compare_call(ex, skills)
        check(round(plan["now_s"]*1e9) == tick-start and tap["call"] == ex["call"] and
              tap["now_s"] == plan["now_s"] and (fw is None) == (tap["head"] is None),
              "wrong ONNX sample")
        check(action["proposed_skill"] == ex["selected_skill"] and
              (fw is not None or ex["reused_selection"]), "unexplained proposal")
        native, logit = False, None
        if fw is not None:
            native = fw["switch"]
            logit = commit_trace.switch_signal(tap["head"], fw)["logit"]
            mask = (skills.best_aff[:,0] > .5).astype(float)
            if not mask.any():
                mask[8] = 1.
            check(tap["head"]["mask"] == mask.tolist(), "changed mask")
        use = row["policy_use"]
        fix_ns = None
        if use["fix"] is not None:
            check(timing["visual_evidence"] == "confirmed", "not a new same-pair fix")
            fix_ns = use["fix"]["exposure_ns"]-start
        event = gate.step(ex["call"], fw is not None, ex["selected_skill"], native,
                          action["gold_blitz_feasible"], plan["before"], plan["car_v2"][:2],
                          plan["now_s"], fix_ns)
        check((arm == "push" or event == sample) and action["switch"] is (native or event["forced"]),
              "filter did not match the recorded forward")
        outcome = commit_trace.explain(ex)
        if event["forced"]:
            check(outcome["committed"] and outcome["active_skill"] == BLITZ and
                  abs(plan["after"]["meta"][0]-plan["now_s"]) < .0001, "missing forced commit")
        if timing["segment"] is not None:
            check(timing["segment"]["request_matches_local"], "unexpected outer velocity override")
        result.append(dict(tick_ns=tick, epoch=epoch, now_s=verified["now_s"], **event,
            switch_logit=logit, prior_skill=outcome["prior_skill"], prior_phase=outcome["prior_phase"],
            committed=outcome["committed"], active_skill=outcome["active_skill"], phase=verified["phase"],
            request_m_s=row["request_m_s"], preview_frame_hex=row["preview_frame_hex"],
            preview_gate=row["preview_gate"], visual_evidence=timing["visual_evidence"]))
    return result


def compare(base, trial, a, b):
    for key in ("source", "team", "session_sha256", "phase_ms", "assumed_latency_ms",
                "alternate_chess", "decisions", "policy_usage"):
        check(base[key] == trial[key], "different playback "+key)
    for x, y in zip(base["rows"], trial["rows"], strict=True):
        check(all(x[k] == y[k] for k in ("decision_ns", "preview_ns", "pose_ns", "camera_ns",
                 "ready_ns", "pieces", "feedback_ns", "policy_use", "fix", "gold_clock")),
              "different sensor stream")
        if x["policy_use"] is None:
            check(x["request_m_s"] == y["request_m_s"] and x["preview_frame_hex"] == y["preview_frame_hex"],
                  "different stopped output")
            continue
        p, q = x["policy_execution"], y["policy_execution"]
        check(p["epoch"] == q["epoch"] and p["call"] == q["call"] and
              all(p["plan"][k] == q["plan"][k] for k in
                  ("car_v2", "tracks", "opp_kin", "summary", "now_s", "evaluated")),
              "different opponent or chess evidence")
    first = None
    changes = {"active_skill":[], "request_m_s":[], "preview_frame_hex":[]}
    for x, y, u, v in zip(a, b, base["commit_heads"], trial["commit_heads"], strict=True):
        if first is None:
            check(u == v, "actor diverged before the first intervention")
            if y["forced"]:
                first = y["now_s"]
        for k in changes:
            if x[k] != y[k]:
                check(first is not None, "output changed without intervention")
                changes[k].append(y["now_s"])
    return dict(first_forced_s=first, forced_s=[r["now_s"] for r in b if r["forced"]],
                changed_calls={k:len(v) for k,v in changes.items()}, changed_at_s=changes)


def audit(data):
    check(data["playback_version"] == 1 and set(data["arms"]) == set(ARMS), "missing comparison arm")
    reports = data["arms"]
    calls = {arm:inspect(arm, reports[arm]) for arm in ARMS}
    baseline = reports["push"]
    comparison = {arm:compare(baseline, reports[arm], calls["push"], calls[arm]) for arm in ARMS[1:]}
    return dict(team=baseline["team"], source=baseline["source"], session_sha256=baseline["session_sha256"],
                actor_sha256=data["actor_sha256"], sent_frames=0, comparison=comparison, calls=calls)


def main():
    p = ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", choices=("red", "white"))
    mode.add_argument("--archive", type=Path, help="verify saved arms without inference")
    mode.add_argument("--recording", type=Path, help="saved dual-camera session folder")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", type=Path)
    for key in ("motion", "lenses", "planes", "centers"):
        p.add_argument("--"+key, type=Path)
    p.add_argument("--latency-ms", type=float)
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a new file")
    options = (args.motion, args.lenses, args.planes, args.centers, args.latency_ms)
    if bool(args.recording) != all(x is not None for x in options) or (
            args.recording is None and any(x is not None for x in options)):
        p.error("only --recording takes motion, lenses, planes, centers and latency-ms, all required")
    if args.archive:
        raw = args.archive.read_bytes()
        summary = audit(json.loads(raw.decode("utf-8-sig")))
        result = dict(input_sha256=sha256(raw).hexdigest(), **summary)
    else:
        import cv2
        from . import closed_loop as loop
        cv2.setNumThreads(1)
        with loop.models(args.models) as root:
            if args.demo:
                result = demo(root, args.demo)
            else:
                rig = [{k:loop.read(d/(k+".json")) for k in loop.VIEWS}
                       for d in (args.lenses, args.planes)]
                result = run(root, args.recording, loop.read(args.motion),
                             (*rig, loop.read(args.centers)), args.latency_ms)
        summary = audit(result)
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(summary["team"], summary["comparison"])


if __name__ == "__main__":
    main()
