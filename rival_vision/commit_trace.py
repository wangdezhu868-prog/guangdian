"""Record the golden ONNX termination output, then audit actual route commitments offline."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hardware_v3.stop.log import check
from strategy_v2.mini_push import PushSkillLibraryCPU
from strategy_v2.portable.skills import N_SKILLS, WAYPOINTS, SkillLibraryCPU
from .plan_evidence import BLITZ, compare_call
from .policy_trace import override
from .route_evidence import audit as audit_routes, vector

LIBRARIES = {"stock":SkillLibraryCPU, "push":PushSkillLibraryCPU}


class _Tap:
    """Single robot, one decision thread. Retain only copied output numbers."""
    def __init__(self, bot):
        self.bot = bot
        self.command = bot.command
        self.step = bot.onnx_single.step
        self.session = bot.onnx_single.sess
        self.calls = []
        self.current = None

    def begin(self, *args, **kwargs):
        check(self.current is None, "nested decision")
        self.current = dict(call=int(self.bot.tick_count), now_s=float(kwargs["elapsed_s"]), head=None)
        try:
            output = self.command(*args, **kwargs)
            self.calls.append(self.current)
            return output
        finally:
            self.current = None

    def run(self, *args, **kwargs):
        result = self.session.run(*args, **kwargs)
        check(self.current is not None and self.current["head"] is None and len(result) == 4 and
              result[0].shape == (1, N_SKILLS) and result[1].shape == (1, 1), "unexpected ONNX output")
        self.current["head"] = dict(skill_logits=result[0][0].tolist(), switch_logit=float(result[1][0, 0]))
        return result

    def select(self, obs, mask):
        result = self.step(obs, mask)
        self.current["head"]["mask"] = mask.tolist()
        return result


def record(car, invoke):
    """Wrap an existing observation-only replay or LiveShadow before its first call."""
    check(car.setting == "observe" and not car.released, "record-only policy required")
    bot = car.sprint
    head = bot.onnx_single
    library = next((name for name, cls in LIBRARIES.items() if type(bot.skills) is cls), None)
    check(library and head is not None, "unsupported skill library or actor")
    tap = _Tap(bot)
    with override(bot, "command", tap.begin), override(head, "step", tap.select), override(head, "sess", tap):
        report = invoke()
    check(not car.released and report["sent_frames"] == 0 and report["golden"] and
          report.get("plan_trace_version") == 1, "use a golden observation run with trace_plan=True")
    return dict(report, commit_trace_version=1, commit_library=library, commit_heads=tap.calls)


def switch_signal(raw, action):
    """Rebuild the deterministic head decision from raw outputs and the actual input mask."""
    logits = vector(raw["skill_logits"], N_SKILLS)
    mask = vector(raw["mask"], N_SKILLS)
    check(all(x in (0., 1.) for x in mask) and any(mask), "invalid ONNX skill mask")
    t = raw["switch_logit"]
    check(type(t) in (int, float) and math.isfinite(t), "invalid termination logit")
    selected = int(np.argmax(np.where(np.asarray(mask) > .5, logits, -1.e9)))
    check(action["skill"] == selected and action["switch"] is (t > 0.), "head selection mismatch")
    z = math.exp(-abs(t))
    return dict(logit=t, probability=1./(1.+z) if t >= 0. else z/(1.+z))


def explain(ex):
    """Mirror the predicates of portable.skills.execute and verify the observed commit."""
    plan, execution = ex["plan"], ex["execute"]
    prior, now = plan["before"], plan["now_s"]
    cur = prior["skill"]
    reasons = []
    if cur < 0:
        reasons.append("idle")
    else:
        if prior["phase"] >= WAYPOINTS:
            reasons.append("completed")
        if now >= prior["meta"][1]:
            reasons.append("expired")
        start, x, y = prior["stall"]
        if now-start > 1.35 and math.dist(plan["car_v2"][:2], (x,y)) < 35.:
            reasons.append("stalled")
    if execution["switch"]:
        reasons.append("switch")
    viable = plan["chosen"] is not None
    committed = execution["route"] == "committed"
    check(committed == (bool(reasons) and viable), "commit reasons and route disagree")
    if committed:
        outcome = ("started" if cur < 0 else "recommitted" if cur == execution["active_skill"]
                   else "changed_skill")
    elif reasons:
        outcome = "candidate_unavailable"
    else:
        outcome = "kept_running_route"
    return dict(prior_skill=cur, prior_phase=prior["phase"] if cur >= 0 else None,
                prior_push_phase=prior["push_phase"] if cur >= 0 else None,
                approaching_push=cur >= 0 and prior["phase"] < prior["push_phase"] < 5,
                prior_deadline_s=prior["meta"][1] if cur >= 0 else None,
                proposed_feasible=viable, executor_switch=execution["switch"], triggers=reasons,
                committed=committed, outcome=outcome, active_skill=execution["active_skill"])


class Sequence:
    """Count distinct invocations of the recurrent head, including invocations on memory."""
    def __init__(self):
        self.epoch = self.origin = self.camera = self.previous_camera = None
        self.streak = 0

    def step(self, ex, tick, use, tap=None):
        if self.epoch != ex["epoch"]:
            self.__init__()
            self.epoch = ex["epoch"]
        camera = use["camera"]
        if camera is not None:
            self.camera = camera["exposure_ns"]
        fw = ex["forward"]
        proposal = ex["execute"]["proposed_skill"]
        check(proposal == ex["selected_skill"] and
              ex["execute"]["switch"] is (fw["switch"] if fw is not None else False),
              "unexpected arbitration in golden actor")
        signal = None
        if tap is not None:
            check(tap["call"] == ex["call"] and tap["now_s"] == ex["plan"]["now_s"] and
                  (tap["head"] is None) == (fw is None), "raw head attached to wrong call")
            if fw is not None:
                signal = switch_signal(tap["head"], fw)
        previous = self.origin
        distinct = False
        if fw is not None:
            check(fw["skill"] == proposal, "different skill selection")
            self.streak = self.streak+1 if proposal == BLITZ else 0
            distinct = (self.previous_camera is not None and self.camera is not None
                        and self.previous_camera != self.camera)
            self.previous_camera, self.origin = self.camera, tick
        else:
            check(ex["reused_selection"] and self.origin is not None, "reuse without a forward")
        pair = fw is not None and self.streak >= 2
        return dict(proposal=proposal, forward=fw is not None, forward_origin_ns=self.origin,
                    previous_forward_ns=previous if fw is not None else None,
                    head_switch=None if fw is None else fw["switch"], switch_signal=signal,
                    new_camera=camera is not None, latest_exposure_ns=self.camera,
                    consecutive_blitz_forwards=self.streak, blitz_pair=pair,
                    first_pair_in_run=pair and self.streak == 2,
                    pair_distinct_exposures=pair and distinct)


def audit(report):
    """A bare --trace-plan archive can prove decisions, but never the missing logit."""
    check(report.get("golden") is True and report.get("plan_trace_version") == 1,
          "need a complete golden --trace-plan record")
    evidence = audit_routes(report)
    instrumented = "commit_trace_version" in report
    if instrumented:
        check(type(report["commit_trace_version"]) is int and report["commit_trace_version"] == 1
              and report.get("commit_library") in LIBRARIES, "invalid switch recording")
        library = report["commit_library"]
        taps = report["commit_heads"]
        check(isinstance(taps, list) and all(isinstance(t, dict) for t in taps), "missing head samples")
    else:
        check("commit_heads" not in report and "commit_library" not in report, "missing version")
        library = "stock"
        taps = [None]*len(evidence["calls"])
    start = report["start_ns"] if report.get("shadow_only") else report["heartbeat"]["trace"][0]["slot_ns"]
    rows = (row for row in report["rows"] if row["policy_use"] is not None)
    sequence = Sequence()
    calls = []
    for row, timing, tap in zip(rows, evidence["calls"], taps, strict=True):
        ex = row["policy_execution"]
        if ex["epoch"] != sequence.epoch:
            skills = LIBRARIES[library](int(report["team"] == "white"))
        verified = compare_call(ex, skills)
        tick = timing["tick_ns"]
        check(abs(round(verified["now_s"]*1e9)-(tick-start)) <= 1, "wrong planning tick")
        seq = sequence.step(ex, tick, row["policy_use"], tap)
        if tap is not None and tap["head"] is not None:
            mask = (skills.best_aff[:,0] > .5).astype(float)
            if not mask.any():
                mask[8] = 1.
            check(tap["head"]["mask"] == mask.tolist(), "recorded skill mask differs from search")
        calls.append(dict(tick_ns=tick, epoch=ex["epoch"], call=ex["call"], late=timing["late"],
                          visual_evidence=timing["visual_evidence"], fix_age_ms=timing["fix_age_ms"],
                          now_s=verified["now_s"], **seq, **explain(ex)))
    blitz = [c for c in calls if c["proposal"] == BLITZ]
    counts = dict(calls=len(calls), forwards=sum(c["forward"] for c in calls),
                  commits=sum(c["committed"] for c in calls), outcomes=dict(Counter(c["outcome"] for c in calls)),
                  blitz_proposals=len(blitz), blitz_forwards=sum(c["forward"] for c in blitz),
                  blitz_reuses=sum(not c["forward"] for c in blitz),
                  blitz_commits=sum(c["committed"] for c in blitz),
                  blitz_pairs=sum(c["blitz_pair"] for c in blitz),
                  blitz_pair_runs=sum(c["first_pair_in_run"] for c in blitz),
                  blitz_pairs_distinct_exposures=sum(c["pair_distinct_exposures"] for c in blitz),
                  blitz_switches_requested=sum(c["executor_switch"] for c in blitz),
                  blitz_outcomes=dict(Counter(c["outcome"] for c in blitz)))
    return dict(team=report["team"], library=library, source=report["source"], scope=evidence["scope"],
                raw_head_recorded=instrumented, session_sha256=evidence["session_sha256"],
                run_id=evidence["run_id"], sent_frames=0, counts=counts, calls=calls)


def demo(root, team, push):
    from . import closed_loop as loop
    from .paired_fix import board_scene
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        setup, *rig = loop.synthetic(folder)
        folder, setup, _ = board_scene(folder, setup, rig)
        car = loop.WholePolicy(team, record_only=True, models_root=root)
        if push:
            car.sprint.skills = PushSkillLibraryCPU(car.sprint.side)
        motion = dict(setup, golden=True, team=team)
        return record(car, lambda:loop.replay(folder, motion, *rig, car, 75.,
                                               timed_gold=True, trace_plan=True))


def main():
    p = ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", choices=("red", "white"))
    mode.add_argument("--record", type=Path, help="audit one complete golden recording")
    p.add_argument("--push", action="store_true", help="enable the push candidate for the demo")
    p.add_argument("--models", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a new file")
    if args.demo:
        import cv2
        from .closed_loop import models
        cv2.setNumThreads(1)
        with models(args.models) as root:
            result = demo(root, args.demo, args.push)
        summary = audit(result)
    else:
        if args.push or args.models:
            p.error("--push and --models apply only to --demo")
        raw = args.record.read_bytes()
        obj = json.loads(raw.decode("utf-8-sig"))
        if isinstance(obj, list):
            obj, = [r for r in obj if r["golden"]]
        summary = audit(obj)
        result = dict(input_sha256=sha256(raw).hexdigest(), **summary)
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(summary["team"], summary["library"], summary["counts"])


if __name__ == "__main__":
    main()
