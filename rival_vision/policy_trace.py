"""Opt-in observation of the active portable policy head. Single decision thread only."""
from collections import Counter
from contextlib import contextmanager, nullcontext
from time import perf_counter_ns

from hardware_v3.stop.log import check, stamp


@contextmanager
def override(obj, name, value):
    """Restore an instance member or reveal its original class descriptor, even on failure."""
    missing = object()
    old = vars(obj).get(name, missing)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if old is missing:
            delattr(obj, name)
        else:
            setattr(obj, name, old)


class _SessionTrace:
    """Wrap a session for one synchronous call without a per-call class closure."""
    __slots__ = ("session", "clock", "origin", "record", "trace_route")

    def __init__(self, session, clock, origin, record, trace_route):
        self.session, self.clock, self.origin = session, clock, origin
        self.record, self.trace_route = record, trace_route

    def run(self, *args, **kwargs):
        # Timestamp only the synchronous ORT invocation, not mask selection.
        start = self.clock()
        outputs = self.session.run(*args, **kwargs)
        done = self.clock()
        feed = args[1] if len(args) > 1 else kwargs["input_feed"]
        check(self.record["forward"] is None and feed["obs"].shape == (1,122),
              "unexpected policy network contract")
        self.record["forward"] = dict(start_ns=start-self.origin, done_ns=done-self.origin,
            opponent_memory_valid=bool(feed["obs"][0,22] > .5))
        if self.trace_route:
            self.record["forward"]["opponent_obs"] = feed["obs"][0,22:27].tolist()
        return outputs


class PolicyTrace:
    """Never add an inference, change tensors or replace an action.

    Live traces use the observer clock. Playback logs only local offsets from
    this call's entry. Host processing times cannot be pasted onto video time.
    """
    def __init__(self, clock=None, *, trace_route=False, trace_plan=False):
        self.clock = perf_counter_ns if clock is None else clock
        self.live = clock is not None
        self.trace_route = trace_route or trace_plan
        self.trace_plan = trace_plan
        self.epoch = 0
        self.previous = self.request = None

    def reset(self):
        self.epoch += 1
        self.previous = self.request = None

    def observe(self, bot, invoke):
        head, skills = bot.onnx_single, bot.skills
        check(head is not None and bot.mode_kind == "onnx", "single ONNX policy head required")
        from strategy_v2.portable.skills import SKILL_ID
        session, step, execute = head.sess, head.step, skills.execute
        enter = self.clock()
        origin = 0 if self.live else enter
        record = dict(epoch=self.epoch, call=int(bot.tick_count), model=bot.name,
                      clock="observer_ns" if self.live else "local_offset_ns",
                      enter_ns=enter-origin, forward=None, execute=None)

        proxy = _SessionTrace(session, self.clock, origin, record, self.trace_route)
        capture = nullcontext()
        if self.trace_plan and bot.golden:
            from .plan_trace import observe_search
            capture = observe_search(skills, record)

        def select(*args, **kwargs):
            result = step(*args, **kwargs)
            check(record["forward"] is not None, "head selected without a network invocation")
            record["forward"].update(skill=int(result[0]), switch=bool(result[1]))
            return result

        def apply(car_v2, opp_kin, now, chosen_skill, do_switch):
            prior, commits = int(skills.exec_skill), int(skills.skill_usage.sum())
            feasible = bool(skills.best_aff[SKILL_ID["gold_blitz"],0] > .5)
            result = execute(car_v2, opp_kin, now, chosen_skill, do_switch)
            active = int(skills.exec_skill)
            changed = int(skills.skill_usage.sum())-commits
            check(record["execute"] is None and changed in (0,1), "unexpected skill execution")
            route = ("committed" if changed else "continued" if prior == active and active >= 0
                     else "inactive" if active < 0 else "unknown")
            record["execute"] = dict(proposed_skill=int(chosen_skill),switch=bool(do_switch),
                prior_skill=prior,active_skill=active,route=route,gold_blitz_feasible=feasible)
            if self.trace_route:
                # Copy the route after commit and waypoint advancement. best_route
                # is only a candidate. Never retain references to the live arrays.
                phase = int(skills.exec_phase)
                record["route_input"] = dict(car_v2=car_v2[:7].tolist(),
                    kin_xyva=opp_kin[:5].tolist(), phase=phase, push_phase=int(skills.exec_pphase),
                    remaining_mm=skills.exec_route[phase:].tolist() if active >= 0 else [])
            return result

        with override(head,"sess",proxy), override(head,"step",select), override(skills,"execute",apply), capture:
            result = invoke()
        selected = int(bot._last_skill)
        request = (result["vx_m_s"],result["vy_m_s"])
        record.update(exit_ns=self.clock()-origin, selected_skill=selected,
                      reused_selection=record["forward"] is None and self.previous == selected,
                      request_changed=None if self.request is None else request != self.request)
        self.previous, self.request = selected, request
        result["policy_execution"] = record
        return result


def annotate(report, rows, calls, used, live):
    """Link observations to actual head calls. Never attribute an intervening fix to an older one."""
    if "policy_execution_version" not in report:
        check(not any("policy_execution" in r for r in rows), "missing execution version")
        return dict(network_forward="unrecorded")
    version = report["policy_execution_version"]
    check(type(version) is int and version == 1, "unknown execution trace version")
    active = []
    prior = None
    routes = Counter()
    for r in rows:
        check("policy_execution" in r, "missing execution trace")
        ex = r["policy_execution"]
        check((ex is None) == (r["policy_use"] is None), "execution without policy or missing call")
        if ex is None:
            continue
        enter, leave = stamp(ex["enter_ns"]),stamp(ex["exit_ns"])
        if live:
            check(ex["clock"] == "observer_ns" and r["tick_ns"] <= enter <= leave <= r["done_ns"],
                  "policy outside observer clock")
        else:
            check(ex["clock"] == "local_offset_ns" and enter == 0, "incorrect playback clock")
        epoch, call = stamp(ex["epoch"]), stamp(ex["call"])
        check(epoch > 0 and (prior is None or epoch >= prior["epoch"]), "reversed reset")
        previous = prior if prior is not None and epoch == prior["epoch"] else None
        check(call == (0 if previous is None else previous["call"]+1), "missing policy call")
        check(type(ex["selected_skill"]) is int and type(ex["model"]) is str and ex["model"],
              "missing policy identity")
        fw, action = ex["forward"],ex["execute"]
        if fw is not None:
            check(enter <= stamp(fw["start_ns"]) <= stamp(fw["done_ns"]) <= leave
                  and type(fw["opponent_memory_valid"]) is bool and type(fw["switch"]) is bool
                  and type(fw["skill"]) is int and fw["skill"] == ex["selected_skill"],
                  "incorrect network trace")
        reused = fw is None and previous is not None and ex["selected_skill"] == previous["selected_skill"]
        check(ex["reused_selection"] is reused, "inconsistent selection reuse")
        if previous is None:
            check(ex["request_changed"] is None, "request before reset")
        else:
            check(type(ex["request_changed"]) is bool, "missing request comparison")
            if not live and r["reason"] != "late_policy" and active[-1]["reason"] != "late_policy":
                check(ex["request_changed"] == (r["request_m_s"] != active[-1]["request_m_s"]),
                      "incorrect velocity comparison")
        check(action is not None and action["route"] in ("committed","continued","inactive","unknown")
              and type(action["switch"]) is bool and type(action["gold_blitz_feasible"]) is bool,
              "missing skill execution")
        if action["route"] == "continued":
            check(action["prior_skill"] == action["active_skill"] >= 0, "inconsistent route reuse")
        if action["route"] == "committed":
            check(action["proposed_skill"] == action["active_skill"] >= 0, "inconsistent route commit")
        routes[action["route"]] += 1
        active.append(r)
        prior = ex
    events = {e["used_ns"]:e for e in used}
    outcomes = Counter()
    for i,(r,c) in enumerate(zip(active,calls,strict=True)):
        ex = r["policy_execution"]
        c["execution"] = ex
        event = events.get(r["tick_ns"])
        if event is None:
            continue
        if live and event["status"] != "late":
            event["request_changed"] = ex["request_changed"]
        event["execution"] = ex
        event["next_forward"] = None
        relation = "not_observed_before_end"
        newer = False
        for j in range(i,len(active)):
            candidate = active[j]
            detail = candidate["policy_execution"]
            if detail["epoch"] != ex["epoch"]:
                relation = "reset_before_forward"
                break
            newer |= j != i and candidate["policy_use"]["fix"] is not None
            fw = detail["forward"]
            if fw is not None:
                relation = "same_call" if j == i else "later_with_new_fix" if newer else "later_call"
                if live and j == i:
                    event["forward_ns"] = fw["start_ns"]
                event["next_forward"] = dict(decision_ns=candidate["tick_ns"], clock=detail["clock"],
                                             **fw)
                break
        event["forward_relation"] = relation
        outcomes[relation] += 1
    return dict(network_forward="observed_policy_head",execution_summary=dict(
        forwards=sum(r["policy_execution"]["forward"] is not None for r in active),
        reused_selections=sum(r["policy_execution"]["reused_selection"] for r in active),
        routes=dict(routes),fixes_by_forward=dict(outcomes)))
