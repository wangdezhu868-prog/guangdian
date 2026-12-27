"""Copy actual golden search and execution state. No inference or planning here."""
from contextlib import contextmanager

from hardware_v3.stop.log import check
from strategy_v2.portable.skills import SKILL_ID, N_SKILLS
from .policy_trace import override

BLITZ = SKILL_ID["gold_blitz"]


def candidate(skills, slot=BLITZ):
    # evaluate() clears feasibility but need not erase old route coordinates.
    if not 0 <= slot < N_SKILLS or skills.best_aff[slot, 0] <= .5:
        return None
    return dict(score=float(skills.best_score[slot]), aff=skills.best_aff[slot].tolist(),
                route_mm=skills.best_route[slot].tolist(), push_phase=int(skills.best_pphase[slot]))


def state(skills):
    return dict(skill=int(skills.exec_skill), phase=int(skills.exec_phase),
                push_phase=int(skills.exec_pphase), meta=skills.exec_meta.tolist(),
                stall=skills.exec_stall.tolist(),
                route_mm=skills.exec_route.tolist() if skills.exec_skill >= 0 else [])


@contextmanager
def observe_search(skills, record):
    """Temporarily wrap just this instance, inside the policy recorder's own hooks."""
    evaluate, execute = skills.evaluate, skills.execute

    def search(car_v2, tracks, summary, opp_kin, now, golden=False):
        check(golden and "plan" not in record, "expected one golden search")
        plan = dict(now_s=float(now), car_v2=car_v2.tolist(), tracks=tracks.tolist(),
                    summary=summary.tolist(), opp_kin=opp_kin.tolist())
        result = evaluate(car_v2, tracks, summary, opp_kin, now, golden=golden)
        plan["evaluated"] = candidate(skills)
        record["plan"] = plan
        return result

    def run(car_v2, opp_kin, now, chosen_skill, do_switch):
        plan = record.get("plan")
        check(plan is not None and "after" not in plan and plan["now_s"] == now,
              "missing search or unexpected execution clock")
        plan.update(best=candidate(skills), chosen=candidate(skills, chosen_skill),
                    before=state(skills))
        result = execute(car_v2, opp_kin, now, chosen_skill, do_switch)
        plan["after"] = state(skills)
        return result

    with override(skills, "evaluate", search), override(skills, "execute", run):
        yield
