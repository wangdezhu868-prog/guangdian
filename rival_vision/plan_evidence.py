"""Offline CPU verification of a golden search with and without opponent occupancy."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from hardware_v3.stop.log import check
from strategy_v2.portable.belief import BELIEF_DIM, BELIEF_SLOTS, SUMMARY_DIM
from strategy_v2.portable.skills import N_SKILLS, WAYPOINTS, SkillLibraryCPU, _seg_blocked_cpu
from .plan_trace import BLITZ, candidate, state
from .route_evidence import audit as audit_routes, vector


def target(snapshot):
    phase = snapshot["phase"]
    return (snapshot["route_mm"][phase]
            if snapshot["skill"] >= 0 and phase < WAYPOINTS else None)


def push_segment(plan):
    if plan is None:
        return None
    k = plan["push_phase"]
    return plan["route_mm"][k-1:k+1]


def comparison(best, free):
    if best is None:
        return "neither_feasible" if free is None else "only_without_opponent"
    if free is None:
        return "only_with_opponent"
    if best["route_mm"] != free["route_mm"]:
        return "different_best_route"
    return "same_route_different_score" if best["score"] != free["score"] else "same_route_and_score"


def blocking_segments(car, kin, plan, phase=0):
    """Check approach and push geometry, omitting the duplicated final positions."""
    if plan is None or kin[0] < 0 or kin[4] >= 1.8 or phase > 3:
        return None
    pts = plan["route_mm"]
    return [i for i in range(phase, 4) if _seg_blocked_cpu(
        *(car[:2] if i == phase else pts[i-1]), *pts[i], *kin[:2], 315. if i == 3 else 318.)]


def compare_call(ex, skills):
    """Advance only the recorded arm. The masked search starts afresh every call."""
    raw, execution, route = ex.get("plan"), ex["execute"], ex["route_input"]
    check(isinstance(raw, dict), "missing plan input")
    now = raw["now_s"]
    check(type(now) in (float, int) and 0 <= now < 60, "wrong golden clock")
    car, kin = vector(raw["car_v2"], 7), vector(raw["opp_kin"], 8)
    check(car == route["car_v2"] and kin[:5] == route["kin_xyva"],
          "search and executor use different states")
    tracks = np.array([vector(x, BELIEF_DIM) for x in raw["tracks"]], np.float32)
    summary = np.array(vector(raw["summary"], SUMMARY_DIM), np.float32)
    check(tracks.shape == (BELIEF_SLOTS, BELIEF_DIM) and np.isfinite(tracks).all()
          and np.isfinite(summary).all(), "invalid belief")
    # First verify the recorded portable search and the current golden wrapper.
    # No filter alters candidates between search and execution in this contract.
    skills.evaluate(car, tracks, summary, kin, now, golden=True)
    best = candidate(skills)
    proposed = execution["proposed_skill"]
    check(type(proposed) is int and -1 <= proposed < N_SKILLS and
          best == raw["evaluated"] == raw["best"] and
          candidate(skills, proposed) == raw["chosen"] and
          (best is not None) == execution["gold_blitz_feasible"],
          "search does not reproduce or a candidate changed before execution")
    prior = state(skills)
    check(prior == raw["before"] and prior["skill"] == execution["prior_skill"],
          "wrong previous commitment or reset")
    commits = int(skills.skill_usage.sum())
    skills.execute(car, kin, now, proposed, execution["switch"])
    after = state(skills)
    committed = int(skills.skill_usage.sum()) != commits
    check(after == raw["after"] and after["skill"] == execution["active_skill"] and
          (after["phase"], after["push_phase"]) == (route["phase"], route["push_phase"]) and
          after["route_mm"][after["phase"]:] == route["remaining_mm"] and
          committed == (execution["route"] == "committed"), "cannot reproduce committed route")

    # Do not recompute detections, belief, team, summary, clock or the GRU.
    # The portable search checks opponent validity via X >= 0 and age < 1.8.
    masked = kin.copy()
    masked[0] = -1.
    isolated = SkillLibraryCPU(skills.side)
    isolated.evaluate(car, tracks, summary, masked, now, golden=True)
    free = candidate(isolated)
    occupied = kin[0] >= 0 and kin[4] < 1.8
    check(occupied or free == best, "invalid opponent changed the search")

    # A forced fresh commit is only a waypoint comparison. Do not compare a
    # moving robot's already-traversed prefix to a newly constructed approach.
    waypoint = target(after)
    active = after["skill"] == BLITZ and waypoint is not None
    carried = active and not committed
    fresh_target = None
    if best is not None:
        fresh = SkillLibraryCPU(skills.side)
        fresh.best_aff[BLITZ] = best["aff"]
        fresh.best_route[BLITZ] = best["route_mm"]
        fresh.best_pphase[BLITZ] = best["push_phase"]
        fresh.execute(car, kin, now, BLITZ, True)
        fresh_target = target(state(fresh))
    prior_expired = prior["skill"] == BLITZ and now >= prior["meta"][1]
    remaining = blocking_segments(car, kin, after, after["phase"]) if active else None
    return dict(now_s=now, active_belief_slots=np.flatnonzero(
        (tracks[:, 4] >= 0) & (tracks[:, 5] >= .14)).tolist(),
        opponent_valid_for_search=occupied, recorded_best=best, without_opponent=free,
        difference=comparison(best, free), blocked_segments=blocking_segments(car, kin, free),
        score_delta_without_minus_with=(None if best is None or free is None else
                                        free["score"]-best["score"]),
        proposed_skill=proposed, active_skill=after["skill"], route=execution["route"],
        phase=after["phase"], waypoint_mm=waypoint,
        previous_blitz_deadline_passed=prior_expired,
        active_deadline_s=after["meta"][1] if waypoint is not None else None,
        remaining_blitz_blocked_segments=remaining,
        carried_blitz=carried, carried_past_deadline=carried and prior_expired,
        carried_with_blocked_segment=carried and bool(remaining),
        carried_without_current_candidate=carried and best is None,
        fresh_blitz_waypoint_mm=fresh_target,
        waypoint_differs=(waypoint != fresh_target if active and best is not None else None),
        push_segment_differs=(push_segment(after) != push_segment(best)
                              if active and best is not None else None))


def audit(report):
    check(report.get("golden") is True and type(report.get("plan_trace_version")) is int and
          report["plan_trace_version"] == 1, "need a golden --trace-plan recording")
    evidence = audit_routes(report)
    start = report["start_ns"] if report.get("shadow_only") else report["heartbeat"]["trace"][0]["slot_ns"]
    rows = (r for r in report["rows"] if r["policy_use"] is not None)
    epoch = None
    calls = []
    for row, timing in zip(rows, evidence["calls"], strict=True):
        ex = row["policy_execution"]
        if epoch != ex["epoch"]:
            skills = SkillLibraryCPU(int(report["team"] == "white"))
            epoch = ex["epoch"]
        item = compare_call(ex, skills)
        check(abs(round(item["now_s"]*1e9)-(timing["tick_ns"]-start)) <= 1,
              "candidate search does not belong to this tick")
        item.update({k:timing[k] for k in ("tick_ns", "epoch", "call", "late", "visual_evidence",
                    "fix_age_ms", "model_age_ms", "cached_seen", "own_mm", "estimate_xy_mm")})
        item["forward"] = ex["forward"] is not None
        item["selected_skill"] = ex["selected_skill"]
        item["local_detour"] = None if timing["segment"] is None else timing["segment"]["local_detour"]
        calls.append(item)
    counts = {k:sum(c[k] is True for c in calls) for k in (
        "opponent_valid_for_search", "previous_blitz_deadline_passed", "carried_blitz",
        "carried_past_deadline", "carried_without_current_candidate", "carried_with_blocked_segment",
        "waypoint_differs",
        "push_segment_differs", "local_detour", "late")}
    counts.update(calls=len(calls), feasible=sum(c["recorded_best"] is not None for c in calls),
                  feasible_without=sum(c["without_opponent"] is not None for c in calls),
                  difference=dict(Counter(c["difference"] for c in calls)))
    return dict(source=report["source"], team=report["team"], scope=evidence["scope"],
                session_sha256=evidence["session_sha256"], run_id=evidence["run_id"],
                sent_frames=0, counts=counts, calls=calls)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.record.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    reports = data if isinstance(data, list) else [data]
    runs = [audit(r) for r in reports if r["golden"]]
    check(runs, "record contains no golden round")
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(dict(input_sha256=sha256(raw).hexdigest(), runs=runs),
                  f, allow_nan=False, indent=2)
    for result in runs:
        print(result["team"], result["counts"])


if __name__ == "__main__":
    main()
