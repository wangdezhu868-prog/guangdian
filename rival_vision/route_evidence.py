"""Audit dual-camera fix age and local steering on a recorded, committed route.

Offline only. No inference, simulator, device, or access to mutable live objects.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from hardware_v3.stop.log import check
from strategy_v2.portable.obs_builder import build_obs_cpu
from strategy_v2.portable.skills import N_SKILLS, WAYPOINTS, SkillLibraryCPU, _seg_pt_dist_cpu
from .reaction import audit as check_calls
from .shadow_eval import MS, NS, probe_reference, reference


def vector(values, n):
    check(isinstance(values, (tuple, list)) and len(values) == n and
          all(type(x) in (float, int) and math.isfinite(x) for x in values), "bad route vector")
    return list(values)


def inputs(ex, side):
    """Cross-check the actual actor feed against the exact portable observation slice."""
    raw = ex.get("route_input")
    check(isinstance(raw, dict), "missing route inputs")
    car = vector(raw["car_v2"], 7)
    kin = vector(raw["kin_xyva"], 5)
    phase, push, route = raw["phase"], raw["push_phase"], raw["remaining_mm"]
    active = ex["execute"]["active_skill"]
    check(type(active) is int and -1 <= active < N_SKILLS and type(phase) is int and
          0 <= phase <= WAYPOINTS and type(push) is int and 0 <= push <= WAYPOINTS and
          (active >= 0 or phase == WAYPOINTS) and isinstance(route, list) and
          len(route) == WAYPOINTS-phase, "invalid executed route")
    for pt in route:
        vector(pt, 2)
    check(car[6] in (0., 1.) and kin[4] >= 0, "invalid seen flag or age")
    if not car[6]:
        check(car[2:6] == [-1., -1., 0., 0.], "unseen input carries opponent state")
    if ex["forward"] is not None:
        fw = ex["forward"]
        observed = vector(fw.get("opponent_obs"), 5)
        # Only [22:27] depends on the saved car/kinematics and side. No network
        # rerun and no assumptions about the rest of the actor observation.
        obs, _ = build_obs_cpu(side, car, np.zeros(16), np.zeros(6), kin+[0.]*3,
                               SkillLibraryCPU(side), 0., False)
        check(obs[22:27].tolist() == observed and
              fw["opponent_memory_valid"] is bool(observed[0]), "actor and executor disagree")
    return car, kin


def relative(own, target, opponent):
    """Signed field coordinates along the active segment and its positive normal."""
    dx, dy = target[0]-own[0], target[1]-own[1]
    length = math.hypot(dx, dy)
    check(length > 0, "empty active segment")
    rx, ry = opponent[0]-own[0], opponent[1]-own[1]
    return dict(delta_mm=[rx, ry], along_mm=(rx*dx+ry*dy)/length,
                cross_mm=(ry*dx-rx*dy)/length,
                segment_distance_mm=_seg_pt_dist_cpu(*opponent, *own, *target))


def locked_route(ex, side, car, kin, ref_xy=None, request=None):
    """Replay just the portable local steering branch, never plan or advance the game.

    Commit and phase advancement have already happened. A new isolated executor
    with a non-expiring route and no switch must retain precisely this phase.
    Its only remaining deadline reduction is the executor's local avoidance branch.
    """
    raw = ex["route_input"]
    points = raw["remaining_mm"]
    if not points:
        return None
    phase = raw["phase"]

    def steer(estimate):
        skills = SkillLibraryCPU(side)
        skills.exec_skill = ex["execute"]["active_skill"]
        skills.exec_phase, skills.exec_pphase = phase, raw["push_phase"]
        skills.exec_route[phase:] = points
        skills.exec_meta[1] = 1.
        out = skills.execute(car, estimate, 0., skills.exec_skill, False)
        check(skills.exec_phase == phase and not skills.skill_usage.any(), "waypoint already reached")
        return bool(skills.exec_meta[1] < 1.), [round(float(x), 5) for x in out]

    detour, output = steer(kin)
    ref = None
    if ref_xy is not None:
        xy = [float(v) for v in ref_xy]
        # Only XY and the age gate enter this local branch. The reference is
        # strictly post-hoc at the decision tick and never enters the policy.
        ref = dict(xy_mm=xy, relative=relative(car[:2], points[0], xy),
                   would_detour=steer([*xy, 0., 0., 0.])[0])
    return dict(phase=phase, target_mm=points[0], push_phase=raw["push_phase"],
                relative=None if kin[0] < 0 else relative(car[:2], points[0], kin[:2]),
                local_detour=detour, reference=ref,
                request_matches_local=None if request is None else output == request)


def audit(report, *, csv=None, probe=False):
    """Join first uses by original exposure, separately within each recovery epoch."""
    check(type(report.get("route_trace_version")) is int and report["route_trace_version"] == 1
          and report.get("policy_execution_version") == 1,
          "route trace unavailable, record with --trace-route")
    checked = check_calls(report)
    live = checked["scope"] == "shadow_no_gates"
    check(report["team"] in ("red", "white"), "unexpected side")
    side = int(report["team"] == "white")
    check(not (csv is not None and probe) and (live or (csv is None and not probe)),
          "one reference for a matching live shadow only")
    lookup, meta = None, None
    if csv is not None:
        lookup, meta = reference(report, csv)
    elif probe:
        lookup, meta = probe_reference(report)
    epoch = last = None
    fixes, calls = {}, []
    counts = Counter()
    for row in report["rows"]:
        tick = row["tick_ns"] if live else row["decision_ns"]
        fix = (row["observation"] or {}).get("fix") if live else row["fix"]
        if fix is not None:
            fixes[tick] = fix
        use = row["policy_use"]
        if use is None:
            continue
        ex = row["policy_execution"]
        car, kin = inputs(ex, side)
        if epoch != ex["epoch"]:
            epoch, last = ex["epoch"], None
        cam, new = use["camera"], use["fix"]
        if new is not None:
            last = new
        pair_confirmed = bool(cam and new and cam["delivered_ns"] == new["delivered_ns"])
        state = ("no_new_pair" if cam is None else
                 "confirmed" if pair_confirmed else "unconfirmed")
        seen = bool(car[6])
        cached = seen and new is None
        check((new is None or seen) and (last is not None) == (kin[0] >= 0),
              "inconsistent hit or memory without a consumed fix")
        check(not cached or (report["golden"] and not report.get("timed_gold") and
                             cam is None and last is not None), "unexpected recycled hit")
        age = measured = None
        if last is not None:
            age = (tick-last["exposure_ns"])/MS
            measured = fixes[last["delivered_ns"]]
            if seen:
                xy = vector(measured["xy"], 2)
                check(car[2:4] == np.asarray(xy, np.float32).tolist(), "wrong measured position")
                if not report["golden"] or report.get("timed_gold"):
                    v = np.clip(vector(measured["velocity"], 2), -900., 900.)
                    check(car[4:6] == v.astype(np.float32).tolist(), "wrong measured velocity")
            if report.get("timed_gold"):
                check(abs(age-kin[4]*1000) < .01 and
                      abs(age-row["gold_clock"]["last_age_ms"]) < .00001, "wrong exposure age")
        ref = lookup(tick)[0] if lookup is not None else None
        late = row["reason"] == "late_policy"
        route = locked_route(ex, side, car, kin, ref, None if late else row.get("request_m_s"))
        counts[state] += 1
        counts["cached_seen"] += int(cached)
        if route:
            counts["active_segments"] += 1
            counts["local_detours"] += int(route["local_detour"])
            counts["detours_without_pair_confirmation"] += int(route["local_detour"] and not pair_confirmed)
            if route["reference"]:
                counts["reference_segments"] += 1
                counts["detour_only_with_estimate"] += int(
                    route["local_detour"] and not route["reference"]["would_detour"])
                counts["detour_only_with_reference"] += int(
                    not route["local_detour"] and route["reference"]["would_detour"])
        calls.append(dict(tick_ns=tick, epoch=epoch, call=ex["call"], late=late,
            active_skill=ex["execute"]["active_skill"], route_status=ex["execute"]["route"],
            visual_evidence=state, new_fix=new is not None, executor_seen=seen, cached_seen=cached,
            local_memory_valid=kin[0] >= 0 and kin[4] < 1.5,
            last_fix=last, fix_age_ms=age, fix_xy_mm=None if measured is None else list(measured["xy"]),
            fix_views=None if measured is None else list(measured["cameras"]),
            own_mm=car[:2], estimate_xy_mm=None if last is None else kin[:2],
            estimate_v_mm_s=None if last is None else kin[2:4],
            model_age_ms=None if last is None else kin[4]*1000,
            actor_obs=None if ex["forward"] is None else ex["forward"]["opponent_obs"],
            segment=route))
    check(len(calls) == checked["call_count"], "unmatched calls")
    return dict(source=report["source"], team=report["team"], golden=report["golden"],
                timed_gold=report.get("timed_gold", False), scope=checked["scope"],
                session_sha256=checked["session_sha256"], run_id=checked["run_id"],
                sent_frames=0, reference=meta, counts=dict(counts),
                delivered=checked["delivered"], used=checked["used"], calls=calls)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path)
    p.add_argument("--out", type=Path, required=True)
    ref = p.add_mutually_exclusive_group()
    ref.add_argument("--reference", type=Path, help="matching independent Pi CSV, one live round")
    ref.add_argument("--probe", action="store_true", help="analytic live_probe fixture only")
    args = p.parse_args()
    raw = args.record.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    reports = data if isinstance(data, list) else [data]
    check(reports and (args.reference is None or len(reports) == 1), "one Pi round per CSV")
    runs = [audit(r, csv=args.reference, probe=args.probe) for r in reports]
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(dict(input_sha256=sha256(raw).hexdigest(), runs=runs), f,
                  allow_nan=False, indent=2)
    for result in runs:
        print({k:result[k] for k in ("source", "golden", "used", "counts")})


if __name__ == "__main__":
    main()
