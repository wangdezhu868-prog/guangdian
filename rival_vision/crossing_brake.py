"""Offline what-if rollouts from the stationary 600 ms crossing decision, without sensor feedback."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from hardware_v3.electronics import gmr
from hardware_v3.electronics.chassis_link import body_velocity
from hardware_v3.stop.log import check
from strategy_v2 import mini_corridor as corridor, mini_grip_ref as grip
from . import crossing as crossing

ROOT = Path(__file__).resolve().parent/"results"/"crossing"
START = 600
WINDOW = 1200
STEP = 5
N = WINDOW//STEP
GOAL_MM = 300.
PULSES = {"sidestep":150, "one":150, "two":300, "keep":None}
PROFILES = {"nominal":("fixed","nominal"), "brake80":("fixed","brake_all"),
            "lower_brake80":("lower","brake_all")}
INITIAL = ("rest", "cruise")
BUDGETS = (.30,.65)


def wire(request, budget):
    """The actual body-frame rounding and shared wheel budget with zero yaw."""
    vx,vy,w = body_velocity(*request,0.,0.,budget)
    check(w == 0., "yaw changed")
    return [round(1000*vx),round(1000*vy)]


def trace(name, budget, initial, delay, profile, direct, sidestep):
    """Original GMR target update every 10 ms, then the independent 5 ms force reference."""
    check(name in PULSES and initial in INITIAL and delay in (0,10) and budget in BUDGETS
          and profile in PROFILES and STEP == 5 and N == grip.STEPS, "unrecognized experiment")
    before = [0,0] if initial == "rest" else wire(direct,budget)
    pulse = wire(sidestep if name == "sidestep" else direct,budget)
    clear = None if PULSES[name] is None else delay+PULSES[name]
    dr_key, mode = PROFILES[profile]
    dr = np.asarray(grip.PROFILES[dr_key], dtype=grip.F)
    cap = grip.MODES.index(mode)
    basis = grip.basis(0)
    smoothed = np.array([gmr.decode_axis(v) for v in before], dtype=grip.F)*basis
    v = np.zeros((N+1,2), dtype=grip.F)
    v[0] = grip._speed_cap(smoothed,dr)
    targets = np.empty((N,2), dtype=grip.F)
    for i in range(N):
        elapsed = i*STEP
        if elapsed % 10 == 0:
            request = (before if elapsed < delay else
                       [0,0] if clear is not None and elapsed >= clear else pulse)
            for axis in (0,1):
                smoothed[axis] = gmr.smooth(smoothed[axis], gmr.decode_axis(request[axis])*basis[axis])
        targets[i] = grip._speed_cap(smoothed,dr)
        applied = grip.force(0,v[i],targets[i],dr,cap)
        v[i+1] = v[i]+grip.DT*(applied/grip.MASS)
    mm = np.vstack((np.zeros(2), np.cumsum(v[1:].astype(float)*STEP, axis=0)))
    check(np.isfinite(mm).all(), "nonfinite trajectory")
    return dict(before=before, pulse=pulse, clear=clear, velocity=v, targets=targets, mm=mm)


def free_motion(trace):
    """Free continuation is a diagnostic curve only. The risk table censors gains on overlap."""
    mm, v, clear = trace["mm"], trace["velocity"], trace["clear"]
    velocity = v.astype(float)*1000
    point = lambda i:mm[i].round(4).tolist()
    rest, tail = None, None
    if clear is not None:
        k = clear//STEP
        check((trace["targets"][k:] == 0.).all(), "missing explicit GMR zero")
        moving = np.flatnonzero(np.linalg.norm(velocity,axis=1) > 5.)
        last = max(k, int(moving[-1]+1) if moving.size else k)
        if last <= N:
            rest = START+last*STEP
        tail = (mm[-1]-mm[k]).round(4).tolist()
    return dict(body_request_mm_s=trace["pulse"], initial_mm_s=velocity[0].round(4).tolist(),
                clear_ms=None if clear is None else START+clear, rest_ms=rest, post_clear_mm=tail,
                at750_mm=point(30), at900_mm=point(60), at1200_mm=point(120), at1800_mm=point(N),
                end_mm_s=velocity[-1].round(4).tolist())


def interaction(mm, opponents):
    """Closed square tests on every swept 5 ms relative segment. No contact physics."""
    check(mm.shape == opponents.shape == (N+1,2) and np.isfinite(opponents).all(), "wrong timeline")
    rel = mm+crossing.OWN-opponents
    nearest = np.max(np.abs(rel), axis=1)
    result = dict(min_sampled_axis_max_mm=round(float(nearest.min()),4),
                  closest_sample_ms=START+int(nearest.argmin())*STEP)
    for pad in (328,294):
        # A hit at index i lies on (or between) the i-1 and i sample endpoints.
        first = (0 if nearest[0] <= pad else next((i for i in range(1,N+1)
                 if corridor.crosses(rel[i-1], rel[i], pad)), None))
        result[f"entry_{pad}_by_ms"] = None if first is None else START+first*STEP
        k = N if first is None else max(0,first-1)
        result[f"progress_before_{pad}_mm"] = round(min(GOAL_MM, float(mm[k,0])),4)
    result["progress_mm"] = (result["progress_before_294_mm"]
                             if result["entry_294_by_ms"] is None else None)
    return result


def controls(raw, audit):
    data = json.loads(raw)
    check(dict(input_sha256=sha256(raw).hexdigest(), **crossing.audit(data)) == audit and
          data["dx"] == 475 and data["seed"] == 726161, "unexpected trajectory archive")
    controls = []
    for arm in crossing.ARMS:
        call = audit["arms"][arm]["calls"][3]
        check(call["ms"] == START and call["target"] == [750.,1000.] and
              call["historical_detour"] and call["matches"] and
              call["truth"] == crossing.path(arm, data["dx"], START/1000), "wrong starting event")
        controls.append((call["fixed_plus_x"]["direct_m_s"], call["velocity"]))
    check(controls[0] == controls[1] == ([.65,0.],[0.,-.38]), "different prefix requests")
    return controls[0]


def evaluate(raw, audit):
    direct, sidestep = controls(raw,audit)
    truth = {arm:np.array([crossing.path(arm,audit["dx"],(START+k*STEP)/1000) for k in range(N+1)])
             for arm in crossing.ARMS}
    rows = []
    for profile in PROFILES:
        for initial in INITIAL:
            for budget in BUDGETS:
                for delay in (0,10):
                    obs = {}
                    for name in PULSES:
                        path = trace(name,budget,initial,delay,profile,direct,sidestep)
                        risk = {arm:interaction(path["mm"],pos) for arm,pos in truth.items()}
                        obs[name] = dict(free=free_motion(path), risk=risk)
                        for arm, metrics in risk.items():
                            base = obs["sidestep"]["risk"][arm]["progress_mm"]
                            progress = metrics["progress_mm"]
                            metrics["gain_over_sidestep_mm"] = (None if progress is None or base is None
                                                                 else round(progress-base,4))
                    rows.append(dict(profile=profile,initial=initial,budget=budget,delay_ms=delay,
                                     trials=obs))
    return dict(schema="crossing_brake_1", input_sha256=audit["input_sha256"], sent_frames=0,
                source="synthetic_open_loop", start_ms=START, end_ms=START+WINDOW, step_ms=STEP,
                direct_m_s=direct, sidestep_m_s=sidestep, pulse_ms=PULSES, goal_mm=GOAL_MM,
                profiles={k:[a,b] for k,(a,b) in PROFILES.items()}, cases=rows)


def report(root=ROOT):
    return evaluate((root/"paired.json").read_bytes(), json.loads((root/"audit.json").read_bytes()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path)
    mode.add_argument("--check", type=Path)
    args = parser.parse_args()
    result = report()
    if args.out:
        crossing.write(args.out,result,False)
    if args.check:
        check(result == json.loads(args.check.read_bytes()), "changed sensitivity report")
    print("profile initial budget | sidestep, one, two, keep = free X, free Y, return 328/294 entry by ms")
    for row in result["cases"]:
        if row["delay_ms"] == 10:
            print(row["profile"], row["initial"], row["budget"],
                  *[(trial["free"]["at1800_mm"], trial["risk"]["return"]["entry_328_by_ms"],
                     trial["risk"]["return"]["entry_294_by_ms"]) for trial in row["trials"].values()])
