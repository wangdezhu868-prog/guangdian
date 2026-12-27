"""Deterministic CPU crossing probes with a fixed waypoint. No actuator or file I/O."""
from argparse import ArgumentParser
import json
from math import dist, hypot

from strategy_v2 import mini_corridor as geo
from strategy_v2.portable.opponent_model import OpponentModelCPU
from strategy_v2.portable.skills import SKILL_ID, SkillLibraryCPU
from strategy_v2.portable_runtime import PortableLivePolicy


DT = .15
STEPS = 12
FORWARD = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}
CASES = ("cross", "brake", "turn", "lost", "wide", "wide_turn")
PAIRS = (("cross", "turn", 9), ("cross", "brake", 9), ("wide", "wide_turn", 8))
CARRIER = SKILL_ID["gold_blitz"]


def new_frame(i):
    # win_lab.device_arena._new_frame at the 30-tick control boundary.
    return i == 0 or i * 30 // 40 != (i - 1) * 30 // 40


def _lateral(case, i):
    # Piecewise-linear synthetic paths in mm. Pause for one interval on reversal.
    if case in ("brake", "lost"):
        i = min(i, 8)
    elif case in ("turn", "wide_turn"):
        peak = 9 if case == "turn" else 8
        i = min(i, 2 * peak + 1 - i)
    return 90 * i - 450 + (96 if case in ("wide", "wide_turn") else 0)


def _point(axis, longitudinal, lateral):
    dx, dy = FORWARD[axis]
    return (1500 + dx * longitudinal - dy * lateral,
            1000 + dy * longitudinal + dx * lateral)


def _lock(skills, target):
    # Let execute() commit normally and recommit the same route upon expiry.
    skills.best_aff[CARRIER] = (1, 0, 0, 0, 1, 0)
    skills.best_route[CARRIER, :] = target
    skills.best_pphase[CARRIER] = 5


def _run_controller(team, target, samples):
    """Consumes only accepted measurements, with no access to future truth."""
    live = PortableLivePolicy(team, opponent_source="camera")
    live.reset(golden=True)
    clock = OpponentModelCPU(live.side)
    once = SkillLibraryCPU(live.side)
    free = SkillLibraryCPU(live.side)
    _lock(once, target)
    _lock(free, target)
    rows = []

    def fixed_route(car, summary, post, kin, now, chosen, switch):
        # PortableLivePolicy calls this hook AFTER updating the actual stock
        # filter and BEFORE handing this same car and kin to skills.execute.
        _lock(live.skills, target)
        obs = car.copy()
        if not live.new_cam:
            obs[2:] = (-1, -1, 0, 0, 0)
        _, once_kin = clock.update(obs, summary, dt_control=DT)
        no_opp = kin.copy()
        no_opp[:5] = (-1, -1, 0, 0, 99)

        def velocity(skills, estimate):
            return [round(1000 * float(x), 6)
                    for x in skills.execute(car, estimate, now, CARRIER, False)]

        rows.append(dict(new_frame=live.new_cam, car=car.tolist(), kin=kin.tolist(),
                         once_kin=once_kin.tolist(), once_cmd=velocity(once, once_kin),
                         direct=velocity(free, no_opp)))
        return CARRIER, False

    live.action_filter = fixed_route
    anchor = None
    frame_t = 0.
    for i, (me, fresh, fix) in enumerate(samples):
        if fresh:
            frame_t = i * DT
        observation = dict(units="mm", frame="field", time_s=frame_t, pieces=[])
        cmd = live.command(observation, own_xy=me, opponent_xy=fix,
                           new_cam=fresh, elapsed_s=i * DT)
        row = rows[i]
        car = row["car"]
        seen = car[6] > .5
        if row["new_frame"] != fresh or (fresh and seen != (fix is not None)):
            raise RuntimeError("portable camera schedule changed")
        if fresh and seen:
            anchor = (i, car[2:4], car[4:6])
        cmd_mm = [round(cmd[k] * 1000, 6) for k in ("vx_m_s", "vy_m_s")]
        direct = row["direct"]
        tau = min(.28, dist(me, target) / hypot(*direct))
        avoid = cmd_mm != direct
        if live.skills.exec_skill != CARRIER or (avoid and hypot(*cmd_mm) != 380.):
            raise RuntimeError("unexpected waypoint or sidestep command")
        age = (i - anchor[0]) * DT if anchor else None
        choices = {}
        if avoid:
            if not anchor or not geo.static(me, row["kin"][:2], direct, tau):
                raise RuntimeError("sidestep without a confirmed obstacle")
            choices = geo.decisions(me, anchor[1], anchor[2], direct, tau, age)
        row.update(i=i, ms=i * 150, phase=("fresh" if fresh else "held") if seen
                   else "missing", age_s=age, cmd=cmd_mm, tau=tau, avoid=avoid,
                   choices=choices)
    return rows


def replay(case, team="red", axis="+x"):
    if case not in CASES or team not in ("red", "white") or axis not in FORWARD:
        raise ValueError("unknown crossing fixture")
    other = [_point(axis, 438, _lateral(case, i)) for i in range(STEPS + 2)]
    samples = []
    previous_hit = False
    for i in range(STEPS):
        fresh = new_frame(i)
        hit = fresh and not (case == "lost" and i >= 10)
        # Match the two-exposure admission rule in mini_optics_warp. Held
        # frames carry no new position here; the portable runtime handles them.
        fix = other[i] if hit and previous_hit else None
        if fresh:
            previous_hit = hit
        samples.append((_point(axis, 15 * (i - 8), 0), fresh, fix))
    rows = _run_controller(team, _point(axis, 600, 0), samples)

    # Only after all controller outputs are frozen do we access future truth.
    for i, row in enumerate(rows):
        me = row["car"][:2]
        direct, tau = row["direct"], row["tau"]
        args = (me, other[i], other[i + 1], other[i + 2], direct, tau)
        row["audit"] = dict(lateral_mm=_lateral(case, i),
                            clear_now=not geo.static(me, other[i], direct, tau),
                            clear_328=not geo.audit_segment(*args, 328.),
                            overlap_294=geo.audit_segment(*args, 294.))
    return rows


def _same_prefix(left, right, i):
    # The audit labels include future endpoints, not controller observations.
    def prefix(rows):
        return [{k: v for k, v in r.items() if k != "audit"} for r in rows[:i + 1]]
    if prefix(left) != prefix(right):
        raise RuntimeError("counterexample has different observations or commands")
    if not (left[i]["audit"]["clear_328"] and right[i]["audit"]["overlap_294"]):
        raise RuntimeError("counterexample lost its future clearance contrast")
    released = [k for k, v in left[i]["choices"].items() if v]
    if not released:
        raise RuntimeError("no shared release candidate")
    return released


def report():
    runs, pairs = [], []
    for team in ("red", "white"):
        for axis in FORWARD:
            cases = {c: replay(c, team, axis) for c in CASES}
            for case, rows in cases.items():
                runs.append(dict(team=team, axis=axis, case=case, rows=rows))
            for a, b, i in PAIRS:
                shared = _same_prefix(cases[a], cases[b], i)
                pairs.append(dict(team=team, axis=axis, clear=a, overlap=b,
                                  through_ms=150 * i, released=shared))
    events = [r for run in runs for r in run["rows"] if r["avoid"]]
    counts = {}
    for key in events[0]["choices"]:
        released = [r["audit"] for r in events if r["choices"][key]]
        counts[key] = dict(released=len(released),
                           clear_328=sum(v["clear_328"] for v in released),
                           overlap_294=sum(v["overlap_294"] for v in released))
    return dict(scope="scripted CPU waypoint probes, no closed loop or hardware",
                units="field mm, mm/s, age in seconds", events=len(events),
                candidates=counts, pairs=pairs, runs=runs)


def _display(data):
    print(data["scope"])
    print("red +x cross | mm, mm/s, age in seconds | -- = no accepted fix")
    print("  ms   phase   y_true y_seen  y_kin  age  kin once  cmd(x,y)  releases")
    for row in data["runs"][0]["rows"]:
        age = row["age_s"]
        seen = f'{row["car"][3]-1000:6.0f}' if row["car"][6] else "    --"
        filt = f'{row["kin"][1]-1000:6.1f}' if age is not None else "    --"
        ages = ("  --   --   --" if age is None else
                f'{age:4.2f} {row["kin"][4]:4.2f} {row["once_kin"][4]:4.2f}')
        vx, vy = row["cmd"]
        keys = ",".join(k for k, v in row["choices"].items() if v)
        print(f'{row["ms"]:4} {row["phase"]:>7} {row["audit"]["lateral_mm"]:7}'
              f' {seen} {filt} {ages} ({vx:4.0f},{vy:4.0f}) {keys or "-"}')
    for p in data["pairs"][:len(PAIRS)]:
        print(f'Same inputs through {p["through_ms"]} ms, {",".join(p["released"])}'
              f' release. Clear at 328 mm for {p["clear"]},'
              f' overlap at 294 mm for {p["overlap"]}.')
    print(f'{data["events"]} stock sidestep ticks including mirrored cases')
    for name, counts in data["candidates"].items():
        print(name, counts)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit all traces to stdout")
    args = parser.parse_args()
    data = report()
    if args.json:
        print(json.dumps(data, allow_nan=False, separators=(",", ":")))
    else:
        _display(data)


if __name__ == "__main__":
    main()
