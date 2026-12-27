"""Branch at 900 ms from archived sensor and actuator histories. No cameras, actor or serial I/O."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from hardware_v3.rival.tracker import NOMINAL
from hardware_v3.stop.log import check
from . import cross_drive as drive, cross_guard as guard

ROOT = Path(__file__).resolve().parent/"results"/"cross_drive"
TICK = 6
START = TICK*150
COUNT = drive.c.TICKS-TICK
END = START+COUNT*150
DEPTH = NOMINAL["front"][0]+165.
ZERO = dict(action="stop", vx_m_s=0., vy_m_s=0.)
LIMIT = .30
SPEED = .005


def snapshot(record):
    """Project the input onto seven observed decisions, but only six completed movement intervals."""
    rows = record["rows"][:TICK+1]
    samples = record["moving_samples"]
    check(len(rows) == TICK+1 and len(samples) > TICK, "missing decision")
    fix = None
    for i, row in enumerate(rows):
        tick = drive.m.BEGIN+i*drive.m.STEP
        check(row["tick_ns"] == row["done_ns"] == tick, "wrong decision time")
        use = row.get("policy_use")
        if not use or not use["fix"]:
            continue
        receipt = use["fix"]
        item = row["observation"]["fix"]
        stamp = round(item["time_s"]*1e9)+drive.m.BEGIN
        check(stamp == receipt["exposure_ns"] <= receipt["ready_ns"] <= receipt["delivered_ns"]
              == tick and (fix is None or item["time_s"] > fix["time_s"]), "unavailable fix")
        fix = {k:item[k] for k in ("time_s","xy","velocity","sigma_mm")}
    prior = rows[-2]["policy_execution"]
    curr = rows[-1]["policy_execution"]
    before = curr["plan"]["before"]
    old = prior["route_input"]["remaining_mm"][0]
    new = curr["route_input"]["remaining_mm"][0]
    check(prior["plan"]["after"] == before and before["route_mm"][before["phase"]] == old and
          before["skill"] == 8 and curr["execute"]["active_skill"] >= 0, "unexpected route switch")
    # At the cut the dispatch is known. None of the resulting physical motion,
    # image pairs or queue samples at/after the cut may enter the alternative.
    now = samples[TICK]["motion"]
    return deepcopy(dict(
        past=[s["motion"]["applied"] for s in samples[:TICK]],
        dispatch=now["applied"], gate=now["guard"]["action"], odom=now["odom_mm"],
        initial=now["initial_m_s"], old=old, new=new, fix=fix, new_skill=curr["execute"]["active_skill"],
        committed=curr["execute"]["route"] == "committed", prior_deadline_s=before["meta"][1]))


def advance(clock, v, cmd, tick):
    """Drive clock with the real 40 ms heartbeat, complete UART sampling and GMR smoothing."""
    packet,_ = clock.advance(cmd, tick)
    clock.xy = packet["odom_mm"].copy()
    xy, velocities = [], []
    for t in packet["field_targets_mm_s"]:
        target = np.asarray(t, dtype=guard.grip.F)*guard.grip.F(.001)
        for _ in range(2):
            v = guard.integrate(v,target,0)
            clock.xy = [x+float(u)*5 for x,u in zip(clock.xy,v,strict=True)]
            xy.append(clock.xy)
            velocities.append(v)
    return xy, velocities


def restore(state):
    clock = drive.mc.ClockMotion(LIMIT,"ready")
    clock.xy = list(drive.c.OWN)
    v = np.zeros(2,guard.grip.F)
    for k,cmd in enumerate(state["past"]):
        _, speeds = advance(clock,v,cmd,k)
        v = speeds[-1]
    check(clock.xy == state["odom"] and v.tolist() == state["initial"] and len(clock.applied) == 90,
          "900 ms actuator state does not reproduce")
    return clock,v


def steer(xy, goal):
    """Freeze one waypoint, not a fresh movement request. Same isolated executor as cross_guard."""
    skills = guard.route.SkillLibraryCPU(0)
    skills.exec_skill, skills.exec_phase, skills.exec_pphase = 8,0,5
    skills.exec_route[:] = goal
    skills.exec_meta[1] = 1.
    vx,vy = skills.execute(xy,[-1.,-1.,0.,0.,99.],0.,8,False)
    if not vx and not vy:
        return ZERO
    return dict(action="active_recon_raid",vx_m_s=round(float(vx),5),vy_m_s=round(float(vy),5))


def admission(state, clock, v):
    """One experimental extra update beyond 450 ms. Test braking and the resting footprint."""
    fix, own = state["fix"], clock.xy
    info = dict(age_ms=None,margin_mm=None,relative_clear=None,margin_minus_sigma_mm=None,
                pending_clear=state["gate"] == "clear",admit=False)
    if fix is None:
        return dict(info,reason="no_fix")
    age = info["age_ms"] = START-round(fix["time_s"]*1000)
    if not state["committed"] or state["old"] == state["new"]:
        return dict(info,reason="unchanged")
    if not 450 < age <= 600:
        return dict(info,reason="outside_extra_tick")
    point = fix["xy"]
    velocity = fix["velocity"]
    vx,vy = velocity
    dx,dy = guard.geo.delta(state["old"],own)
    if (dx <= abs(dy) or abs(vy) <= abs(vx) or (point[1]-own[1])*vy <= 0):
        return dict(info,reason="not_outward_crossing")
    cmd = steer(own,state["old"])
    direct = cmd["vx_m_s"],cmd["vy_m_s"]
    if math.hypot(*direct) == 0.:
        return dict(info,reason="reached")
    # mini_corridor.decisions enforces 450 ms. The explicit alternative
    # below keeps its motion test and permits at most one further decision.
    predicted = guard.geo.add(point,velocity,age/1000)
    mm = [u*1000 for u in direct]
    tau = min(.28,math.hypot(dx,dy)/math.hypot(*mm))
    info["relative_clear"] = not guard.geo.moving(own,predicted,mm,tau,velocity)
    low_x = point[0]+min(0.,vx)*(age/1000+1.2)
    margin = guard.stop_margin(own[0],low_x,v,clock.body,clock.applied[-1],direct,LIMIT)
    info["margin_mm"] = round(margin,4)
    # Sensitivity only. A detector sigma is not a certified error bound.
    info["margin_minus_sigma_mm"] = round(margin-fix["sigma_mm"][0],4)
    if info["pending_clear"]:
        return dict(info,reason="prior_clear")
    if not info["relative_clear"] or margin <= 0:
        return dict(info,reason="occupied_or_short_stop")
    return dict(info,reason="one_then_clear",admit=True)


def branch(clock,v,state,count=None,*,resume=False):
    """None reproduces the initial dispatch then follows the 900 ms waypoint.

    A count gives the number of old-segment decisions before a mandatory zero.
    Resume can then aim at the same new waypoint. No future camera or model calls.
    """
    check(count is None or type(count) is int and 0 <= count <= COUNT, "bad release length")
    check(not resume or count == 1, "resume only after a single pulse and a clear")
    clock = deepcopy(clock)
    path, speeds, orders = [clock.xy], [v], []
    for i in range(COUNT):
        if count is None:
            cmd = state["dispatch"] if i == 0 else steer(clock.xy,state["new"])
        elif i < count:
            cmd = steer(clock.xy,state["old"])
        elif resume and i > count:
            cmd = steer(clock.xy,state["new"])
        else:
            cmd = ZERO
        pts, velocities = advance(clock,speeds[-1],cmd,TICK+i)
        orders.append([cmd["vx_m_s"],cmd["vy_m_s"]])
        path.extend(pts)
        speeds.extend(velocities)
    return dict(path=np.array(path),speeds=np.asarray(speeds),orders=orders)


def alternatives(state):
    """This is the sole proposal interface. It has neither opponent truth nor a case identifier."""
    clock, v = restore(state)
    decision = admission(state,clock,v)
    branches = dict(replan=branch(clock,v,state),stop=branch(clock,v,state,0))
    for i in range(1,COUNT+1):
        branches["old_"+str(i)] = branch(clock,v,state,i)
    if decision["admit"]:
        branches["one_resume"] = branch(clock,v,state,1,resume=True)
    return dict(decision=decision,body_m_s=clock.body,last_wire_mm_s=clock.applied[-1],
                branches=branches)


def metrics(curve, truth, old, new):
    """Score locked-heading swept squares even after braking. No new observations are inferred."""
    xy, speed, orders = curve["path"], curve["speeds"], curve["orders"]
    check(xy.shape == speed.shape == truth.shape == (COUNT*30+1,2), "misaligned curve")
    distance = truth-xy
    def hit(pad):
        if max(abs(distance[0])) <= pad:
            return START
        return next((START+5*i for i,(p,q) in enumerate(zip(distance,distance[1:]),1)
                     if guard.geo.crosses(p,q,pad)),None)
    h328, h294 = hit(328.),hit(294.)
    # World.boundary checks the camera only at 10 ms samples. Once it fails,
    # retain the physical diagnostic but censor all claims of camera support.
    depth = next((START+10*i for i,d in enumerate(distance[::2,0]) if d<=DEPTH),None)
    clear = len(orders)
    while clear and orders[clear-1] == [0.,0.]:
        clear -= 1
    rest = None
    if clear < COUNT:
        active = np.flatnonzero(np.linalg.norm(speed,axis=1)>SPEED)
        edge = max(30*clear+2,int(active[-1]+1) if active.size else 0)
        if edge < len(speed):
            rest = START+5*edge
    def gain(point,k):
        return round(math.dist(xy[0],point)-math.dist(xy[k],point),3)
    last = min(END,depth-10 if depth is not None else END,h294-5 if h294 is not None else END)
    valid = max(0,(last-START)//5)
    return dict(first_request=orders[0],entry328_ms=h328,entry294_ms=h294,
                depth_limit_ms=depth,rest_ms=rest,
                hit_after_rest=h294 is not None and rest is not None and rest<h294,
                guard_after_rest=h328 is not None and rest is not None and rest<h328,
                min_buffer_mm=round(float(np.max(np.abs(distance),axis=1).min())-328.,3),
                last_supported_ms=START+valid*5,
                gain_before_cutoff_mm=gain(old,valid),
                old_gain_1050_mm=gain(old,30) if valid >= 30 else None,
                old_gain_mm=gain(old,-1) if valid==len(xy)-1 else None,
                new_gain_mm=gain(new,-1) if valid==len(xy)-1 else None,
                free_end_mm=xy[-1].round(3).tolist())


def evaluate(record):
    state = snapshot(record)
    forecast = alternatives(state)
    # Only from this point can the scorer inspect a trajectory suffix or rival identity.
    truth = np.asarray([drive.c.path(record["rival"],drive.DX,ms/1000)
                        for ms in range(START,END+1,5)])
    scores = {key:metrics(curve,truth,state["old"],state["new"])
              for key,curve in forecast.pop("branches").items()}
    admitted = forecast["decision"]["admit"]
    safe = [n for n in range(1,COUNT+1) if
            (s:=scores["old_"+str(n)])["entry328_ms"] is None and
            s["depth_limit_ms"] is None and s["rest_ms"] is not None]
    return dict(**forecast,observed={k:v for k,v in state.items() if k != "past"},
                gated_choice="old_1" if admitted else "replan",
                latest_stopped_clear_pulse_count=max(safe,default=0),
                scores=scores)


def summarize(items):
    totals = {}
    for k in ("replan","stop","gated","resume",*("old_"+str(i) for i in range(1,COUNT+1))):
        def pick(r):
            if k == "gated":
                return r["gated_choice"]
            if k == "resume":
                return "one_resume" if r["decision"]["admit"] else "replan"
            return k
        rows = [r["scores"][pick(r)] for r in items]
        pairs = [(a,b["scores"]["replan"]) for a,b in zip(rows,items,strict=True)]
        good = [(a,b) for a,b in pairs if all(o["entry328_ms"] is None and
                                             o["depth_limit_ms"] is None for o in (a,b))]
        def delta(field):
            if not good:
                return None
            return round(sum(a[field]-b[field] for a,b in good)/len(good),3)
        totals[k] = dict(n=len(rows),guard=sum(r["entry328_ms"] is not None for r in rows),
                         overlap=sum(r["entry294_ms"] is not None for r in rows),
                         after_rest=sum(r["hit_after_rest"] for r in rows),
                         guard_after_rest=sum(r["guard_after_rest"] for r in rows),
                         outside_depth=sum(r["depth_limit_ms"] is not None for r in rows),
                         comparable=len(good),mean_extra_old_mm=delta("old_gain_mm"),
                         mean_extra_new_mm=delta("new_gain_mm"))
    return totals


def report(folder=ROOT/"matches"):
    raw = (folder/"summary.json").read_bytes()
    summary = json.loads(raw)
    names = [(release,rival,arm) for release in drive.RELEASE for rival in drive.c.ARMS
             for arm in guard.ARMS]
    check(summary["source"]=="synthetic" and summary["sent_frames"]==0 and summary["dx"]==drive.DX
          and set(summary["table"])=={"_".join(tags) for tags in names}, "wrong archive manifest")
    cases = {}
    for tags in names:
        key = "_".join(tags)
        source = (folder/(key+".json")).read_bytes()
        digest = sha256(source).hexdigest()
        data = json.loads(source)
        check((data["release"],data["rival"],data["arm"]) == tags and data["sent_frames"] == 0 and
              digest == summary["table"][key]["sha256"], "changed source "+key)
        result = evaluate(data)
        cases[key] = dict(sha256=digest,archive_end_ms=summary["table"][key]["end_ms"],**result)
    cohorts = {}
    for key in ("replanned","no_fix","continue","return","admitted"):
        if key in ("continue","return"):
            subset = [r for n,r in cases.items() if n.split("_")[1]==key and r["observed"]["fix"]]
        elif key=="admitted":
            subset = [r for r in cases.values() if r["decision"]["admit"]]
        elif key=="no_fix":
            subset = [r for r in cases.values() if r["observed"]["fix"] is None]
        else:
            subset = [r for r in cases.values() if r["observed"]["committed"] and
                      r["observed"]["old"] != r["observed"]["new"]]
        cohorts[key] = summarize(subset)
    return dict(schema="cross_replan_1", source="synthetic", sent_frames=0,
                input_sha256=sha256(raw).hexdigest(),start_ms=START,end_ms=END,
                min_front_separation_mm=DEPTH,cohorts=cohorts,cases=cases)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    args = parser.parse_args()
    path = ROOT/"replan.json"
    check(not args.save or not path.exists(),"refuse overwrite")
    result = report()
    if args.save:
        drive.c.write(path,result,False)
    check(json.loads(path.read_bytes())==result,"changed replan result")
    for k,v in result["cohorts"].items():
        print(k, "n", v["replan"]["n"])
        for branch in ["gated","resume","old_1","old_2","old_3","old_7"]:
            r = v[branch]
            print(branch, "guard/hit/after_stop/depth", r["guard"], r["overlap"],r["after_rest"],
                  r["outside_depth"], "paired",r["comparable"],r["mean_extra_old_mm"],r["mean_extra_new_mm"])
