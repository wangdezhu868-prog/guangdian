"""No-fix opening timeouts. Select from a measured prefix, score later against both crossing paths."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np

from hardware_v3.stop.log import check
from . import cross_replan as r

ROOT = r.ROOT
DEADLINES = tuple(range(150,r.START+1,150))
MODES = {"nominal":0,"brake80":r.guard.grip.MODES.index("brake_all")}
DT = 5


def prefix(record, deadline):
    """No rival label, future state, future command or simulator identifier in the decision input."""
    check(type(deadline) is int and deadline in DEADLINES, "unknown intervention time")
    k = deadline//150
    rows = record["rows"][:k+1]
    past = record["moving_samples"][:k]
    check(len(rows) == k+1 and len(past) == k, "missing prefix")
    receipts = []
    for i,row in enumerate(rows):
        tick = r.drive.m.BEGIN+i*r.drive.m.STEP
        check(row["tick_ns"] == row["done_ns"] == tick, "decision clock mismatch")
        if i == 0:
            check(row["policy_use"] is None and not row["observation"], "unexpected initial observation")
            continue
        use = row["policy_use"]
        check(use and use["camera"], "missing camera use")
        camera = use["camera"]
        stamps = camera["exposure_ns"]
        obs = row["observation"]
        check(stamps == obs["exposure_ns"] and camera["ready_ns"] == obs["ready_ns"] and
              set(stamps) == {"front","rear"} and len(set(stamps.values())) == 1 and
              stamps["front"] == tick-100*r.drive.m.MS <= camera["ready_ns"] <=
              camera["delivered_ns"] == tick, "future or unpaired image")
        inp = row["policy_execution"]["route_input"]
        check(use["fix"] is None and obs["fix"] is None and inp["car_v2"][6] == 0 and
              inp["kin_xyva"][0] < 0, "a known target is not a no-fix opening")
        receipts.append((stamps["front"]-r.drive.m.BEGIN)//r.drive.m.MS)
    execution = rows[-1]["policy_execution"]
    check(execution["execute"]["active_skill"] == 8, "different opening skill")
    target = execution["route_input"]["remaining_mm"][0]
    own = rows[-1]["policy_execution"]["route_input"]["car_v2"][:2]
    cmds = [s["motion"]["applied"] for s in past]
    return deepcopy(dict(deadline_ms=deadline, exposures_ms=receipts, own=own, goal=target,
                         history=[{k:cmd[k] for k in ("action","vx_m_s","vy_m_s")} for cmd in cmds]))


def restore(observation):
    """Rebuild the actual momentum, smoothing state and queued last wire sample up to the cutoff."""
    clock = r.drive.mc.ClockMotion(r.LIMIT,"ready")
    clock.xy = list(r.drive.c.OWN)
    points = [clock.xy]
    speeds = [np.zeros(2,r.guard.grip.F)]
    for i,cmd in enumerate(observation["history"]):
        path, v = r.advance(clock,speeds[-1],cmd,i)
        points.extend(path)
        speeds.extend(v)
    check(len(points) == 1+observation["deadline_ms"]//DT and
          np.allclose(clock.xy,observation["own"],atol=.001,rtol=0), "inconsistent pose prefix")
    return clock, points, speeds


def rollout(observation, *, mode="nominal", baseline=False):
    """At a preselected timeout keep issuing explicit zero. Never draw more images."""
    check(mode in MODES and (not baseline or (mode == "nominal" and
          observation["deadline_ms"] == r.START)), "invalid replay")
    clock, points, speeds = restore(observation)
    cut = observation["deadline_ms"]
    last = clock.applied[-1]
    state = dict(v_mm_s=(speeds[-1].astype(float)*1000).round(4).tolist(),
                 smoothed_body_m_s=clock.body.copy(),wire_body=last,
                 xy_mm=clock.xy.copy(),exposures_ms=observation["exposures_ms"])
    # Mark the start of the final run of zero requests. The original route
    # also reaches its waypoint and stops inside the simulation window.
    clearing = cut
    for i in range(cut//150,r.drive.c.TICKS):
        cmd = r.steer(clock.xy,observation["goal"]) if baseline else r.ZERO
        if cmd["vx_m_s"] or cmd["vy_m_s"]:
            clearing = (i+1)*150
        packet,_ = clock.advance(cmd,i)
        clock.xy = packet["odom_mm"].copy()
        if not baseline:
            sampled = packet["sampled_body"]
            if i == cut//150:
                check(sampled[0] == last, "unknown command in flight")
            check(not any(any(q) for q in sampled[1:]), "zero failed to reach motor sampler")
        for u in packet["field_targets_mm_s"]:
            target = np.asarray(u,dtype=r.guard.grip.F)*r.guard.grip.F(.001)
            for _ in range(2):
                v = r.guard.integrate(speeds[-1],target,MODES[mode])
                clock.xy = [x+float(z)*DT for x,z in zip(clock.xy,v,strict=True)]
                points.append(clock.xy)
                speeds.append(v)
    xy,vel = np.asarray(points),np.asarray(speeds)
    check(xy.shape == vel.shape == (1+r.END//DT,2) and np.isfinite(xy).all()
          and np.isfinite(vel).all(), "invalid drive history")
    rest = None
    if clearing < r.END:
        active = np.flatnonzero(np.linalg.norm(vel,axis=1) > r.SPEED)
        stop = max(clearing+10,(int(active[-1])+1)*DT if active.size else 0)
        if stop <= r.END:
            rest = stop
    check(baseline or rest is not None, "stop does not complete in horizon")
    return dict(xy=xy, rest=rest, cut=None if baseline else cut, state=state)


def score(run,rival_xy):
    """Only the completed ego path may be joined to the opponent's simulator trajectory."""
    xy,cut,rest = run["xy"],run["cut"],run["rest"]
    check(xy.shape == rival_xy.shape and np.isfinite(rival_xy).all(), "misaligned reference")
    rel = rival_xy-xy
    def hit(pad):
        if max(abs(rel[0])) <= pad:
            return 0
        return next((i*DT for i,(p,q) in enumerate(zip(rel,rel[1:]),1)
                     if r.guard.geo.crosses(p,q,pad)),None)
    guard,contact = hit(328.),hit(294.)
    depth = next((10*i for i,delta in enumerate(rel[::2,0]) if delta <= r.DEPTH),None)
    valid = min(r.END, depth-10 if depth is not None else r.END,
                contact-DT if contact is not None else r.END)
    def advance(ms):
        return round(float(xy[ms//DT,0]-xy[0,0]),4)
    admissible = guard is None and depth is None
    return dict(entry328_ms=guard,entry294_ms=contact,depth_limit_ms=depth,
                last_supported_ms=valid,
                guard_after_rest=rest is not None and guard is not None and rest < guard,
                hit_after_rest=rest is not None and contact is not None and rest < contact,
                rest_ms=rest,clear_seen_by_ms=cut+10 if cut is not None else None,
                min_buffer_mm=round(float(np.max(np.abs(rel),axis=1).min())-328.,4),
                min_depth_margin_mm=round(float(rel[::2,0].min())-r.DEPTH,4),
                at_timeout_mm=advance(cut) if cut is not None else None,
                free_runout_mm=round(float(xy[-1,0]-xy[cut//DT,0]),4) if cut is not None else None,
                free_end_mm=advance(r.END),last_supported_progress_mm=advance(max(0,valid)),
                stopped_clear_progress_mm=advance(r.END) if rest is not None and admissible else None)


def hindsight(cases, baseline_depth):
    """Offline answers for the fixed sampled deadlines. Never a rule available to the car."""
    check(baseline_depth is not None, "baseline depth reference unavailable")
    result = {}
    for field in ("depth_limit_ms","entry294_ms","entry328_ms","all"):
        accepted = [t for t in DEADLINES if all(
            (row["stopped_clear_progress_mm"] is not None if field == "all" else row[field] is None)
            for row in cases[str(t)].values())]
        last = max(accepted,default=None)
        result[field] = None if last is None else dict(
            latest_ms=last,earlier_than_900_ms=r.START-last,lead_to_baseline_depth_ms=baseline_depth-last)
    return result


def inventory(folder):
    """Validate all eight no-fix sources. Do not count four identical executions as four trials."""
    raw = (folder/"summary.json").read_bytes()
    manifest = json.loads(raw)
    check(manifest["dx"] == r.drive.DX and manifest["source"] == "synthetic" and
          manifest["sent_frames"] == 0, "unexpected fixture")
    cases = {}
    unique = None
    for rival in r.drive.c.ARMS:
        for arm in r.guard.ARMS:
            key = "free_"+rival+"_"+arm
            source = (folder/(key+".json")).read_bytes()
            record = json.loads(source)
            info = manifest["table"][key]
            digest = sha256(source).hexdigest()
            check(record["sent_frames"] == 0 and record["source"] == "synthetic" and
                  (record["release"],record["rival"],record["arm"]) == ("free",rival,arm) and
                  info["sha256"] == digest and info["fixes_ms"] == [] and
                  record["end_reason"] == info["end_reason"] == "camera_depth",
                  "changed no-fix source "+key)
            protocols = {t:prefix(record,t) for t in DEADLINES}
            if unique is None:
                unique = protocols
            check(protocols == unique, "different causal histories in no-fix control")
            cases[key] = dict(sha256=digest,archive_end_ms=info["end_ms"])
    return sha256(raw).hexdigest(),cases,unique


def report(folder=r.ROOT/"matches"):
    manifest,sources,inputs = inventory(folder)
    base = rollout(inputs[r.START],baseline=True)
    plans = {label:{t:rollout(row,mode=label) for t,row in inputs.items()} for label in MODES}
    # The two paths are consulted for scoring only after every stop command
    # and all motion curves have been determined.
    truth = {arm:np.asarray([r.drive.c.path(arm,r.drive.DX,t/1000) for t in range(0,r.END+1,DT)])
             for arm in r.drive.c.ARMS}
    baseline = {arm:score(base,xy) for arm,xy in truth.items()}
    boundary = baseline["continue"]["depth_limit_ms"]
    check(all(row["depth_limit_ms"] == boundary for row in baseline.values()) and
          all(item["archive_end_ms"] == boundary-10 for item in sources.values()),
          "original near-camera exit changed")
    results = {}
    for label,options in plans.items():
        scores = {str(t):{arm:score(run,pos) for arm,pos in truth.items()} for t,run in options.items()}
        results[label] = dict(scores=scores,posthoc_joint=hindsight(scores,boundary),
            posthoc_by_rival={arm:hindsight({t:{arm:row[arm]} for t,row in scores.items()},boundary)
                              for arm in truth})
    return dict(schema="cross_nofix_1",source="synthetic_open_loop",sent_frames=0,
                input_sha256=manifest,sources=sources,deadline_ms=list(DEADLINES),end_ms=r.END,
                min_front_separation_mm=r.DEPTH,
                states={str(t):run["state"] for t,run in plans["nominal"].items()},
                baseline=baseline,profiles=results)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    args = parser.parse_args()
    path = ROOT/"nofix.json"
    check(not args.save or not path.exists(),"refuse overwrite")
    data = report()
    if args.save:
        r.drive.c.write(path,data,False)
    check(data == json.loads(path.read_bytes()),"changed no-fix report")
    for label,group in data["profiles"].items():
        print(label,group["posthoc_joint"])
        for t,row in group["scores"].items():
            s = row["return"]
            print(t,s["free_end_mm"],s["rest_ms"],s["depth_limit_ms"],
                  s["entry328_ms"],s["entry294_ms"],s["min_buffer_mm"])
