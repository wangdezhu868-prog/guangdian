"""Audit pixels, physical histories and the information available to the planner."""
from argparse import ArgumentParser
from collections import defaultdict
import json
import math
from pathlib import Path

import cv2
import numpy as np

from hardware_v3.stop.log import check
from . import quality_loop as q
from . import cross_probe_score as score

p, runs = q.p, q.runs


def quantiles(values):
    return np.round(np.percentile(values,[50,95]),3).tolist() if values else None


def errors(fix, rival, dx, at_ms):
    t = fix["time_s"]
    v = p.c.transverse_speed(rival,t)
    delay = at_ms/1000-t
    current = p.c.path(rival,dx,at_ms/1000)
    pred = [x+delay*max(-900.,min(900.,a)) for x,a in zip(fix["xy"],fix["velocity"],strict=True)]
    return [round(x,3) for x in (math.dist(fix["xy"],p.c.path(rival,dx,t)),
            math.dist(fix["velocity"],(0.,v)),math.dist(fix["xy"],current),math.dist(pred,current))]


class Evidence:
    """Audit-only buffer. Never forwards an unpaired exposure to the actor."""
    def __init__(self):
        self.last_main = self.extra = None

    def observe(self, stamp, ready, fix, hits, paired):
        if hits < 2:
            self.last_main = self.extra = None
        if fix is None:
            return
        check(hits>=2 and stamp==round(fix.time_s*1000) and stamp<=ready,"unconfirmed or retimed fix")
        if paired:
            self.last_main, self.extra = stamp, None
        elif self.last_main is not None and self.last_main<stamp:
            self.extra = (stamp,ready,vars(fix))

    def recent(self, now):
        if self.extra is not None:
            stamp, ready, fix = self.extra
            if ready<=now and 0<now-stamp<300:
                return fix
        return None


def candidate(extra, turn, car, now, speed, body, last):
    """Use Guard's existing outward, swept-path and brake checks on a newer fix."""
    gate = p.guard.Guard("tap")
    gate.fix = extra
    event = dict(margin_mm=None,eligible=False)
    age = now-round(1000*extra["time_s"])
    check(0<age<300,"invalid probe age")
    action = gate.candidate(turn,car,age,speed,body,last,event)
    return dict(age_ms=age,command=action,**event)


def audit(z,k,option,meta):
    # Audit by replaying the exact tracker order. Extract the second channel only
    # after an accepted update, never from a box or a propagated prediction.
    evidence = Evidence()
    available = {}
    factory = score.RivalTracker

    def audited(*args,**kwargs):
        tracker = factory(*args,**kwargs)
        update = tracker.update

        def handle(rows,pose_at,now):
            fix = update(rows,pose_at,now)
            ready = round(now*1000)
            paired = ready%150==135
            check(paired or ready%150 in (5,25),"unknown exposure")
            stamp = ready-(85 if paired else 55 if ready%150==5 else 25)
            evidence.observe(stamp,ready,fix,tracker.hits,paired)
            if paired:
                available[ready+15] = evidence.recent(ready+15)
            return fix

        tracker.update = handle
        return tracker

    with p.m.override(score,"RivalTracker",audited):
        result = q.verify(z,k,option,meta)
    route = p.guard.route
    screens = []
    observed = {e["at_ms"]:e for e in result["fixes"]}
    for j,sample in enumerate(z["moving_samples"]):
        now = 150*j
        row,cmd = z["rows"][j], sample["cmd"]
        item = row["policy_execution"]
        if item is None or z["rival"]=="absent":
            continue
        if now in observed:
            fix = row["observation"]["fix"]
            measured = errors(fix,z["rival"],z["dx"],now)
            check(measured[:2]==[observed[now]["position_error_mm"],observed[now]["velocity_error_mm_s"]],
                  "disagreement on published error")
            observed[now].update(hold_mm=measured[2],extrap_mm=measured[3])
            continue
        if item["execute"]["active_skill"]!=8 or cmd["action"] in ("stop","hold_goal"):
            continue
        car,kin = route.inputs(item,0)
        if kin[0]<0:
            continue
        turn = route.locked_route(item,0,car,kin,request=[cmd["vx_m_s"],cmd["vy_m_s"]])
        if not turn or not turn["local_detour"] or not turn["request_matches_local"]:
            continue
        event = dict(at_ms=now,waypoint=turn["target_mm"],age_ms=round(1000*kin[4]),
                     guard=sample["motion"]["guard"]["action"],probe=None)
        extra = available.get(now)
        if extra is not None:
            prev = z["moving_samples"][j-1]["motion"]
            vx, vy = prev["field_targets_mm_s"][-1]
            event["probe"] = candidate(extra,turn,car,now,sample["motion"]["initial_m_s"],
                                       [vx/1000,-vy/1000],prev["sampled_body"][-1])
        # Counterfactual label only, after admission. Do not supply to candidate.
        xy = p.c.path(z["rival"],z["dx"],now/1000)
        ref = route.locked_route(item,0,car,kin,ref_xy=xy)
        event["detour_only_on_estimate"] = not ref["reference"]["would_detour"]
        screens.append(event)
    result["history_detours"] = screens
    return result


def summarize(rows):
    summary = score.summarize(rows)
    fixes = [f for r in rows for f in r["fixes"] if f["complete"] is not None]
    events = [e for r in rows for e in r["history_detours"]]
    for key in ("position_error_mm","velocity_error_mm_s","hold_mm","extrap_mm"):
        summary[key] = quantiles([f[key] for f in fixes])
    summary.update(useful75=sum(f["position_error_mm"]<=75 for f in fixes),
                   good75_full=sum(f["complete"] and f["position_error_mm"]<=75 for f in fixes),
                   history=len(events),only_estimate=sum(e["detour_only_on_estimate"] for e in events),
                   with_extra=sum(e["probe"] is not None for e in events),
                   passed_geometry=sum(e["probe"]["eligible"] for e in events if e["probe"]),
                   unbraked=sum(e["probe"]["eligible"] for e in events if e["probe"] and e["guard"]=="native"),
                   probe_cases=sum(any(e["probe"] and e["probe"]["eligible"] and e["guard"]=="native"
                                       for e in r["history_detours"]) for r in rows))
    return summary


def prefix(a,b):
    score.compare(a,b,4)
    def extras(z):
        return [e for e in z["extra"] if e["ready_ns"]<=600*p.m.MS]
    check(extras(a)==extras(b),"different intermediate observations before turn")


def report(dest=q.ROOT):
    folder = dest/"matches"
    meta = q.protocol(dest)
    manifest = json.loads((folder/"finished.json").read_bytes())
    hashes = manifest.pop("files")
    check(manifest==meta==json.loads((folder/"protocol.json").read_bytes()),"protocol drift")
    check(set(hashes)=={q.filename(folder,opt,k).name for opt in q.OPTIONS for _,k in q.cases()},
          "unpaired design")
    totals,table = {},{}
    for opt in q.OPTIONS:
        groups = defaultdict(list)
        first = None
        with q.experiment(dest,opt):
            for i,(group,k) in enumerate(q.cases()):
                path = q.filename(folder,opt,k)
                check(hashes[path.name]==runs.digest(path),"trace drift")
                z = runs.unpack(path)
                if k[2]=="continue":
                    first = z
                elif k[2]=="return":
                    prefix(first,z)
                    first = None
                case = audit(z,k,opt,meta)
                table.setdefault(runs.key(k),{})[opt] = case
                groups[group].append(case)
                if group=="held":
                    groups[k[2]].append(case)
                if i%10==0:
                    runs.resources()
        totals[opt] = {name:summarize(rows) for name,rows in groups.items()}
        t = totals[opt]["held"]
        print(opt,{k:t[k] for k in ("confirmed","total_fixes","clipped","complete_clear","touch",
                                  "velocity_error_mm_s","extrap_mm","history","only_estimate","with_extra","unbraked")},
              flush=True)
    return dict(manifest=runs.digest(folder/"finished.json"),script=runs.digest(Path(__file__)),
                source="synthetic",sent_frames=0,
                quantiles=["p50","p95"],totals=totals,table=table)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path,nargs="?",default=q.ROOT)
    cli.add_argument("--save",action="store_true")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    results = report(args.dest)
    path = args.dest/"score.json"
    if args.save:
        p.c.write(path,results,False)
    check(results==json.loads(path.read_bytes()),"quality score drift")
