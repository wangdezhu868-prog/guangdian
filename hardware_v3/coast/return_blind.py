"""Anonymous incoming-disk decisions in a coupled MuJoCo replay. No hardware.

Every alternative sees the same prefix up to its first decision. After this
one decision the return controller takes no more visual input, so identical
(dispatch, side) keys share exactly one physical rerun. No oracle IDs are
supplied to the selector or the wheel controller.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from time import monotonic

from . import return_field as field, return_target as target, return_view, return_grip

check,stock = field.check,field.stock
ROOT = Path(__file__).resolve().parent
LAYOUTS = ("solo","decoy","graze")
VIEWS = ("all","center_visible","visible")
POLICIES = tuple((v,s) for v in VIEWS for s in target.METHODS)
NAMES = ("hold",)+tuple(v+"_"+s for v,s in POLICIES)
OUT = ROOT/"return_blind.json"


def clutter(layout,control):
    """All added disks are counted as adverse if they enter our goal."""
    check(layout in LAYOUTS,"unregistered clutter")
    if layout=="solo":
        return []
    sign = 1 if control["start_y_offset_mm"]>0 else -1
    # Static closer candidate on the opposite flank and a moving fly-by.
    # No knowledge of these placements is given to the selector.
    if layout=="decoy":
        return [(930.,1000.-sign*105.,0.,0.),(1080.,1000.-sign*310.,-300.,-sign*430.)]
    # Offset just inside one diameter of the free line, so the original
    # incoming disk may glance off this disk before reaching the plate.
    y = control["start_y_offset_mm"]
    y += (control["stop_y_offset_mm"]-y)*80./(1000.-field.sw.probe.STOP)
    return [(920.,1000.+y+sign*60.,0.,0.)]


def observe(rig,car,disks):
    placed = [i for i,p in enumerate(disks) if p is not None]
    points = [disks[i] for i in placed]
    result = rig.observe(car,points)
    return {v:(placed if v=="all" else [placed[i] for i in result[v]]) for v in VIEWS}


def proposals(log,resume,rig,*,lag=85,interval=50,noise=0,policies=POLICIES,extended=()):
    """Sensor emulation, with truth used separately for association diagnostics."""
    check(interval in (50,150) and lag>=0 and type(lag) is int and abs(noise)<=15,"bad clock")
    streams = {v:[] for v in VIEWS}
    identity = {v:{} for v in VIEWS}
    for ms,car,disks in log:
        if (ms-50)%interval:
            continue
        masks = observe(rig,car,disks)
        err = noise*(-1 if ((ms-50)//interval)%2 else 1)
        for v,indices in masks.items():
            points = [(disks[i][0]+err,disks[i][1]-err) for i in indices]
            # Anonymise each exposure *before* creating the selector's input.
            frame = target.Frame.from_centres(ms,ms+lag,car,points[::-1])
            streams[v].append(frame)
            identity[v][ms] = dict(zip(points,indices,strict=True))
    choices = {}
    streams_used = [(v,s,1100.,"") for v,s in policies]
    streams_used += [(v,s,3000.,"long_") for v,s in extended]
    for v,method,limit,prefix in streams_used:
        selector = target.Selector(method,abs(noise),max_x_mm=limit)
        events = [(f.ms,selector.step(f)) for f in streams[v]]
        decision = target.dispatch(events,resume)
        # Record the identity only after the selection. Neither source nor
        # classification results can enter a subsequent frame or request.
        if decision:
            event = decision["proposal"]
            src = identity[v][decision["capture_ms"]][tuple(event["xy"])]
            old = event["previous_xy"]
            switched = old is not None and identity[v][decision["capture_ms"]-interval][tuple(old)]!=src
            label = ["own","incoming"][src] if src<2 else "extra"
        else:
            label,switched = None,False
        choices[prefix+v+"_"+method] = (decision,label,switched)
    visibility = {}
    for v in VIEWS:
        times = [ms for ms,d in identity[v].items() if 1 in d.values()]
        visibility[v] = dict(first=times[0] if times else None,second=times[1] if len(times)>=2 else None)
    return choices,visibility


def result(z):
    statuses = [a["status"] for a in z["extras"]]
    good = z["clean"] and all(status=="never_in" for status in statuses)
    first = min([v[0] for v in z["hits_ms"].values() if v],default=None)
    return dict(strict=good,clean=z["clean"],own=z["own"]["status"],incoming=z["incoming"]["status"],
                extra=statuses,extra_entered=any(v["entered"] for v in z["extras"]),
                unresolved="unresolved" in [*statuses,z["own"]["status"],z["incoming"]["status"]],
                first_ms=first,first_piece=bool(z["hits_ms"]["piece"] and z["hits_ms"]["piece"][0]==first),
                contacts={k:v[0] for k,v in z["contacts_ms"].items() if v},
                final_mm=z["car_final_mm"],back=z["usable_ms"] is not None)


def key_for(cue):
    return "hold" if not cue else str(cue["ms"])+"/"+str(cue["side"])


def simulate(model,rig,control,arm,due,layout,phase=5,grip=None,**camera):
    extras = clutter(layout,control)
    force = None if grip is None else return_grip.build(model,grip)

    def roll(sensor):
        return field.run(model,control,arm,due,extras,sensor,phase,drive_force=force)

    log = []
    initial = roll(lambda t,car,p: log.append((t,car,p)))
    choices,visible = proposals(log,initial["resume_ms"],rig,**camera)
    paths = {"hold":result(initial)}
    votes = {"hold":dict(path="hold",source=None,switched=False)}
    for name,(cue,source,switched) in choices.items():
        key = key_for(cue)
        votes[name] = dict(path=key,source=source,switched=switched)
        if cue is None:
            continue
        votes[name].update(capture=cue["capture_ms"],ready=cue["ready_ms"],command=cue["ms"],
                           side=cue["side"],count=cue["proposal"]["candidates"])
        if key in paths:
            continue
        def sensor(t,car,points):
            if t<=cue["ms"]:
                check(log[t//50-1]==(t,car,points),"different prefix before command")
            return cue["proposal"] if t==cue["capture_ms"] else None
        z = roll(sensor)
        check(z["decision"]==cue and z["resume_ms"]==initial["resume_ms"],"noncausal selection")
        for pair in set(z["contacts_ms"])|set(initial["contacts_ms"]):
            def prior(row):
                return [t for t in row["contacts_ms"].get(pair,[]) if t<cue["ms"]]
            check(prior(z)==prior(initial),"changed contact before command")
        paths[key] = result(z)
    return dict(case=control["case"],lane=control["lane"],start=control["start_sign"],
                stop=control["stop_sign"],due=due,arm=arm,layout=layout,phase=phase,grip=grip,
                spawn=initial["spawn_ms"],resume=initial["resume_ms"],visible=visible,
                paths=paths,votes=votes)


def summarize(rows,names=NAMES):
    out = {}
    for name in names:
        votes = [r["votes"][name] for r in rows]
        pairs = [(r["paths"]["hold"],r["paths"][v["path"]]) for r,v in zip(rows,votes,strict=True)]
        candidates = [b for a,b in pairs]
        out[name] = dict(n=len(rows),success=sum(b["strict"] for b in candidates),
            gained=sum(b["strict"] and not a["strict"] for a,b in pairs),
            lost=sum(a["strict"] and not b["strict"] for a,b in pairs),
            own=sum(b["own"]=="rested_in" for b in candidates),back=sum(b["back"] for b in candidates),
            unresolved=sum(b["unresolved"] for b in candidates),
            admitted=sum(b["extra_entered"] for b in candidates),piece_first=sum(b["first_piece"] for b in candidates),
            incoming_goal=sum(b["incoming"]=="rested_in" for b in candidates),
            both=sum(b["strict"] and b["back"] for b in candidates),
            targets=dict(Counter(v["source"] or "none" for v in votes)),switches=sum(v["switched"] for v in votes),
            early_correct=sum(v["source"]=="incoming" and v["command"]<min(b["first_ms"] or r["due"],r["due"])
                for r,v,b in zip(rows,votes,candidates,strict=True)))
    return out


def sources():
    parent,controls,_ = stock.read()
    archived = json.loads(stock.OUT.read_bytes())
    check(archived["mujoco"]==field.sim.mj.__version__ and archived["mode"]=="stock"
          and archived["duration_ms"]==field.HOLD,"stock protocol changed")
    by_id = {field.m.ref.key(r):r for r in controls["held"]}
    check(len(by_id)==48 and len(archived["rows"]["held_5"])==96,"missing held-out routes")
    return by_id,archived


def compare(r,z):
    baseline = r[z["arm"]]["hold"]
    outcome = z["paths"]["hold"]
    check(all(outcome[k]==baseline[k] for k in ("clean","own","incoming"))
          and baseline["car_final_mm"]==outcome["final_mm"]
          and baseline["recovered"]==outcome["back"],"mismatch with stock reference")


def study(smoke=False):
    inputs,archived = sources()
    model,rig = field.sim.field(),return_view.ReturnView()
    start = monotonic()
    table = []
    for layout in LAYOUTS:
        for r in archived["rows"]["held_5"]:
            k = field.m.ref.key(r)
            if smoke and (k[0]!="center" or k[2:]!=(1,-1) or not k[1].endswith("_top")):
                continue
            for arm in field.m.FACES:
                z = simulate(model,rig,inputs[k],arm,r["due_ms"],layout)
                if layout=="solo":
                    compare(r,z)
                table.append(z)
        print(layout,len(table),"rollouts",sum(len(z["paths"]) for z in table),
              "seconds",round(monotonic()-start,2),flush=True)
    check(len(table)==len(LAYOUTS)*(8 if smoke else 192),"incomplete design")
    summary = {layout:{arm:summarize([r for r in table if r["layout"]==layout and r["arm"]==arm])
                       for arm in field.m.FACES} for layout in LAYOUTS}
    return dict(source="MuJoCo and ideal geometry, no camera images or hardware",sent_frames=0,
                parent_sha256=sha256(stock.OUT.read_bytes()).hexdigest(),mujoco=field.sim.mj.__version__,
                rig=rig.rig,step_ms=field.STEP,period_ms=50,lag_ms=85,offset_ms=field.HOLD,
                summary=summary,rows=table)


def audit(report,out,save):
    if save:
        with out.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,allow_nan=False,separators=(",",":"))
            f.write("\n")
    check(json.loads(out.read_bytes())==report,"replay changed")


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--out",type=Path,default=OUT)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--save",action="store_true")
    group.add_argument("--smoke",action="store_true")
    args = cli.parse_args()
    report = study(args.smoke)
    for layout,arms in report["summary"].items():
        for arm,modes in arms.items():
            print(layout,arm,[(k,v["success"],v["gained"],v["lost"]) for k,v in modes.items()])
    if not args.smoke:
        audit(report,args.out,args.save)
