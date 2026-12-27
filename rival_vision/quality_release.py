"""Replay brief alternatives to local lateral steering on an old scout observation."""
from argparse import ArgumentParser
from contextlib import nullcontext
import gc
import gzip
import json
from pathlib import Path
from time import monotonic

import cv2

from hardware_v3.stop.log import check
from . import quality_loop as q, quality_score as qs

p,runs,score = q.p,q.runs,q.score
MODES = ("pause","tap","predict")
ZERO = dict(action="stop",vx_m_s=0.,vy_m_s=0.)
TARGET = [750.,1000.]


def detour(row,cmd,event):
    # Only the initial +X scout. Planning, chess logic and new fixes have priority.
    ex = row["policy_execution"]
    age = event["age_ms"]
    if (event["action"]!="native" or age is None or not 100<age<450 or not ex
            or ex["execute"]["active_skill"]!=8 or (row["policy_use"] or {}).get("fix")
            or cmd["action"] in ("stop","hold_goal")):
        return None
    route = p.guard.route
    car,kin = route.inputs(ex,0)
    if kin[0]<0:
        return None
    turn = route.locked_route(ex,0,car,kin,request=[cmd["vx_m_s"],cmd["vy_m_s"]])
    if (turn and turn["target_mm"]==TARGET and turn["local_detour"]
            and turn["request_matches_local"]):
        return turn,car,kin
    return None


class Release(p.Brake):
    """A single, explicitly cleared step per confirmed exposure. Never bypass stale stop."""
    def __init__(self,style,mode,vehicle):
        super().__init__(style)
        check(style=="stale" and mode in MODES,"watch only")
        self.mode,self.vehicle = mode,vehicle
        self.fix = self.spent = None
        self.clear = False

    def decide(self,now,row,cmd,state,rear):
        normal,event = super().decide(now,row,cmd,state,rear)
        if (row["policy_use"] or {}).get("fix"):
            self.fix = row["observation"]["fix"]
        if self.clear:
            self.clear = False
            if event["action"]=="native":
                return ZERO.copy(),dict(event,action="clear")
        item = detour(row,cmd,event)
        if item is None:
            return normal,event
        turn,car,kin = item
        check(self.last==round(1000*self.fix["time_s"]),"wrong last main confirmation")
        event = dict(event,action="pause",eligible=False,margin_mm=None,predicted_detour=None)
        if self.mode=="pause" or self.spent==self.last:
            return ZERO.copy(),event
        vehicle = self.vehicle
        gate = p.guard.Guard("tap")
        gate.fix = self.fix
        age = event["age_ms"]
        direct = gate.candidate(turn,car,age,vehicle.v,vehicle.body,vehicle.applied[-1],event)
        if direct is None:
            return ZERO.copy(),event
        if self.mode=="predict":
            # Substitute a clipped constant-velocity projection in a *copy* of
            # the local executor. Its output never replaces the live planner state.
            velocity = [min(900.,max(-900.,u)) for u in self.fix["velocity"]]
            point = p.guard.geo.add(self.fix["xy"],velocity,age/1000.)
            projected = p.guard.route.locked_route(row["policy_execution"],0,car,[*point,0.,0.,0.])
            event["predicted_detour"] = projected["local_detour"]
            if event["predicted_detour"]:
                return ZERO.copy(),event
        self.clear,self.spent = True,self.last
        return dict(cmd,vx_m_s=direct[0],vy_m_s=direct[1]),dict(event,action="advance")


class Trial(p.Vehicle):
    def __init__(self,*args,variant,**kwargs):
        super().__init__(*args,**kwargs)
        self.brake = Release(self.brake.style,variant,self)


def first_tick(z):
    for j,s in enumerate(z["moving_samples"]):
        if detour(z["rows"][j],s["cmd"],s["motion"]["guard"]) is not None:
            return j
    return None


def equal_start(parent,trial,tick):
    score.compare(parent,trial,tick)
    check(parent["moving_samples"][tick]["cmd"]==trial["moving_samples"][tick]["cmd"],"different request")
    for key in ("initial_m_s","odom_mm"):
        check(parent["moving_samples"][tick]["motion"][key]==trial["moving_samples"][tick]["motion"][key],
              "different initial motion")
    def ready(z):
        return [e for e in z["extra"] if e["ready_ns"]<=tick*150*p.m.MS]
    check(ready(parent)==ready(trial),"different front evidence")
    check(trial["moving_samples"][tick]["motion"]["guard"]["action"] in ("pause","advance"),
          "missing intervention")


def extract(z,case):
    actions = {}
    for j,s in enumerate(z["moving_samples"]):
        g = s["motion"]["guard"]
        if g["action"] in ("pause","advance","clear"):
            actions[j*150] = g
    return dict(progress=case["progress_end_mm"],clear=case["complete_clear"],buffer=case["buffer_mm"],
                reason=case["reason"],contact=case["first_294_ms"] is not None or case["reason"]=="contact",
                dxdy=case["end_offset_mm"],fixes=[f["at_ms"] for f in case["fixes"]],
                actions={str(k):v for k,v in actions.items()})


def summarize(table):
    result = {}
    for group in ("held","other","all"):
        cases = [v for v in table.values() if group=="all" or (v["group"]=="held")== (group=="held")]
        result[group] = {}
        for mode in ("parent",*MODES):
            rows = [r[mode] for r in cases]
            paired = [round(r[mode]["progress"]-r["parent"]["progress"],3)
                      for r in cases if None not in (r[mode]["progress"],r["parent"]["progress"])]
            result[group][mode] = dict(n=len(rows),clear=sum(v["clear"] for v in rows),
                contacts=sum(v["contact"] for v in rows),worst=min((v["buffer"] for v in rows),default=None),
                advanced=sum(any(a["action"]=="advance" for a in v["actions"].values()) for v in rows),
                end_pairs=len(paired),mean_delta_mm=round(sum(paired)/len(paired),3) if paired else None,
                better=sum(e>0 for e in paired),worse=sum(e<0 for e in paired),
                new_losses=sum(r["parent"]["clear"] and not r[mode]["clear"] for r in cases),
                extra_fixes=sum(len(r[mode]["fixes"])-len(r["parent"]["fixes"]) for r in cases))
    return result


def run(dest=q.ROOT,generate=False):
    from functools import partial
    folder = dest/"release"
    manifest = dest/"matches"/"finished.json"
    source = json.loads(manifest.read_bytes())
    records = source.pop("files")
    check(source==q.protocol(dest),"parent drift")
    meta = dict(parent=runs.digest(manifest),script=runs.digest(Path(__file__)),options=list(MODES))
    if generate:
        check(not folder.exists(),"use a fresh output directory")
        p.c.write(folder/"protocol.json",meta,False)
    check(json.loads((folder/"protocol.json").read_bytes())==meta,"changed release design")
    table,files,unchanged = {},{},[]
    start = monotonic()
    with (p.c.closed_loop.models() if generate else nullcontext(None)) as root, q.experiment(dest,"near"):
        previous = {}
        for group,k in q.cases():
            name = runs.key(k)
            path = q.filename(dest/"matches","near",k)
            check(runs.digest(path)==records[path.name],"changed baseline")
            original = runs.unpack(path)
            runs.identity(original,k,source["configs"]["near"][0])
            tick = first_tick(original)
            if tick is None:
                unchanged.append(name)
                continue
            gc.collect()
            runs.resources()
            case = q.verify(original,k,"near",source)
            row = table[name] = dict(group=group,at_ms=150*tick,parent=extract(original,case))
            for mode in MODES:
                with p.m.override(p,"Vehicle",partial(Trial,variant=mode)):
                    target = q.filename(folder,mode,k)
                    if generate:
                        data = p.record(root,*k)
                        raw = json.dumps(dict(data,treatment="near",variant=mode),
                                         separators=(",",":"),allow_nan=False).encode()
                        with target.open("xb") as f:
                            f.write(gzip.compress(raw,compresslevel=5,mtime=0))
                    files[target.name] = runs.digest(target)
                    z = runs.unpack(target)
                    check(z["variant"]==mode,"wrong arm")
                    equal_start(original,z,tick)
                    row[mode] = extract(z,q.verify(z,k,"near",source))
                    key = (*k[:2],mode,k[4])
                    if k[2]=="continue":
                        previous[key] = z
                    elif k[2]=="return" and key in previous:
                        qs.prefix(previous.pop(key),z)
            print(name,150*tick,[row[m]["progress"] for m in ("parent",*MODES)],
                  round(monotonic()-start,1),flush=True)
    report = dict(meta,files=files,sent_frames=0,unchanged=unchanged,table=table,totals=summarize(table))
    out = folder/"summary.json"
    if generate:
        p.c.write(out,report,False)
    check(json.loads(out.read_bytes())==report,"release replay drift")
    print(report["totals"]["held"])


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path,nargs="?",default=q.ROOT)
    cli.add_argument("--generate",action="store_true")
    cv2.setNumThreads(1)
    run(**vars(cli.parse_args()))
