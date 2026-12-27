"""Close the loop on inward turns uncovered by the open-loop GPU sweep."""
from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
from functools import partial
import gc
import gzip
import json
import math
from pathlib import Path
from time import monotonic

import cv2

from hardware_v3.stop.log import check
from . import quality_release as r, quality_stress as stress

q,p,runs = r.q,r.p,r.runs
ARMS = (*stress.ARMS,"reserve")
ANGLES = (0.,2.5,3.75,5.)
# Budget one policy interval of longitudinal closing at the test speed bound.
# A sensitivity setting only. It says nothing about how long the rival stays lost.
RESERVE = p.c.SPEED*.150


class Reserved(r.Release):
    def decide(self,now,row,cmd,state,rear):
        spent = self.spent
        normal,event = super().decide(now,row,cmd,state,rear)
        if event["action"]=="advance" and event["margin_mm"]<=RESERVE:
            # A rejected tap does not consume that exposure or arm a future clear.
            self.spent,self.clear = spent,False
            return r.ZERO.copy(),dict(event,action="pause",reserve_blocked=True)
        return normal,event


class Car(p.Vehicle):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.brake = Reserved(self.brake.style,"predict",self)


def path(angle,arm,dx,t):
    check(arm=="return" and angle in ANGLES and 0<=t<=p.c.TICKS*.15,"unsupported turn")
    x,y = stress.angled(dx,t,angle)
    point = [p.c.OWN[0]+x,p.c.OWN[1]+y]
    check(147.<point[0]<2853. and 147.<point[1]<1853.,"outside arena")
    return point


@contextmanager
def world(angle,mode):
    check(mode in ARMS,"unknown release mode")
    cls = p.Vehicle if mode=="parent" else Car if mode=="reserve" else partial(r.Trial,variant=mode)
    with p.m.override(p.c,"path",partial(path,angle)),p.m.override(p,"Vehicle",cls):
        yield


def measure(z,k,meta):
    # No 1-D transverse-speed score on a 2-D reversal. Only sampled path, cleared
    # course, command times and actual fixes consumed by the policy are retained.
    runs.identity(z,k,meta["configs"]["near"][0])
    check(z["treatment"]=="near","detector mismatch")
    fixture,car,calls = p.replay(z)
    r.score.audit_tracker(fixture,car,z,pixels=True)
    rel = [[a-b for a,b in zip(p.c.path("return",k[1],i/200),point,strict=True)]
           for i,point in enumerate(car.history)]
    def first(pad):
        return next((5*j for j,(a,b) in enumerate(zip(rel,rel[1:]),1)
                     if p.guard.geo.crosses(a,b,pad)),None)
    near,touch = first(328.),first(294.)
    end = (len(rel)-1)*5
    act = {str(i*150):s["motion"]["guard"] for i,s in enumerate(z["moving_samples"])
           if s["motion"]["guard"]["action"] in ("advance","pause","clear")}
    return dict(end_ms=end,reason=z["end_reason"],guard_ms=near,
                overlap=touch is not None or z["end_reason"]=="contact",
                clear=end==1950 and near is None and touch is None,
                margin=round(min(max(abs(a),abs(b)) for a,b in rel)-328.,3),
                progress=round(300.-math.dist(car.history[-1],r.TARGET),3) if end==1950 else None,
                actions=act,fixes=[e["now_ms"] for e in calls if e["new_fix"]])


def totals(rows):
    summary = {}
    for angle in ANGLES:
        lines = [v for v in rows.values() if v["angle"]==angle]
        report = summary[str(angle)] = {}
        for mode in ARMS:
            values = [line[mode] for line in lines]
            gains = [line[mode]["progress"]-line["parent"]["progress"] for line in lines
                     if line[mode]["clear"] and line["parent"]["clear"]]
            report[mode] = dict(n=len(values),clear=sum(v["clear"] for v in values),
                  advanced=sum(any(a["action"]=="advance" for a in v["actions"].values()) for v in values),
                  overlap=sum(v["overlap"] for v in values),
                  avoid_to_guard=sum(v["parent"]["clear"] and not v[mode]["clear"] for v in lines),
                  min_buffer_mm=min(v["margin"] for v in values),clear_pairs=len(gains),
                  delta_mm=round(sum(gains)/len(gains),3) if gains else None)
    return summary


def run(dest=q.ROOT,generate=False):
    folder = dest/"inward"
    manifest = dest/"matches"/"finished.json"
    main = json.loads(manifest.read_bytes())
    hashes = main.pop("files")
    source = dest/"release"/"summary.json"
    release = json.loads(source.read_bytes())
    check(main==q.protocol(dest) and release["parent"]==runs.digest(manifest)
          and release["script"]==runs.digest(Path(r.__file__)),"parent mismatch")
    meta = dict(parent=runs.digest(source),turn=runs.digest(Path(__file__)),
                stress=runs.digest(Path(stress.__file__)),reserve_mm=RESERVE,angles=list(ANGLES))
    if generate:
        check(not folder.exists(),"fresh path required")
        p.c.write(folder/"protocol.json",meta,False)
    check(json.loads((folder/"protocol.json").read_bytes())==meta,"changed experiment")
    files,rows = {},{}
    start = monotonic()
    with (p.c.closed_loop.models() if generate else nullcontext(None)) as root, q.experiment(dest,"near"):
        for group,k in q.cases():
            name = runs.key(k)
            if group!="held" or k[2]!="return" or name not in release["table"]:
                continue
            source_row = release["table"][name]
            tick = source_row["at_ms"]//150
            check(tick<=4,"prefix reaches past the turn")
            ref = {}
            for angle in ANGLES:
                gc.collect()
                runs.resources()
                line = rows[f"{angle:g}_{name}"] = dict(angle=angle,seed=k[0],dx=k[1])
                for mode in ARMS:
                    with world(angle,mode):
                        if angle==0. and mode!="reserve":
                            parent = mode=="parent"
                            path0 = q.filename(dest/"matches","near",k) if parent else q.filename(dest/"release",mode,k)
                            check(runs.digest(path0)==(hashes if parent else release["files"])[path0.name],"reference drift")
                            z = runs.unpack(path0)
                        else:
                            target = q.filename(folder,f"{angle:g}_{mode}",k)
                            if generate:
                                data = p.record(root,*k)
                                raw = json.dumps(dict(data,treatment="near",variant=mode,angle=angle),
                                                 separators=(",",":"),allow_nan=False).encode()
                                with target.open("xb") as f:
                                    f.write(gzip.compress(raw,compresslevel=5,mtime=0))
                            files[target.name] = runs.digest(target)
                            z = runs.unpack(target)
                            check(z["variant"]==mode and z["angle"]==angle,"wrong angle or controller")
                        if angle==0.:
                            ref[mode] = z
                        else:
                            r.qs.prefix(ref[mode],z)
                        if mode=="parent":
                            baseline = z
                        else:
                            r.equal_start(baseline,z,tick)
                        case = line[mode] = measure(z,k,main)
                        if angle==0. and mode!="reserve":
                            old = source_row[mode]
                            check(old["buffer"]==case["margin"] and old["progress"]==case["progress"] and
                                  old["fixes"]==case["fixes"] and old["clear"]==case["clear"],"nominal disagreement")
                print(name,angle,[line[m]["margin"] for m in ARMS],round(monotonic()-start,1),flush=True)
    target = folder/"summary.json"
    result = dict(meta,source="synthetic",sent_frames=0,files=files,table=rows,totals=totals(rows))
    if generate:
        p.c.write(target,result,False)
    check(json.loads(target.read_bytes())==result,"drift")


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path,nargs="?",default=q.ROOT)
    cli.add_argument("--generate",action="store_true")
    cv2.setNumThreads(1)
    run(**vars(cli.parse_args()))
