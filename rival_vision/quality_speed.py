"""Paired camera-only speed test at fixed poses, independent of route changes."""
from argparse import ArgumentParser
from collections import defaultdict
import math
from pathlib import Path

import cv2

from hardware_v3.stop.log import check
from . import quality_loop as q
from .quality_score import quantiles
from .scenes import scene

KINDS = ("native","wide","two")
SPEEDS = (-650,-325,0,325,650)
SEEDS = range(8140000,8140048)


def design():
    # Repeat exactly the same last frame within a layout across spacings and speeds.
    for i,seed in enumerate(SEEDS):
        dx = (415,475,535,610)[i%4]
        dy = (-75,0,75)[(i//4)%3]
        yield seed,dx,dy,bool((i//12)%2)


def paired(tracks,frames,poses):
    accepted = {}
    for kind,tr in tracks.items():
        tr.reset()
        for i,(t,rows) in enumerate(frames):
            result = tr.update(rows,poses.get,t+(.025 if i==0 else .085))
            if i==0:
                check(result is None,"no single-frame velocity")
        if result is not None:
            accepted[kind] = result
    check(len(accepted) in (0,len(tracks)),"confirmation gate changed")
    return accepted


def errors(fix,truth,speed):
    # The timed policy clips velocity to +/-900 mm/s before consumption.
    velocity = [min(900.,max(-900.,v)) for v in fix.velocity]
    forecast = [x+.1*v for x,v in zip(fix.xy,velocity,strict=True)]
    end = (truth[0],truth[1]+.1*speed)
    return dict(velocity=round(math.dist(fix.velocity,[0.,speed]),3),
                position=round(math.dist(fix.xy,truth),3),
                hold=round(math.dist(fix.xy,end),3),forecast=round(math.dist(forecast,end),3))


def summary(rows):
    fixes = [r for r in rows if r["estimates"]]
    result = dict(n=len(rows),confirmed=len(fixes),
                  complete=sum(r["complete"] for r in fixes),arms={})
    for kind in KINDS:
        values = [r["estimates"][kind] for r in fixes]
        result["arms"][kind] = {field:quantiles([v[field] for v in values])
                                for field in ("position","velocity","hold","forecast")}
        result["arms"][kind]["over75"] = sum(v["forecast"]>75 for v in values)
    return result


def evaluate(dest=q.ROOT):
    cv2.setNumThreads(1)
    file = dest/"speed.json"
    if file.exists():
        raise FileExistsError(file)
    lenses,planes,centers = q.p.rig()
    tracks = {k:q.velocity_init.make(k,planes,centers) for k in KINDS}
    paths = {"base":q.infer.DEFAULT,"near":dest/"model"}
    models = {k:q.infer.GroundDetector(path,threshold=.45,threads=1) for k,path in paths.items()}
    rig_x,rig_y,_ = centers["front"]
    warp = q.p.c.closed_loop.calibrate.prepare(
        dict(profiles={k:l["profile"] for k,l in lenses.items()},source="synthetic"),
        "front",lenses["front"])
    totals = {}
    rows = {k:[] for k in models}
    for seed,dx,dy,novel in design():
        q.runs.resources()
        cam = {}
        truth = (510.+dx,1000.+dy)

        def exposure(ms,speed):
            t = ms/1000
            x = 450.+300*t
            y = truth[1]-speed*(.2-t)
            key = (ms,y)
            if key not in cam:
                raw,tag = scene(seed,novel,True,(truth[0]-x-rig_x,y-1000.-rig_y,0.))
                image = cv2.remap(raw,*warp,cv2.INTER_LINEAR)
                cam[key] = (t,(x,1000.,0.),bool(tag[0]),
                            {k:m.detect(image,"front",t) for k,m in models.items()})
            return cam[key]

        for gap_ms in (50,150):
            for speed in SPEEDS:
                f = (exposure(200-gap_ms,speed),exposure(200,speed))
                poses = {t:pose for t,pose,_,_ in f}
                for k in models:
                    estimates = paired(tracks,[(t,r[k]) for t,_,_,r in f],poses)
                    rows[k].append(dict(seed=seed,speed=speed,gap=gap_ms,complete=all(e[2] for e in f),
                                        estimates={name:errors(v,truth,speed) for name,v in estimates.items()}))
    common = [bool(a["estimates"] and b["estimates"])
              for a,b in zip(rows["base"],rows["near"],strict=True)]
    for k,group in rows.items():
        by = defaultdict(list)
        for r in group:
            by["all"].append(r)
            by[str(r["gap"])].append(r)
            by["speed_"+str(abs(r["speed"]))].append(r)
            by["full" if r["complete"] else "partial"].append(r)
        by["shared"] = [row for row,keep in zip(group,common,strict=True) if keep]
        totals[k] = {key:summary(batch) for key,batch in by.items()}
        print(k,totals[k]["all"],flush=True)
    q.p.c.write(file,dict(models={k:q.runs.digest(path/"foot.onnx") for k,path in paths.items()},
                 script=q.runs.digest(Path(__file__)),source="synthetic, two exposures per trial",
                 velocity=q.runs.digest(Path(q.velocity_init.__file__)),
                 tracker=q.runs.digest(q.runs.HOME/"hardware_v3/rival/tracker.py"),
                 quantiles=["p50","p95"],totals=totals,rows=rows),False)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dest",type=Path,nargs="?",default=q.ROOT)
    evaluate(**vars(cli.parse_args()))
