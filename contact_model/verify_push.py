"""Matched four-face and friction trials; deterministic inputs, no injected slip noise."""
from collections import defaultdict
from dataclasses import asdict, replace
import argparse
import csv
import json
import math
from pathlib import Path
import random
import statistics

from arena import Car, Piece, RADIUS
from .engine import Arena, Config, pymunk


FACES = ((1,0),(0,1),(-1,0),(0,-1))
PROFILES = {
    "nominal": {},
    "low_plate": {"plate_mu":.15},
    "high_plate": {"plate_mu":.80},
    "low_ground": {"ground_mu":.18},
    "high_ground": {"ground_mu":.55},
}


def coords(u,v,face):
    nx,ny = face
    return 1500+nx*u-ny*v,1000+ny*u+nx*v


def local(x,y,face):
    nx,ny = face
    return (x-1500)*nx+(y-1000)*ny, -(x-1500)*ny+(y-1000)*nx


def formation(layout,seed):
    if layout.startswith("one_"):
        return [(-180.,float(layout.split("_")[1]))]
    if layout=="four_abreast":
        return [(-180.,v) for v in (-108,-36,36,108)]
    if layout=="three_rows":
        rng = random.Random(seed)
        return [(-180+64*row+rng.uniform(-1.,1.),v+rng.uniform(-1.,1.))
                for row in range(3) for v in ((-72,0,72) if row==1 else (-108,-36,36,108))]
    # Use the existing legal 32-disc central shuffle, expressed in one local
    # frame and rotated identically for the four directional replicates.
    from arena import _scatter
    return [(p.x-1500,p.y-1000) for p in _scatter(seed,False)]


def trial(config, points, face, seed, speed=320.):
    game = Arena(seed,config=config)
    game.cars["red"] = Car(*coords(-550,0,face))
    game.cars["white"] = Car(235,200)
    game.pieces = [Piece(i,"red","pawn",*coords(u,v,face)) for i,(u,v) in enumerate(points)]
    game.rebuild()
    target = 550.
    dt = .05
    nx,ny = face
    while game.time < 12:
        u,_ = local(game.cars["red"].x,game.cars["red"].y,face)
        distance = target-u
        if distance <= .5:
            break
        vel = min(speed,4*distance,math.sqrt(2*config.max_accel*distance))
        game.step((nx*vel,ny*vel),(0,0),dt)
    for _ in range(10):
        game.step((0,0),(0,0),dt)
    end_u,end_v = local(game.cars["red"].x,game.cars["red"].y,face)
    front = end_u + (config.car_width if nx else config.car_height)/2
    half_face = (config.car_height if nx else config.car_width)/2
    # Count initial full-width coverage separately from contactable rim pieces.
    core = [i for i,(_,v) in enumerate(points) if abs(v)+RADIUS<=half_face]
    after = [local(p.x,p.y,face) for p in game.pieces]
    def retained(i):
        u,v = after[i]
        return u>=front-1. and abs(v-end_v)<=half_face
    return {
        "n":len(points), "core":len(core),
        "core_retained":sum(retained(i) for i in core),
        "retained":sum(retained(i) for i in range(len(points))),
        "advanced_to_face":sum(u>=front-1 for u,v in after),
        "moved":sum(math.dist(a,b)>2. for a,b in zip(points,after)),
        "mean_side_drift_mm":round(statistics.mean(abs(a[1]-b[1]) for a,b in zip(points,after)),3),
        "mean_forward_mm":round(statistics.mean(b[0]-a[0] for a,b in zip(points,after)),3),
        "car_travel_mm":round(end_u+550,2), "stopped_at_target":abs(target-end_u)<12,
    }


def main():
    out = Path(__file__).resolve().parent/"results"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds",type=int,default=12)
    ap.add_argument("--output",type=Path,default=out)
    args = ap.parse_args()
    if args.seeds<=0:
        ap.error("seeds must be positive")
    base = Config()
    rows = []
    for profile,changes in PROFILES.items():
        cfg = replace(base,**changes)
        layouts = ["one_0","one_100","one_145","one_155","one_165","one_180",
                   "four_abreast","three_rows","random_central"]
        for layout in layouts:
            seeds = range(6100,6100+args.seeds) if layout in ("three_rows","random_central") else [6100]
            for seed in seeds:
                points = formation(layout,seed)
                for i,face in enumerate(FACES):
                    rows.append(dict(profile=profile,layout=layout,seed=seed,face=i,
                                     **trial(cfg,points,face,seed)))
    args.output.mkdir(exist_ok=True,parents=True)
    with (args.output/"push_trials.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["profile"],row["layout"])].append(row)
    summary = {}
    for (profile,layout),rr in grouped.items():
        summary.setdefault(profile,{})[layout] = {
            "trials":len(rr), "total_core":sum(r["core"] for r in rr),
            "total_core_retained":sum(r["core_retained"] for r in rr),
            **{k:round(statistics.mean(r[k] for r in rr),2)
               for k in ("retained","advanced_to_face","moved","mean_forward_mm","mean_side_drift_mm","car_travel_mm")},
            "stopped_at_target":sum(r["stopped_at_target"] for r in rr),
        }
    result = dict(pymunk=pymunk.version,engine=pymunk.chipmunk_version,physics=asdict(base),
                  profiles=PROFILES,seed_start=6100,random_seeds=args.seeds,
                  trials=len(rows),summary=summary)
    (args.output/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(summary["nominal"],indent=2))


if __name__=="__main__":
    main()
