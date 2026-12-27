"""New-layout A/B/C for wall-bound versus recoverable staging. Use the same controllers."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
import json
from pathlib import Path
import math

import numpy as np
from arena import Car, Piece, RADIUS
from contact_model import Arena, Config
from policy_lab.league import play


def controlled_transfer(clearance):
    """One disk, full stops, open-loop cardinal strokes, stationary distant opponent."""
    w=Arena(config=Config())
    w.cars={"red":Car(1500,1280),"white":Car(2760,1670)}
    w.pieces=[Piece(0,"red","pawn",1500,1000)]
    w.rebuild()
    r=w.cars["red"]
    p=w.pieces[0]
    half=w.config.car_height/2
    def drive(target):
        deadline=w.time+11
        while w.time<deadline:
            dx,dy=target[0]-r.x,target[1]-r.y
            dist=math.hypot(dx,dy)
            if dist<3:
                break
            speed=min(380.,math.sqrt(2*1000*max(dist-1.,.1)),dist/.04)
            w.step((speed*dx/dist,speed*dy/dist),(0,0),.04)
        for _ in range(15):
            w.step((0,0),(0,0),.04)
        if math.dist((r.x,r.y),target)>12:
            raise ValueError(f"waypoint not reached {target}, got {(r.x,r.y)}")

    drive((1500,clearance+half+RADIUS))
    after_stage=(p.x,p.y)
    drive((1900,r.y))
    lane_y=max(half,p.y)
    drive((1900,lane_y))
    drive((200+w.config.car_width/2+RADIUS,lane_y))
    after_wall=(p.x,p.y)
    staging_y=p.y-half-RADIUS-42
    # Car must fit between disk and wall to push in +y.
    feasible=staging_y>=half
    if feasible:
        x=p.x
        drive((r.x+190,r.y))
        drive((r.x,staging_y))
        drive((x,staging_y))
        drive((x,1000-half-RADIUS))
    return dict(nominal_clearance=clearance,after_first_push=after_stage,after_horizontal=after_wall,
                behind_center_y=staging_y,legal_return=feasible,red_score=w.score()[0],
                final_piece=(p.x,p.y),elapsed=w.time)


def summarize(rows):
    seeds=sorted({r["seed"] for r in rows})
    rng=np.random.default_rng(8917)
    sample=rng.integers(len(seeds),size=(4000,len(seeds)))
    result={}
    for candidate,opponent in (("stage","direct"),("stage","wall"),("wall","direct")):
        margins=[]
        for s in seeds:
            games=[r for r in rows if r["seed"]==s and
                   {r["red_opening"],r["white_opening"]}=={candidate,opponent}]
            if len(games)!=2:
                raise ValueError("incomplete paired crossover")
            m=[(float(r["red_score"])-float(r["white_score"]))*(1 if r["red_opening"]==candidate else -1)
               for r in games]
            margins.append(m)
        m=np.array(margins)
        res=m.mean(axis=1)
        result[f"{candidate}_vs_{opponent}"]=dict(mean=float(res.mean()),
            seed_interval=np.quantile(res[sample].mean(axis=1),[.025,.975]).tolist(),
            wins=int(np.sum(m>0)),draws=int(np.sum(m==0)),losses=int(np.sum(m<0)))
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seeds",type=int,default=32)
    ap.add_argument("--first-seed",type=int,default=4800)
    ap.add_argument("--workers",type=int,default=12)
    ap.add_argument("--directory",type=Path,default=Path(__file__).parent/"results")
    args=ap.parse_args()
    if min(args.seeds,args.workers)<1:
        ap.error("Positive seeds and workers required")
    args.directory.mkdir(exist_ok=True,parents=True)
    jobs=[("stage",s,"local",r,w) for s in range(args.first_seed,args.first_seed+args.seeds)
          for r,w in permutations(("direct","wall","stage"),2)]
    rows=[]
    with ProcessPoolExecutor(args.workers) as pool,(args.directory/"staging.csv").open(
            "w",encoding="utf8",newline="") as f:
        for row in pool.map(play,jobs):
            if not rows:
                writer=csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
    result=dict(seeds=args.seeds,first_seed=args.first_seed,games=len(rows),opponents=summarize(rows),
                controlled=[controlled_transfer(z) for z in (RADIUS+10,400.)])
    (args.directory/"staging.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result))


if __name__=="__main__":
    main()
