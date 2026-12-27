"""Paired, color-balanced opening-policy league. Outputs regulation results per game."""
import argparse
import csv
import itertools
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from arena import Arena, Config
from strategy import Controller, OTHER, POLICIES, rank_sweeps


PROFILES = {
    "baseline": {},
    "narrow": dict(car_width=190.,car_height=190.),
    "slow": dict(max_speed=400.,max_accel=950.)
}


def one_match(job):
    profile, seed, red, white = job
    # Every policy plays each side on the same unchanged layout. Odd seeds
    # also rotate/swap the entire initial board for a second layout convention.
    a = Arena(seed,mirror=bool(seed%2),config=Config(**PROFILES[profile]))
    controllers = [Controller("red",red), Controller("white",white)]
    early = (0,0)
    early_seen = False
    idle = [0,0]
    first_goal = None
    while not a.finished:
        commands = [c.control(a) for c in controllers]
        a.step(*commands)
        for i,c in enumerate(controllers):
            idle[i] += int(c.plan is not None and c.plan["action"]=="observe")
        if first_goal is None or (not early_seen and a.time>=10):
            s=a.score()
            if s!=(0,0) and first_goal is None:
                first_goal=round(a.time,3)
            if not early_seen and a.time>=10:
                early,early_seen=s,True
    rs,ws=a.score()
    return dict(profile=profile,seed=seed,mirror=int(bool(seed%2)),red=red,white=white,
                red_opening=controllers[0].first_action,white_opening=controllers[1].first_action,
                red_10s=early[0],white_10s=early[1],red_final=rs,white_final=ws,
                first_score_s=first_goal,red_observe_s=round(idle[0]*a.config.dt,2),
                white_observe_s=round(idle[1]*a.config.dt,2),mutual_resets=a.resets)


def interval(values, rng):
    vals=np.array(values)
    means = np.mean(rng.choice(vals,(2000,len(vals)),replace=True),axis=1)
    return [round(float(z),2) for z in np.quantile(means,[.025,.975])]


def summarize(rows):
    rng = np.random.default_rng(20261127)
    output = {}
    for profile in PROFILES:
        group = [r for r in rows if r["profile"]==profile]
        if not group:
            continue
        stats = {}
        matrix = {}
        for policy in POLICIES:
            by_seed = defaultdict(list)
            by_opp = defaultdict(list)
            outcomes = Counter()
            net10 = []
            opening = Counter()
            for r in group:
                for side, other in (("red","white"),("white","red")):
                    if r[side]!=policy:
                        continue
                    diff=r[side+"_final"]-r[other+"_final"]
                    net10.append(r[side+"_10s"]-r[other+"_10s"])
                    by_seed[r["seed"]].append(diff)
                    by_opp[r[other]].append(diff)
                    outcomes["win" if diff>0 else "loss" if diff<0 else "tie"]+=1
                    opening[r[side+"_opening"]]+=1
            means=[np.mean(v) for v in by_seed.values()]
            total=sum(outcomes.values())
            stats[policy]=dict(games_as_side=total,
                               mean_margin=round(float(np.mean(means)),2),
                               mean_margin_10s=round(float(np.mean(net10)),2),
                               seed_cluster_interval=interval(means,rng),
                               outcomes=dict(outcomes),openings=dict(opening))
            matrix[policy]={p:round(float(np.mean(v)),2) for p,v in by_opp.items()}
        output[profile]=dict(unique_matches=len(group), seeds=sorted({r["seed"] for r in group}),
                             scoreless_final=sum(r["red_final"]==r["white_final"]==0 for r in group),
                             regulation_draws=sum(r["red_final"]==r["white_final"] for r in group),
                             settings=PROFILES[profile], policies=stats, head_to_head_margin=matrix)
    return output


def audit_opening_strokes(directory, first_seed, count):
    """Execute each of the best three predicted strips against the same static opponent."""
    from analyze_frame import rollout
    records=[]
    groups=[]
    refined=[]
    for seed in range(first_seed,first_seed+count):
        for team in OTHER:
            base=Arena(seed,mirror=bool(seed%2))
            car,other=base.cars[team],base.cars[OTHER[team]]
            pos=(car.x,car.y)
            plans=rank_sweeps(base.pieces,team,pos,(other.x,other.y),base.config,top=3)
            realized=[]
            priorities=[]
            scene=[vars(p).copy() for p in base.pieces]
            for rank,plan in enumerate(plans,1):
                preview=rollout(scene,team,pos,(other.x,other.y),plan,base.config,120.)
                priorities.append((preview["margin_delta"],preview["own_progress_point_mm"],-preview["seconds"]))
                a=Arena(seed,mirror=bool(seed%2))
                cfg=a.config
                car=a.cars[team]
                route=plan["route"]
                waypoint=0
                while waypoint<len(route) and a.time<plan["eta_s"]*1.8+.6:
                    dx,dy=route[waypoint][0]-car.x,route[waypoint][1]-car.y
                    d=math.hypot(dx,dy)
                    if d<30:
                        waypoint+=1
                        continue
                    v=min(cfg.max_speed, math.sqrt(2*cfg.max_accel*max(d-12,1)), d/cfg.dt)
                    command=(v*dx/d,v*dy/d)
                    a.step(command if team=="red" else (0,0), command if team=="white" else (0,0))
                for _ in range(5):
                    a.step((0,0),(0,0))
                rs,ws=a.score()
                actual=(rs-ws)*(1 if team=="red" else -1)
                predicted=plan["expected_own_delta"]-plan["expected_opp_delta"]
                records.append(dict(seed=seed,team=team,rank=rank,
                    predicted_margin=round(predicted,3),realized_margin=actual,
                    preview_margin=preview["margin_delta"],
                    swept_count=len(plan["piece_ids"]),waypoints_completed=int(waypoint==len(route))))
                realized.append(actual)
            groups.append(realized)
            refined.append(realized[max(range(len(plans)),key=lambda i:priorities[i])])
    directory.mkdir(exist_ok=True,parents=True)
    with (directory/"sweep_audit.csv").open("w",newline="",encoding="utf-8") as f:
        out=csv.DictWriter(f,fieldnames=records[0])
        out.writeheader()
        out.writerows(records)
    first=[r for r in records if r["rank"]==1]
    metrics=dict(scenes=len(groups),strokes=len(records),
                 top1_positive=sum(g[0]>0 for g in groups),
                 top1_matches_best_of_tested=sum(g[0]==max(g) for g in groups),
                 top1_mean_realized=round(float(np.mean([g[0] for g in groups])),2),
                 top1_mean_predicted=round(float(np.mean([r["predicted_margin"] for r in first])),2),
                 mean_regret_vs_best_of_tested=round(float(np.mean([max(g)-g[0] for g in groups])),2),
                 refined_top1_positive=sum(v>0 for v in refined),
                 refined_top1_matches_best_of_tested=sum(s==max(g) for s,g in zip(refined,groups)),
                 refined_mean_realized=round(float(np.mean(refined)),2),
                 refined_mean_regret=round(float(np.mean([max(g)-s for s,g in zip(refined,groups)])),2))
    (directory/"sweep_audit.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps(metrics,indent=2))


def main():
    ap=argparse.ArgumentParser(description="同一棋阵固定，所有策略两两换边的开局联赛")
    ap.add_argument("--seeds",type=int,default=24,help="主场景棋阵数")
    ap.add_argument("--sensitivity-seeds",type=int,default=8,help="每个敏感性场景棋阵数")
    ap.add_argument("--profiles",nargs="+",choices=PROFILES,default=list(PROFILES))
    ap.add_argument("--first-seed",type=int,default=1000)
    ap.add_argument("--audit-strokes",action="store_true",help="单独执行前三条候选推道，检查排序与得分误差")
    ap.add_argument("--workers",type=int,default=min(6,os.cpu_count() or 1))
    ap.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"results")
    args=ap.parse_args()
    if min(args.workers,args.seeds,args.sensitivity_seeds)<1:
        ap.error("实验规模和进程数必须为正整数")
    if args.audit_strokes:
        audit_opening_strokes(args.output,args.first_seed,args.seeds)
        return
    jobs=[]
    for profile in args.profiles:
        count=args.seeds if profile=="baseline" else args.sensitivity_seeds
        for seed in range(args.first_seed,args.first_seed+count):
            jobs.extend((profile,seed,r,w) for r,w in itertools.product(POLICIES,repeat=2))
    args.output.mkdir(exist_ok=True,parents=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(one_match,jobs,chunksize=2):
            rows.append(row)
            if len(rows)%100==0:
                print(f"{len(rows)}/{len(jobs)}",flush=True)
    with (args.output/"matches.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report=summarize(rows)
    (args.output/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:{p:v["mean_margin"] for p,v in data["policies"].items()}
                      for k,data in report.items()},indent=2))


if __name__=="__main__":
    main()
