"""Matched-layout regulation and golden-goal games; screen first, then confirm."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np

from arena import HEIGHT, RADIUS, TEAMS, WIDTH
from contact_model import Arena, Config
from perception import LocalObserver
from policy_lab.controller import Controller

OUT = Path(__file__).with_name("results")
ROOT = Path(__file__).resolve().parents[1]
BASE = ("direct","raid","scatter","wall")
NEW = ("poach","intercept","sweep","lock")
STARTS = {"screen":8200,"confirm":9200,"stress":10200}
COUNTS = {"screen":8,"confirm":20,"stress":8}


def controller(team, strategy):
    if strategy in BASE:
        return Controller(team,strategy)
    from win_lab.tactics import make_controller
    return make_controller(team,strategy)


@lru_cache(maxsize=2)
def implementation_hash(new):
    files = ["arena.py","contact_model/engine.py","vision/tracking.py","perception.py",
             "policy_lab/controller.py","win_lab/league.py"]
    if new:
        files.append("win_lab/tactics.py")
    h = hashlib.sha256()
    for name in files:
        h.update((ROOT/name).read_bytes())
    return h.hexdigest()


def period(seed, red, white, config, golden):
    world = Arena(seed=seed,mirror=bool(seed%2),config=config,golden=golden)
    players = [controller("red",red),controller("white",white)]
    observers = [LocalObserver(team,(seed+1)*137+i) for i,team in enumerate(TEAMS)]
    edge={"checkpoints":{},"max_long":0,"max_any":0}
    deadlines=iter((30.,60.,120.))
    upcoming=next(deadlines)
    gate=RADIUS*3  # At most one disc diameter of clearance to the wall.
    while not world.finished:
        commands = [p.control(o.observe(world)) for p,o in zip(players,observers)]
        world.step(*commands)
        if not golden:
            long=[p for p in world.pieces if p.y<=gate or p.y>=HEIGHT-gate]
            any_count=sum(p.x<=gate or p.x>=WIDTH-gate or p.y<=gate or p.y>=HEIGHT-gate
                          for p in world.pieces)
            edge["max_long"]=max(edge["max_long"],len(long))
            edge["max_any"]=max(edge["max_any"],any_count)
            if upcoming is not None and world.time+1e-8>=upcoming:
                edge["checkpoints"][int(upcoming)]={"long_count":len(long),"any_count":any_count,
                    **{f"{t}_value":sum(p.value for p in long if p.team==t) for t in TEAMS}}
                upcoming=next(deadlines,None)
    counts = [json.dumps(getattr(p,"completed",{}),sort_keys=True,separators=(",",":")) for p in players]
    return world.score(),world.golden_event,round(world.time,4),world.resets,counts,edge


def play(job):
    phase,seed,red,white = job
    cfg = replace(Config(),plate_mu=.15) if phase=="stress" else Config()
    (r,w),_,seconds,resets,counts,edge = period(seed,red,white,cfg,False)
    if seconds!=120.:
        raise RuntimeError("Incomplete regulation")
    winner = "red" if r>w else "white" if w>r else "undecided"
    final_method = "regulation"
    ot_seed,ot_seconds,ot_goals,ot_resets = None,None,"",0
    if r==w:
        # Same independent redraw for all side swaps of a starting layout.
        ot_seed = seed+800000
        _,gold,ot_seconds,ot_resets,_,_ = period(ot_seed,red,white,cfg,True)
        ot_goals = "+".join(gold)
        if len(gold)==1:
            winner,final_method = gold[0],"golden_goal"
        else:
            final_method = "mass_after_simultaneous" if gold else "mass_after_timeout"
    return dict(phase=phase,seed=seed,red=red,white=white,red_score=r,white_score=w,
                winner=winner,method=final_method,ot_seed=ot_seed,ot_seconds=ot_seconds,
                ot_scorers=ot_goals,resets=resets,ot_resets=ot_resets,
                red_completed=counts[0],white_completed=counts[1],
                edge=json.dumps(edge,sort_keys=True,separators=(",",":")),
                implementation=implementation_hash(red in NEW or white in NEW))


def side_pairs(candidates, opponents):
    return {(i,j) for p,o in itertools.product(candidates,opponents) for i,j in ((p,o),(o,p))}


def rows_in(file):
    if not file.exists():
        return []
    with file.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def orientations(rows, candidate, opponents):
    for r in rows:
        for side,other in (("red","white"),("white","red")):
            if r[side]!=candidate or r[other] not in opponents:
                continue
            score,enemy = int(r[side+"_score"]),int(r[other+"_score"])
            won,unresolved = int(r["winner"]==side),int(r["winner"]=="undecided")
            yield dict(seed=int(r["seed"]),opponent=r[other],won=won,unresolved=unresolved,
                       points=won+.5*unresolved,loss=int(r["winner"]==other),
                       reg_win=int(score>enemy),reg_loss=int(score<enemy),reg_tie=int(score==enemy),
                       reg_points=score,opponent_points=enemy,margin=score-enemy)


def clustered_ci(values):
    a = np.asarray(values,float)
    rng = np.random.default_rng(861201)
    replicates = rng.choice(a,(5000,len(a)),replace=True).mean(axis=1)
    return [round(float(q),4) for q in np.quantile(replicates,[.025,.975])]


def seed_means(views):
    groups = {}
    for v in views:
        groups.setdefault(v["seed"],[]).append(v["points"])
    return np.array([np.mean(groups[s]) for s in sorted(groups)])


def describe(rows,candidate,opponents):
    vs = list(orientations(rows,candidate,opponents))
    n = len(vs)
    k = {key:sum(x[key] for x in vs) for key in (
        "won","loss","unresolved","reg_win","reg_loss","reg_tie","reg_points","opponent_points","margin")}
    profiles = {}
    for op in opponents:
        subset = [v for v in vs if v["opponent"]==op]
        if not subset: raise ValueError(f"Missing matchup {candidate}/{op}")
        profiles[op]=round(float(np.mean([v["points"] for v in subset])),4)
    points = seed_means(vs)
    return dict(n=n,win=k["won"],loss=k["loss"],mass_pending=k["unresolved"],
                points_rate=round(float(points.mean()),4),loss_rate=round(k["loss"]/n,4),
                pending_win_bounds=[round(k["won"]/n,4),round((k["won"]+k["unresolved"])/n,4)],
                seed_ci=clustered_ci(points),regulation_WDL=[k["reg_win"],k["reg_tie"],k["reg_loss"]],
                mean_score=round(k["reg_points"]/n,3),mean_against=round(k["opponent_points"]/n,3),
                mean_margin=round(k["margin"]/n,3),by_opponent=profiles,
                worst_opponent=min(profiles,key=profiles.get),worst_points=min(profiles.values()))


def choose(table,names):
    # Predeclared rule: highest pooled points, worst opponent, then fewer losses.
    return sorted(names,key=lambda p:(-table[p]["points_rate"],-table[p]["worst_points"],
                                      table[p]["loss_rate"],p))


def get_selection(directory):
    return json.loads((directory/"selection.json").read_text(encoding="utf8"))


def run_phase(phase, directory, count, workers, base_only=False):
    seeds = list(range(STARTS[phase],STARTS[phase]+count))
    if count>500 or count<1: raise ValueError("Use 1 to 500 disjoint layouts per phase")
    if phase=="screen":
        candidates = BASE if base_only else BASE+NEW
        pairs = side_pairs(candidates,BASE)
    else:
        selected = get_selection(directory)
        candidates = BASE+tuple(selected["new"][:2])
        pairs = side_pairs(candidates,BASE)
        if phase=="confirm":
            pairs |= side_pairs(selected["new"][:2],NEW)
    out=directory/(phase+".csv")
    prior = rows_in(out)
    keys = {(int(r["seed"]),r["red"],r["white"]):r for r in prior}
    if len(keys)!=len(prior): raise ValueError("Duplicate layout and color pairing")
    jobs=[]
    for s in seeds:
        for r,w in sorted(pairs):
            row=keys.get((s,r,w))
            if row is None:
                jobs.append((phase,s,r,w))
            elif row["implementation"]!=implementation_hash(r in NEW or w in NEW):
                raise ValueError(f"Archived implementation differs for {s}/{r}/{w}; use a new result directory")
    if jobs:
        started=time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool, out.open("a",newline="",encoding="utf8") as f:
            writer=None
            for i,res in enumerate(pool.map(play,jobs,chunksize=1),1):
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=res)
                    if not prior: writer.writeheader()
                writer.writerow(res)
                if i%16==0 or i==len(jobs):
                    f.flush()
                    print(f"{phase} {i}/{len(jobs)} ({time.perf_counter()-started:.0f}s)",flush=True)
    rows = [r for r in rows_in(out) if int(r["seed"]) in seeds and (r["red"],r["white"]) in pairs]
    if len(rows)!=len(seeds)*len(pairs): raise ValueError("Incomplete phase")
    if base_only: return
    table = {p:describe(rows,p,BASE) for p in candidates}
    result = dict(phase=phase,seeds=seeds,unique_matches=len(rows),fixed_opponents=BASE,
                  ranking=choose(table,candidates),table=table,physics="low_plate_mu_0.15" if phase=="stress" else "nominal",
                  regulation_ties=sum(int(r["red_score"])==int(r["white_score"]) for r in rows),
                  unresolved=sum(r["winner"]=="undecided" for r in rows))
    if phase=="screen":
        selection=dict(new=choose(table,NEW),incumbent=choose(table,BASE)[0],seeds=seeds,
                       objective="points rate, then worst matchup, then lower loss rate, then lexicographic ID")
        (directory/"selection.json").write_text(json.dumps(selection,indent=2),encoding="utf8")
    else:
        a,b = selected["new"][0],selected["incumbent"]
        diff = seed_means(list(orientations(rows,a,BASE)))-seed_means(list(orientations(rows,b,BASE)))
        result["screen_winner_vs_incumbent"]=dict(candidate=a,incumbent=b,
            points_difference=round(float(diff.mean()),4),seed_paired_ci=clustered_ci(diff))
        if phase=="confirm":
            result["against_new_tactics"]={p:describe(rows,p,NEW) for p in selected["new"][:2]}
    (directory/(phase+".json")).write_text(json.dumps(result,indent=2),encoding="utf8")
    print(phase,[(p,table[p]["points_rate"]) for p in result["ranking"]],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase",choices=(*STARTS,"all"),default="all")
    ap.add_argument("--workers",type=int,default=10)
    ap.add_argument("--seeds",type=int)
    ap.add_argument("--base-only",action="store_true",help="Precompute the frozen historical screen")
    ap.add_argument("--out",type=Path,default=OUT)
    args=ap.parse_args()
    if args.workers<1 or args.base_only and args.phase!="screen":
        ap.error("positive workers required; base-only is a screening phase")
    args.out.mkdir(exist_ok=True,parents=True)
    for phase in STARTS if args.phase=="all" else (args.phase,):
        run_phase(phase,args.out,args.seeds or COUNTS[phase],args.workers,args.base_only)


if __name__=="__main__":
    main()
