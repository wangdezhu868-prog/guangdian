"""Color-balanced validation of three bounded local search policies on fresh layouts."""
import argparse
import csv
import itertools
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from arena import TEAMS
from contact_model import Arena
from perception import LocalObserver
from win_lab.search_policy import MAX_ACTIONS, MAX_REPLIES, HORIZON, STEP, MODES, SearchController
from win_lab.tactics import make_controller

OUT=Path(__file__).with_name("search_results")
FIXED=("direct","sweep")


def controller(side, policy):
    return SearchController(side, policy) if policy in MODES else make_controller(side,policy)


def game(job):
    seed,red,white=job
    score=None
    traces={}
    for golden in (False,True):
        period_seed=seed+800000 if golden else seed
        w=Arena(seed=period_seed,mirror=bool(seed%2),golden=golden)
        players=[controller(t,p) for t,p in zip(TEAMS,(red,white))]
        observers=[LocalObserver(t,period_seed*137+i) for i,t in enumerate(TEAMS)]
        while not w.finished:
            w.step(*[player.control(obs.observe(w)) for player,obs in zip(players,observers)])
        if not golden:
            traces={t:getattr(p,"search_log",[]) for t,p in zip(TEAMS,players)}
            score=w.score()
            if score[0]!=score[1]:
                winner=TEAMS[int(score[1]>score[0])]
                method="regulation"
                break
        elif len(w.golden_event)==1:
            winner=w.golden_event[0]
            method="golden_goal"
        else:
            winner="pending_mass"
            method="mass_after_simultaneous" if w.golden_event else "mass_after_timeout"
    return dict(seed=seed,red=red,white=white,red_score=score[0],white_score=score[1],
                winner=winner,method=method,trace=json.dumps(traces,separators=(",",":")))


def paired_interval(values):
    vals=np.asarray(values,dtype=float)
    rng=np.random.default_rng(14080)
    means=rng.choice(vals,(3000,len(vals)),replace=True).mean(axis=1)
    return np.quantile(means,[.025,.975]).round(4).tolist()


def audit(directory, first, count):
    """Measure all variants on identical real local observations from a held-out game prefix."""
    events=[]
    for seed in range(first,first+count):
        world=Arena(seed=seed,mirror=bool(seed%2))
        observers=[LocalObserver(t,seed*137+i) for i,t in enumerate(TEAMS)]
        leaders=[make_controller("red","direct"),make_controller("white","direct")]
        waiting=set(TEAMS)
        while world.time<18. and waiting:
            views=[obs.observe(world) for obs in observers]
            for side,view in zip(TEAMS,views):
                if side not in waiting or len(view.cars)!=2 or len(view.pieces)<5:
                    continue
                waiting.remove(side)
                for mode in MODES:
                    model=SearchController(side,mode)
                    cpu=time.process_time()
                    model.decision(view)
                    events.append(dict(seed=seed,side=side,process_ms=round((time.process_time()-cpu)*1000,2),
                                       **model.last_search))
            world.step(*[base.control(v) for base,v in zip(leaders,views)])
    if not events:
        raise RuntimeError("No mutually observed interception scene")
    target=directory/"audit.json"
    target.write_text(json.dumps(dict(first=first,count=count,platform=platform.platform(),
        observations=len(events)//len(MODES),events=events),indent=2),encoding="utf8")
    for mode in MODES:
        selected=[r for r in events if r["mode"]==mode]
        print(mode,len(selected),"wall median",np.median([r["elapsed_ms"] for r in selected]),
              "process median",np.median([r["process_ms"] for r in selected]))


def summary(rows):
    stats={}
    grouped={}
    for mode in MODES:
        vs=[(r,t,"white" if t=="red" else "red") for r in rows for t in TEAMS
            if r[t]==mode and r["white" if t=="red" else "red"] in FIXED]
        g={}
        for r,t,_ in vs:
            p=1 if r["winner"]==t else .5 if r["winner"]=="pending_mass" else 0.
            g.setdefault(int(r["seed"]),[]).append(p)
        grouped[mode]=np.array([np.mean(g[k]) for k in sorted(g)])
        traces=[event for r,t,_ in vs for event in json.loads(r["trace"])[t]]
        durations=[v["elapsed_ms"] for v in traces]
        labels={k:sum(v["selected"]==k for v in traces) for k in sorted({v["selected"] for v in traces})}
        point=lambda r,t: 1. if r["winner"]==t else .5 if r["winner"]=="pending_mass" else 0.
        def reductions_disagree(event):
            if event["matrix"] is None:
                return False
            matrix=np.asarray(event["matrix"])
            def pick(scores):
                return max(range(len(scores)),key=lambda i:(scores[i],event["geometry"][i],-i))
            return pick(matrix.min(axis=1))!=pick(matrix.mean(axis=1))
        stats[mode]=dict(matches=len(vs),confirmed_wins=sum(r["winner"]==t for r,t,_ in vs),
                         confirmed_losses=sum(r["winner"]==other for r,t,other in vs),
                         mass_pending=sum(r["winner"]=="pending_mass" for r,_,_ in vs),
                         points_rate=round(float(grouped[mode].mean()),4),
                         points_ci=paired_interval(grouped[mode]),
                         mean_regulation_margin=round(float(np.mean([int(r[t+"_score"])-int(r[o+"_score"])
                                                                    for r,t,o in vs])),3),
                         points_by_opponent={op:round(float(np.mean([point(r,t) for r,t,o in vs if r[o]==op])),4)
                                             for op in FIXED},
                         searches=len(traces),selection_counts=labels,
                         changed_from_proxy=sum(v["geometry_index"]!=v["selected_index"] for v in traces),
                         max_branches=max((v["branches"] for v in traces),default=0),
                         single_choice_events=sum(len(v["own"])==1 for v in traces),
                         versions_disagree=sum(reductions_disagree(v) for v in traces),
                         latency_ms={p:round(float(np.percentile(durations,q)),2)
                                     for p,q in (("p50",50),("p95",95),("max",100))} if durations else {})
    ci={}
    for a,b in (("mean","geometry"),("minimax","geometry"),("minimax","mean")):
        dif=grouped[a]-grouped[b]
        ci[f"{a}_minus_{b}"]=dict(diff=round(float(dif.mean()),4),seed_paired_ci=paired_interval(dif))
    head=[r for r in rows if r["red"] in MODES and r["white"] in MODES]
    head_to_head={p:sum(r["winner"] in TEAMS and r[r["winner"]]==p for r in head) for p in ("mean","minimax")}
    head_to_head["mass_pending"]=sum(r["winner"]=="pending_mass" for r in head)
    return dict(unique_games=len(rows),seeds=sorted({int(r["seed"]) for r in rows}),
                fixed_opponents=FIXED,objective="confirmed wins + half of mass-pending",controls=stats,
                seed_paired_differences=ci,mean_vs_minimax=head_to_head,
                budget=dict(max_windows=2,horizon=HORIZON,tick=STEP,max_actions=MAX_ACTIONS,max_replies=MAX_REPLIES))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first",type=int,default=14500)
    p.add_argument("--seeds",type=int,default=8)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--audit",action="store_true",help="timing and action matrices on identical camera states")
    args=p.parse_args()
    if args.seeds<1 or args.workers<1:
        p.error("positive seeds/workers required")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.audit:
        audit(args.out,args.first,args.seeds)
        return
    pairs=set()
    for mode,other in itertools.product(MODES,FIXED):
        pairs.update(((mode,other),(other,mode)))
    pairs.update((("mean","minimax"),("minimax","mean")))
    jobs=[(s,r,w) for s in range(args.first,args.first+args.seeds) for r,w in sorted(pairs)]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.out/"matches.csv").open("w",newline="",encoding="utf8") as f:
        writer=None
        for idx,r in enumerate(pool.map(game,jobs,chunksize=1),1):
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=r)
                writer.writeheader()
            rows.append(r)
            writer.writerow(r)
            if idx%7==0:
                f.flush()
                print(f"{idx}/{len(jobs)}",flush=True)
    report=summary(rows)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps({k:v["points_rate"] for k,v in report["controls"].items()}))


if __name__=="__main__":
    main()
