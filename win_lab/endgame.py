"""A single-decision, finite-horizon win-probability policy and its paired trial."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from arena import TEAMS
from contact_model import Arena
from policy_lab.league import make_observers
from win_lab.tactics import make_controller


ARMS = ("direct", "poach", "sweep", "lock")
OPPONENTS = ("direct", "wall", "poach", "intercept")
SWITCH_S = 90.
OUT = Path(__file__).with_name("results")


def bucket(margin):
    if margin >= .75:
        return "ahead"
    if margin <= -.75:
        return "behind"
    return "level"


class LastThirty:
    """One switch after 90 s. The transition observes the same information as the robot."""

    def __init__(self, team, continuation, table=None):
        self.team, self.opening = team, "direct"
        self.request, self.table = continuation, table
        self.early = make_controller(team, "direct")
        # One monitor suffices; observe() updates precisely the same goal memory
        # for all TacticalController policies. A fresh monitor has no queued route.
        self.monitor = make_controller(team, continuation if continuation in ARMS[1:] else "lock")
        self.active = self.early
        self.chosen = None
        self.estimate = None

    @property
    def plan(self):
        return self.active.plan

    @property
    def index(self):
        return self.active.index

    def control(self, view):
        if view.golden:
            return self.early.control(view)
        if self.chosen is None:
            self.monitor.observe(view)
            if view.time + 1e-7 >= SWITCH_S:
                self.estimate = self.monitor.estimated_margin
                choice = self.table[bucket(self.estimate)] if self.request == "table" else self.request
                if choice not in ARMS:
                    raise ValueError("Invalid endgame continuation")
                self.chosen = choice
                if choice != "direct":
                    self.monitor.policy = choice
                    self.active = self.monitor
        return self.active.control(view)


def play_branch(seed, team, opponent, choice):
    world = Arena(seed=seed,mirror=bool(seed%2))
    obs = make_observers(seed)
    control = LastThirty(team,choice)
    players = [control if side==team else make_controller(side,opponent) for side in TEAMS]
    direction = 1 if team=="red" else -1
    signature = None
    while not world.finished:
        views = [o.observe(world) for o in obs]
        cmd = [p.control(view) for p,view in zip(players,views)]
        if signature is None and control.chosen is not None:
            red,white=world.score()
            lead=direction*(red-white)
            packed=[(p.id,p.x,p.y) for p in world.pieces]+[(c.x,c.y,c.vx,c.vy) for c in world.cars.values()]
            signature=hashlib.sha256(repr(packed).encode()).hexdigest()
        world.step(*cmd)
    red,white=world.score()
    return dict(seed=seed,team=team,opponent=opponent,arm=choice,observed_margin=round(control.estimate,6),
                observed=bucket(control.estimate),true_margin=lead,actual=bucket(lead),prefix=signature,
                regulation=direction*(red-white))


def gold(seed, team):
    # A fresh random layout and both players chasing the first legal score.
    extra_seed=1000003+seed*7
    w=Arena(seed=extra_seed,mirror=bool(seed%2),golden=True)
    obs=make_observers(extra_seed)
    controls=[make_controller(side,"direct") for side in TEAMS]
    while not w.finished:
        w.step(*(p.control(o.observe(w)) for p,o in zip(controls,obs)))
    if len(w.golden_event)!=1:
        return "pending"
    return "win" if w.golden_event[0]==team else "loss"


def paired(job):
    split,seed,team,opponent=job
    trials=[play_branch(seed,team,opponent,arm) for arm in ARMS]
    if len({(t["prefix"],t["observed_margin"]) for t in trials})!=1:
        raise RuntimeError("The four interventions did not start from the same match and observation")
    extra=gold(seed,team) if any(t["regulation"]==0 for t in trials) else None
    for t in trials:
        margin=t["regulation"]
        outcome="win" if margin>0 else "loss" if margin<0 else extra
        t.update(split=split,final=outcome,utility={"win":1.,"pending":.5,"loss":0.}[outcome])
    return trials


def summarize(rows):
    train=[r for r in rows if r["split"]=="fit"]
    test=[r for r in rows if r["split"]=="test"]
    # Empirical one-step Bellman backup: try each continuation on identical prefixes.
    # Shrink a small observed-state cell toward that arm's global training mean.
    global_means={a:np.mean([r["utility"] for r in train if r["arm"]==a]) for a in ARMS}
    table={}
    cells={}
    for b in ("ahead","level","behind"):
        q={}
        for a in ARMS:
            vals=[r["utility"] for r in train if r["arm"]==a and r["observed"]==b]
            q[a]=(sum(vals)+4*global_means[a])/(len(vals)+4)
        table[b]=max(ARMS,key=q.get)
        cells[b]=dict(n=len(vals),q=q)
    fixed=max(ARMS,key=global_means.get)
    def outcome(sub):
        c=Counter(r["final"] for r in sub)
        return dict(n=len(sub),wins=c["win"],losses=c["loss"],pending_mass=c["pending"],
                    regulation_draws=sum(r["regulation"]==0 for r in sub),
                    win_fraction=round(c["win"]/len(sub),4) if sub else None)
    groups={a:[r for r in test if r["arm"]==a] for a in ARMS}
    groups["table"]=[r for r in test if r["arm"]==table[r["observed"]]]
    treatment={(r["seed"],r["team"]):r for r in groups["table"]}
    def diff_interval(reference):
        by_seed=defaultdict(list)
        for r in groups[reference]:
            k=r["seed"],r["team"]
            by_seed[r["seed"]].append(treatment[k]["utility"]-r["utility"])
        values=np.array([np.mean(x) for x in by_seed.values()])
        ci=np.quantile(np.random.default_rng(124).choice(values,(4000,len(values))).mean(1),[.025,.975])
        return dict(point=round(float(values.mean()),4),interval=ci.round(4).tolist())
    return dict(switch_s=SWITCH_S,arms=ARMS,opponents=OPPONENTS,training_cells=cells,table=table,
                train_best_fixed=fixed,fit_games=len(train),test_games=len(test),
                heldout={a:outcome(g) for a,g in groups.items()},
                conditional_true_margin={b:{a:outcome([r for r in g if r["actual"]==b])
                                           for a,g in groups.items()} for b in ("ahead","level","behind")},
                observed_score_bucket_correct=sum(r["actual"]==r["observed"] for r in groups["direct"]),
                trace_count=len(groups["direct"]),table_minus_direct=diff_interval("direct"),
                table_minus_fit_best=diff_interval(fixed))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit-seeds",type=int,default=20)
    ap.add_argument("--test-seeds",type=int,default=32)
    ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--output",type=Path,default=OUT)
    args=ap.parse_args()
    if not 1 <= args.fit_seeds <= 1000 or args.test_seeds<1 or args.workers<1:
        ap.error("Use positive, disjoint seed counts")
    jobs=[(split,first+i,t,OPPONENTS[i%len(OPPONENTS)])
          for split,first,n in (("fit",48000,args.fit_seeds),("test",49000,args.test_seeds))
          for i in range(n) for t in TEAMS]
    rows=[]
    args.output.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool,(args.output/"endgame.csv").open("w",newline="",encoding="utf8") as f:
        for group in pool.map(paired,jobs,chunksize=1):
            if not rows:
                writer=csv.DictWriter(f,fieldnames=group[0])
                writer.writeheader()
            writer.writerows(group)
            rows.extend(group)
            if len(rows)%32==0:
                f.flush()
                print(f"{len(rows)}/{len(jobs)*len(ARMS)}",flush=True)
    report=summarize(rows)
    (args.output/"endgame.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report["table"],report["heldout"])


if __name__=="__main__":
    main()
