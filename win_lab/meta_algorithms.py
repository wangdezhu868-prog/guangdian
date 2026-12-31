"""Compare policy selection methods using a fully crossed, already played W/M/L table."""
import argparse
import copy
import csv
import json
from pathlib import Path
import sys
from collections import Counter

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from opening_bandit import visible_features
from policy_lab.league import make_world, make_observers, solve
from win_lab.league import BASE, choose, describe, rows_in

ROOT = Path(__file__).resolve().parents[1]
try:
    from mabwiser.mab import MAB, LearningPolicy
except ModuleNotFoundError:
    sys.path.insert(0,str(ROOT/".vendor"))
    from mabwiser.mab import MAB, LearningPolicy

METHODS=("fixed","minimax","fictitious_play","ucb","thompson_decided","bayes_response","extra_trees")
SIDES=("red","white")
POINTS=np.array([0.,.5,1.])


def catalog(rows,seeds,arms,opponents):
    """Outcomes indexed by layout, our color, our arm, and actual opponent. No imputations."""
    labels=np.full((len(seeds),2,len(arms),len(opponents)),-1,dtype=int)
    codes={s:i for i,s in enumerate(seeds)}
    for row in rows:
        if int(row["seed"]) not in codes:
            continue
        for t,side in enumerate(SIDES):
            other=SIDES[1-t]
            if row[side] not in arms or row[other] not in opponents:
                continue
            loc=(codes[int(row["seed"])],t,arms.index(row[side]),opponents.index(row[other]))
            if labels[loc]!=-1:
                raise ValueError(f"Duplicate physical result at {loc}")
            if row["winner"] not in (*SIDES,"undecided"):
                raise ValueError("Invalid match outcome")
            labels[loc]=1 if row["winner"]=="undecided" else 2*int(row["winner"]==side)
    if (labels<0).any():
        raise ValueError(f"Missing matched orientations: {np.sum(labels<0)}")
    return labels


def initial_contexts(seeds):
    all_states=[]
    for s in seeds:
        w=make_world(s)
        views=[o.observe(w) for o in make_observers(s)]
        # No true piece positions, lineup identity, opponent action, or future frame.
        all_states.append([visible_features(v,t) for v,t in zip(views,SIDES)])
    return np.array(all_states)


class Library:
    def __init__(self, arms, train, contexts):
        self.arms=tuple(arms)
        point_table=POINTS[train]
        self.payoff=point_table.mean(axis=(0,1))
        self.nash,_=solve(self.payoff)
        self.nash=np.clip(self.nash,0.,1.)
        self.nash/=self.nash.sum()
        # Upstream Nashpy uses NumPy's legacy global RNG to break equal best responses.
        # Restore that state after fitting so subsequent game/deployment sampling is independent.
        import nashpy
        old_state=np.random.get_state()
        try:
            np.random.seed(11707)
            game=nashpy.Game(self.payoff-.5)
            for frequencies in game.fictitious_play(iterations=4096):
                pass
        finally:
            np.random.set_state(old_state)
        self.fp_row,self.fp_col=[np.asarray(c)/np.sum(c) for c in frequencies]
        self.fp_gap=float(np.max(self.payoff@self.fp_col)-np.min(self.fp_row@self.payoff))
        self.fixed=max(range(len(arms)),key=lambda i:(self.payoff[i].mean(),
                       min(self.payoff[i]),-np.mean(train[:,:,i,:]==0)))
        # Observation model P(loss, pending mass, win | our choice, hidden opponent).
        counts=np.stack([(train==v).sum(axis=(0,1)) for v in range(3)],axis=-1)
        self.likelihood=(counts+.5)/(counts.sum(axis=-1,keepdims=True)+1.5)
        self.bayes_rewards=self.likelihood@POINTS
        self.tree=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=3,max_depth=3,
                                      random_state=1203,n_jobs=1)
        self.tree.fit(contexts.reshape(-1,contexts.shape[-1]),
                      point_table.mean(axis=3).reshape(-1,len(arms)))
        by_arm=np.moveaxis(train,2,0).reshape(len(arms),-1)
        decisions=np.repeat(np.arange(len(arms)),by_arm.shape[1])
        y=by_arm.ravel()
        self.ucb=MAB(list(range(len(arms))),LearningPolicy.UCB1(alpha=1.),seed=773)
        self.ucb.fit(decisions.tolist(),POINTS[y].tolist())
        self.ts_train=(decisions[y!=1].tolist(),(y[y!=1]==2).astype(int).tolist())

    def thompson(self,seed):
        model=MAB(list(range(len(self.arms))),LearningPolicy.ThompsonSampling(),seed=seed)
        model.fit(*self.ts_train)
        return model

    def first_distribution(self):
        n=len(self.arms)
        unit=np.eye(n)
        ts=self.thompson(30491)
        draws=np.bincount([ts.predict() for _ in range(4096)],minlength=n)/4096
        return {"fixed":unit[self.fixed], "minimax":self.nash, "fictitious_play":self.fp_row, "ucb":unit[self.ucb.predict()],
                "thompson_decided":draws,
                "bayes_response":unit[np.argmax(self.bayes_rewards.mean(axis=1))]}


def one_shot(lib,test,x):
    """Expected selection on first encounter. Average both colors, all layouts and opponents."""
    first=lib.first_distribution()
    n=len(lib.arms)
    chosen=lib.tree.predict(x.reshape(-1,x.shape[-1])).argmax(axis=1).reshape(x.shape[:2])
    outcomes={}
    layouts={}
    for method in METHODS:
        if method=="extra_trees":
            p=np.eye(n)[chosen]
        else:
            p=np.broadcast_to(first[method],test.shape[:2]+(n,))
        labels=np.stack([((test==z)*p[:,:,:,None]).sum(axis=2) for z in range(3)],axis=-1)
        layouts[method]=(labels@POINTS).mean(axis=(1,2))
        avg=labels.mean(axis=(0,1,2))
        outcomes[method]=dict(points=float(avg@POINTS),win=float(avg[2]),
                   pending=float(avg[1]),loss=float(avg[0]),worst_opponent=float((labels@POINTS).mean(axis=(0,1)).min()),
                   win_bounds=[float(avg[2]),float(avg[2]+avg[1])],
                   by_opponent=(labels@POINTS).mean(axis=(0,1)).tolist(),choices=p.mean(axis=(0,1)).tolist())
    rng=np.random.default_rng(7342)
    samples=rng.integers(len(test),size=(4000,len(test)))
    for method in METHODS:
        delta=layouts[method]-layouts["fixed"]
        outcomes[method]["difference_vs_fixed_ci"]=np.quantile(delta[samples].mean(axis=1),[.025,.975]).tolist()
    return outcomes,chosen


class SeriesSelector:
    """Action selection is deliberately blind to the actual test opponent and all future outcomes."""
    def __init__(self, lib, method, seed):
        self.lib,self.method=lib,method
        self.rng=np.random.default_rng(seed)
        self.belief=np.ones(lib.payoff.shape[1])/lib.payoff.shape[1]
        if method=="ucb":
            self.bandit=copy.deepcopy(lib.ucb)
        elif method=="thompson_decided":
            self.bandit=lib.thompson(seed)

    def choose(self, tree_choice):
        if self.method=="fixed":
            return self.lib.fixed
        if self.method=="minimax":
            return int(self.rng.choice(len(self.lib.arms),p=self.lib.nash))
        if self.method=="fictitious_play":
            return int(self.rng.choice(len(self.lib.arms),p=self.lib.fp_row))
        if self.method in ("ucb","thompson_decided"):
            return int(self.bandit.predict())
        if self.method=="bayes_response":
            return int((self.lib.bayes_rewards@self.belief).argmax())
        return int(tree_choice)

    def feedback(self, choice, label):
        if self.method=="ucb":
            self.bandit.partial_fit([choice],[POINTS[label]])
        elif self.method=="thompson_decided" and label!=1:
            self.bandit.partial_fit([choice],[int(label==2)])
        elif self.method=="bayes_response":
            self.belief*=self.lib.likelihood[choice,:,label]
            self.belief/=self.belief.sum()


class Encounter:
    """A fresh object for each opponent. choose() needs only our initial observation."""
    def __init__(self, library, method, seed=71):
        if method not in METHODS:
            raise ValueError(f"Unknown selector {method}")
        self.library=library
        self.selector=SeriesSelector(library,method,seed)
        self.pending=None

    def choose(self, observation, team):
        if self.pending is not None:
            raise ValueError("Report the previous bout before choosing again")
        x=np.array([visible_features(observation,team)])
        recommendation=int(self.library.tree.predict(x)[0].argmax())
        self.pending=self.selector.choose(recommendation)
        return self.library.arms[self.pending]

    def finish(self, result):
        if result not in ("loss","mass_pending","win") or self.pending is None:
            raise ValueError("Expected an announced result for a previously selected policy")
        self.selector.feedback(self.pending,("loss","mass_pending","win").index(result))
        self.pending=None


def fit_screen(directory=None):
    """Fit a library from archived screening games only; no confirm.csv is read."""
    directory=Path(directory) if directory else Path(__file__).with_name("results")
    rows=rows_in(directory/"screen.csv")
    selection=json.loads((directory/"selection.json").read_text(encoding="utf8"))
    seeds=sorted(map(int,selection["seeds"]))
    arms=list(BASE)+selection["new"][:2]
    return Library(arms,catalog(rows,seeds,arms,list(BASE)),initial_contexts(seeds))


def repeated(lib, test, tree_choice, schedules=16, horizon=4):
    # Four-game anonymous-opponent encounters. Same number of test exposures per
    # layout, color and opponent. An encounter never repeats a layout.
    rng=np.random.default_rng(71439)
    if len(test)%horizon:
        raise ValueError("Holdout layout count must divide evenly into encounters")
    counters=np.zeros((len(METHODS),horizon,3),dtype=int)
    by_opponent=np.zeros((len(METHODS),test.shape[-1],3),dtype=int)
    choices=np.zeros((len(METHODS),horizon,len(lib.arms)),dtype=int)
    per_order=[]
    for draw in range(schedules):
        order=rng.permutation(len(test)).reshape(-1,horizon)
        this=np.zeros((len(METHODS),horizon,3),dtype=int)
        for block,layouts in enumerate(order):
            for hidden_type in range(test.shape[-1]):
                for first_color in (0,1):
                    for k,method in enumerate(METHODS):
                        # RNG keys do not depend on hidden type. Series state resets before each encounter.
                        seed=3041+draw*311+block*17+first_color
                        selector=SeriesSelector(lib,method,seed)
                        for j,layout in enumerate(layouts):
                            side=(first_color+j)%2
                            chosen=selector.choose(tree_choice[layout,side])
                            label=test[layout,side,chosen,hidden_type]
                            selector.feedback(chosen,int(label))
                            this[k,j,label]+=1
                            by_opponent[k,hidden_type,label]+=1
                            choices[k,j,chosen]+=1
        counters+=this
        per_order.append(((this@POINTS)/this.sum(axis=2))[:,1:].mean(axis=1))
    result={}
    for k,method in enumerate(METHODS):
        rates=counters[k]/counters[k].sum(axis=-1,keepdims=True)
        later=rates[1:].mean(axis=0)
        result[method]=dict(points_by_game=(rates@POINTS).tolist(),points_games_2_to_4=float(later@POINTS),
                win_games_2_to_4=float(later[2]),pending_games_2_to_4=float(later[1]),loss_games_2_to_4=float(later[0]),
                win_bounds_games_2_to_4=[float(later[2]),float(later[2]+later[1])],
                by_opponent=(by_opponent[k]@POINTS/by_opponent[k].sum(axis=1)).tolist(),
                choices_by_game=(choices[k]/choices[k].sum(axis=1,keepdims=True)).tolist(),
                order_range_games_2_to_4=[float(v) for v in (np.min(np.array(per_order)[:,k]),np.max(np.array(per_order)[:,k]))])
    return result


def run(directory, schedules=16):
    train_rows=rows_in(directory/"screen.csv")
    test_rows=rows_in(directory/"confirm.csv")
    select=json.loads((directory/"selection.json").read_text(encoding="utf8"))
    arms=list(BASE)+select["new"][:2]
    opponents=list(BASE)
    train_seeds=sorted({int(r["seed"]) for r in train_rows})
    test_seeds=sorted({int(r["seed"]) for r in test_rows})
    if set(train_seeds)&set(test_seeds) or len(test_seeds)!=20 or len(train_seeds)!=8:
        raise ValueError("Expected 8 screening and 20 separate confirmation layouts")
    # Confirm the shortlisted two are selected only by training labels.
    new=tuple(select["new"])
    table={arm:describe(train_rows,arm,opponents) for arm in new}
    if choose(table,new)[:2]!=select["new"][:2]:
        raise ValueError("Screening selection does not match frozen candidates")
    train=catalog(train_rows,train_seeds,arms,opponents)
    test=catalog(test_rows,test_seeds,arms,opponents)
    xt,xv=initial_contexts(train_seeds),initial_contexts(test_seeds)
    lib=Library(arms,train,xt)
    first,context_choice=one_shot(lib,test,xv)
    rep=repeated(lib,test,context_choice,schedules)
    # Evaluation-only domain shift. The prior still contains only the four baseline types.
    extra_opponents=select["new"][:2]
    extra=catalog(test_rows,test_seeds,arms,extra_opponents)
    extra_first,extra_choice=one_shot(lib,extra,xv)
    extra_rep=repeated(lib,extra,extra_choice,schedules)
    transfer=dict(opponents=extra_opponents,first_encounter=extra_first,repeated=extra_rep,
                  evaluable_orientations=int(extra.size))
    unique=lambda rows:len({(r["seed"],r["red"],r["white"]) for r in rows if
                            (r["red"] in arms and r["white"] in opponents) or
                            (r["white"] in arms and r["red"] in opponents)})
    return dict(arms=arms,opponents=opponents,train_seeds=train_seeds,test_seeds=test_seeds,
                train_physical_games=unique(train_rows),test_physical_games=unique(test_rows),
                train_orientations=int(train.size),test_orientations=int(test.size),
                schedules=schedules,encounter_length=4,
                payoff_matrix=lib.payoff.tolist(),likelihood=lib.likelihood.tolist(),minimax=lib.nash.tolist(),
                fictitious_play=dict(iterations=4096,seed=11707,row=lib.fp_row.tolist(),
                                     column=lib.fp_col.tolist(),training_best_response_gap=lib.fp_gap),
                train_best=arms[lib.fixed], first_encounter=first, repeated=rep, unseen_opponent_types=transfer)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--directory",type=Path,default=Path(__file__).with_name("results"))
    parser.add_argument("--schedules",type=int,default=16)
    args=parser.parse_args()
    if args.schedules<1:
        parser.error("schedules must be positive")
    report=run(args.directory,args.schedules)
    out=args.directory/"meta_algorithms.json"
    out.write_text(json.dumps(report,indent=2),encoding="utf8")
    from win_lab.meta_report import report as write_report
    write_report(report,args.directory/"meta_results.md")
    for m in METHODS:
        print(m,report["first_encounter"][m]["points"],report["repeated"][m]["points_games_2_to_4"])


if __name__=="__main__":
    main()
