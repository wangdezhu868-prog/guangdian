"""Train and evaluate the upstream MABWiser LinUCB opening selector on paired games."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

from policy_lab.controller import OPENINGS, scoring_weights
from policy_lab.league import make_world, make_observers


def visible_features(state, team):
    """Only quantities available to this car at the opening decision."""
    pieces = state.pieces
    friendly, foreign = scoring_weights(pieces, team)
    # Three adjacent 300 mm plate placements across the width of the goal.
    ys = np.array([p.y for p in pieces])
    bands = [float(friendly[np.abs(ys-y) <= 150].sum()/45) for y in (850, 1000, 1150)]
    return [1., len(pieces)/32, friendly.sum()/45, foreign.sum()/45, *bands]


def learner():
    try:
        from mabwiser.mab import MAB, LearningPolicy
    except ModuleNotFoundError:
        sys.path.insert(0, str(Path(__file__).parent / ".vendor"))
        from mabwiser.mab import MAB, LearningPolicy
    return MAB(list(OPENINGS), LearningPolicy.LinUCB(alpha=.15, l2_lambda=2.), seed=71)


def opening_for(state, team, training_records):
    model = fit(training_records)
    return model.predict([visible_features(state, team)])


def fit(records):
    model = learner()
    model.fit([r["opening"] for r in records], [r["margin"]/45 for r in records],
              [r["context"] for r in records])
    return model


def evaluate(rows):
    if any(r["view"] != "local" for r in rows):
        raise ValueError("Input must use the local-observer league")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], int(row["seed"]))].append(row)
    contexts, outcomes, records = {}, {}, []
    for (split, seed), games in groups.items():
        pairs = {(g["red_opening"],g["white_opening"]) for g in games}
        if len(games) != len(OPENINGS)**2 or len(pairs) != len(games):
            raise ValueError(f"Incomplete opening matrix for layout {seed}")
        world = make_world(seed)
        for team, observer in zip(("red","white"), make_observers(seed)):
            state = observer.observe(world)
            key = (split, seed, team)
            contexts[key] = visible_features(state, team)
            values = defaultdict(list)
            for g in games:
                margin = int(g["red_score"])-int(g["white_score"])
                values[g[team+"_opening"]].append(margin if team=="red" else -margin)
            # Average over the same four equally likely (unobserved) opponents.
            outcomes[key] = {a: float(np.mean(v)) for a,v in values.items()}
            if split == "train":
                records.extend(dict(seed=seed,team=team,opening=a,context=contexts[key],margin=y)
                               for a,y in outcomes[key].items())
    train_seeds = {seed for split,seed in groups if split=="train"}
    test_seeds = {seed for split,seed in groups if split=="test"}
    if not train_seeds or not test_seeds or train_seeds & test_seeds:
        raise ValueError("Need disjoint nonempty train and holdout layouts")
    train_scores = {a:np.mean([r["margin"] for r in records if r["opening"]==a]) for a in OPENINGS}
    fixed = max(OPENINGS,key=train_scores.get)
    model = fit(records)
    heldout = []
    for (split,seed,team), context in contexts.items():
        if split != "test":
            continue
        opening = model.predict([context])
        scores = outcomes[split,seed,team]
        heldout.append(dict(seed=seed,team=team,visible=round(context[1]*32),opening=opening,
                            bandit=scores[opening],fixed=scores[fixed],direct=scores["direct"]))
    margin = lambda k: round(float(np.mean([r[k] for r in heldout])),3)
    diffs = [np.mean([r["bandit"]-r["fixed"] for r in heldout if r["seed"]==s]) for s in sorted(test_seeds)]
    resampled = np.random.default_rng(71).choice(diffs, (5000,len(diffs))).mean(axis=1)
    summary = dict(algorithm="MABWiser 2.7.4 LinUCB",alpha=.15,regularization=2.,
                   training_layouts=len(train_seeds),test_layouts=len(test_seeds),
                   train_selected_fixed=fixed, mean_margin_bandit=margin("bandit"),
                   mean_margin_fixed=margin("fixed"),mean_margin_direct=margin("direct"),
                   decisions=dict(Counter(r["opening"] for r in heldout)),
                   paired_difference_vs_fixed=round(float(np.mean(diffs)),3),
                   paired_layout_bootstrap_95=np.quantile(resampled,[.025,.975]).round(3).tolist(),
                   heldout=heldout)
    return records, summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games",type=Path,default=Path("policy_lab/results/games.csv"))
    ap.add_argument("--confirmation",type=Path,help="Evaluate frozen training choices on additional, disjoint games")
    ap.add_argument("--output",type=Path,default=Path("policy_lab/results"))
    args=ap.parse_args()
    with args.games.open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    training, summary = evaluate(rows)
    args.output.mkdir(exist_ok=True,parents=True)
    for name,data in (("bandit_training",training),("bandit_holdout",summary)):
        (args.output/(name+".json")).write_text(json.dumps(data,indent=2),encoding="utf8")
    if args.confirmation:
        with args.confirmation.open(encoding="utf8",newline="") as f:
            extra = [dict(row,split="test") for row in csv.DictReader(f)]
        if {r["seed"] for r in rows} & {r["seed"] for r in extra}:
            raise ValueError("Confirmation layouts must also differ from the original holdout")
        same_training, report = evaluate([r for r in rows if r["split"]=="train"]+extra)
        assert same_training == training
        (args.output/"bandit_confirmation.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in summary.items() if k!="heldout"},indent=2))


if __name__=="__main__":
    main()
