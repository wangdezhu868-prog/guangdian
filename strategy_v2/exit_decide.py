"""Fit on training boards, freeze a policy on selection boards, replay on held-out boards."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from strategy_v2.exit_fit import fit
from strategy_v2.exit_gates import TIMES, FEATURES, GATES, trigger, validate
from strategy_v2.exit_stats import summarize
from strategy_v2.paired_review import ROOT, save


def _read(folder, rewards=False):
    info, data = (json.loads((folder / f"{name}.json").read_text("utf8"))
                  for name in ["manifest", "outcomes"])
    if tuple(info["features"]) != FEATURES or tuple(info["times"]) != TIMES:
        raise ValueError("Incompatible trial")
    x = torch.tensor(data["features"], device="cuda", dtype=torch.float64)
    mask = torch.tensor(data["eligible"], device="cuda", dtype=torch.bool)
    if rewards:
        return x, mask, x.new_tensor(data["points"])
    return x, mask


def _linear(x, delta):
    """Ridge on standardized local features. Fit the intercept without shrinkage."""
    if not len(x):
        return {"weights": [0.] * x.shape[-1], "bias": 0.}
    mu = x.mean(0)
    sigma = x.std(0, correction=0).clamp_min(.001)
    z = (x-mu)/sigma
    gram = z.T @ z
    gram.diagonal().add_(.5*len(x))
    w = torch.linalg.solve(gram, z.T @ (delta-delta.mean())) / sigma
    return {"weights": w.tolist(), "bias": float(delta.mean()-mu @ w)}


@torch.no_grad()
def stopping(folders):
    """Longstaff-Schwartz backward induction, adapted to hidden exit payoff.

    Unlike an American option we cannot observe immediate payoff, so regress
    paired exit minus realized future-policy points, not just continuation.
    https://github.com/luphord/longstaff_schwartz
    """
    x, ok, p = [torch.cat(parts, dim=1) for parts in zip(*(_read(f, True) for f in folders))]
    future = p[0].clone()
    models = []
    for k in reversed(range(len(TIMES))):
        take = ok[k] & (future >= 0) & (p[k+1] >= 0)
        model = _linear(x[k, take], (p[k+1]-future)[take])
        now = x[k] @ x.new_tensor(model["weights"]) + model["bias"] > 0.
        future = torch.where(take & now, p[k+1], future)
        models.insert(0, model)
    return models


def decide(x, eligible, model):
    """No access to outcomes. A failed condition can only defer to a later time."""
    result = {}
    for name in GATES:
        validate(name, model)
        yes = trigger(name, x.movedim(2, 0), model) & eligible
        first = yes.long().argmax(dim=0) + 1
        result[name] = torch.where(yes.any(0), first, 0).tolist()
    return result


def evaluate(folder, model):
    save(folder / "decisions.json", decide(*_read(folder), model))
    summary = summarize(folder)
    save(folder / "summary.json", summary)
    print(folder.name, "baseline", summary["arms"]["static"]["pct"])
    for k, v in summary["paired_vs_baseline"].items():
        print(k, v["exits"], v["improved"], v["worse"], v["diff_pp"], v["ci95"])
    return summary


def choose(reports):
    """Require nonnegative gain in both selection domains. Tie break by fewer exits."""
    ranking = {"static": dict(gain=0., exits=0, eligible=True)}
    for k in GATES[1:]:
        rows = [r["paired_vs_baseline"][k] for r in reports]
        ranking[k] = dict(gain=sum(r["net_points"] for r in rows), exits=sum(r["exits"] for r in rows),
                          eligible=all(r["common_games"] and r["net_points"] >= 0 for r in rows))
    best = max((k for k in ranking if ranking[k]["eligible"]),
               key=lambda k: (ranking[k]["gain"], -ranking[k]["exits"]))
    return dict(gate=best, ranking=ranking)


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "select", "test"])
    p.add_argument("--root", type=Path, default=ROOT / "results" / "dynamic_guard")
    a = p.parse_args()
    root = a.root
    path, lock = root / "weights.json", root / "selection.json"
    training = [root / s for s in ("train", "train_dr")]
    selection = [root / s for s in ("select", "select_dr")]
    test = [root / s for s in ("test", "test_dr", "transfer")]
    code = {s: _hash(ROOT / (s+".py")) for s in ("exit_gates", "exit_fit", "exit_decide", "exit_stats")}
    if a.mode == "fit":
        if lock.exists():
            raise FileExistsError("Policy already frozen")
        weights = fit(training)
        weights.update(times=TIMES, lsm=stopping(training))
        save(path, weights)
        print("decision rows", weights["n_rows"], "improved", weights["improved_rows"],
              "worse", weights["worse_rows"], "tree", weights["tree"])
        return
    weights = json.loads(path.read_text("utf8"))
    used = set()
    for f in training + selection + (test if a.mode == "test" else []):
        m = json.loads((f / "manifest.json").read_text("utf8"))
        ids = {m["first_seed"] + i + offset for offset in (0, m["gold_offset"]) for i in range(m["layouts"])}
        if used & ids:
            raise ValueError("Overlapping seeds")
        used.update(ids)
    hashes = {f.name: _hash(f / "outcomes.json") for f in training + selection}
    if [hashes[f.name] for f in training] != [r["outcomes_sha256"] for r in weights["training"]]:
        raise ValueError("Fit data changed")
    inputs = dict(weights_sha256=_hash(path), code=code, inputs=hashes)
    if a.mode == "select":
        if lock.exists():
            raise FileExistsError(lock)
        decision = choose([evaluate(f, weights) for f in selection])
        print("Frozen", decision)
        save(lock, dict(**decision, **inputs))
    else:
        selected = json.loads(lock.read_text("utf8"))
        if any(selected[k] != v for k,v in inputs.items()):
            raise ValueError("Frozen model, inputs or code changed")
        print("Primary gate", selected["gate"])
        for f in test:
            evaluate(f, weights)


if __name__ == "__main__":
    main()
