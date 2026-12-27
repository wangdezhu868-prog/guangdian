"""Fixed inference for paired physical branches. No fitting or outcome loading."""
from functools import lru_cache
from pathlib import Path
import argparse
import json

import numpy as np

from strategy_v2.both294 import OUT, ROOT, MODES, Both, digest, decide
from strategy_v2.both294_data import inputs
from strategy_v2.reserve_inputs import features
from strategy_v2.reply294_policy import Planner, recommendations
from strategy_v2.both294_guard import fallback


READ = ("side", "tape", "first_act", "mid_x", "mid_tracks", "mid_stage",
        "mid_ready", "mid_act", "x", "tracks", "stage", "ready")
MODES_ALL = MODES + ("both_guard", "whole", "reply")
SEAL = OUT / "seal.json"


def seal():
    files = ["both294.py", "both294_data.py", "both294_train.py", "both294_eval.py", "both294_guard.py",
             "reserve_inputs.py", "flow_features.py", "reply294_policy.py", "reserve_tree.py",
             "relay_tree.py", "reserve_backward.py", "results/both294/model.json",
             "results/reply294/model/full.json", "results/reply294/model/full.onnx",
             "results/reserve/model/back.json", "results/reserve/model/back_greedy.npz",
             "results/reserve/model/back_late.npz"]
    return dict(primary="both", paths=list(MODES_ALL), checksum={p: digest(ROOT/p) for p in files},
                scope="102 selector unchanged, 105 branch plus one reachable 111 continuation per method",
                controls="whole and reply from frozen models. No opponent identity, future observations or scores.")


@lru_cache(maxsize=1)
def models():
    if json.loads(SEAL.read_text("utf8")) != seal():
        raise ValueError("both294 evaluation checksum mismatch")
    return Both(), Planner(ROOT/"results/reply294/model", ROOT/"results/reserve/model", False)


def late_inputs(d, ix):
    """Access only the actual parent of each method's first recommendation."""
    r, a = np.divmod(ix, 3)
    slot = (r, 3*a)
    x, p, h = features(d["x"][slot], d["tracks"][slot], d["side"][r], d["stage"][slot],
                       d["first_act"][r], d["mid_act"][r, a], True)
    return dict(x=x, p=p, h=h, past=d["mid_x"][r, 0]), d["ready"][slot]


def actions(arg, fresh, late, new, previous):
    heads, q = new.run(arg, late)
    _, baseline = previous.batch(arg, late)
    moves = {k: decide(q[k], fresh, late) for k in MODES}
    for k in ("whole", "reply"):
        moves[k] = recommendations(baseline[k], fresh, late)[:2]
    moves["both_guard"] = fallback(heads, moves["both"][0], moves["whole"][0], late), None
    return moves


def choices(d):
    """Accept an open data.npz or dictionary. Return one path 0..8 per method."""
    new, previous = models()
    local = {k: d[k] for k in READ}
    mid, fresh = inputs(local)
    first = actions(mid, fresh, False, new, previous)
    rows = np.arange(len(fresh))
    parents = np.stack([3*rows+first[k][0] for k in MODES_ALL])
    unique, inverse = np.unique(parents.ravel(), return_inverse=True)
    late, last = late_inputs(local, unique)
    update = actions(late, last, True, new, previous)
    paths = {}
    for k, ix in zip(MODES_ALL, inverse.reshape(parents.shape)):
        a, plan = first[k]
        if not np.array_equal(local["mid_act"][rows, a], a):
            raise ValueError("requested parent action was not executed")
        b = np.where(last[ix], plan, 0) if k == "both_commit" else update[k][0][ix]
        paths[k] = (3*a+b).astype(np.int64)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    if args.source == "freeze":
        if SEAL.exists():
            raise FileExistsError(SEAL)
        SEAL.write_text(json.dumps(seal(), indent=2), "utf8")
        print(digest(SEAL))
        return
    if not args.name or not args.name.isidentifier():
        raise ValueError("give a simple run name")
    folder = OUT/args.name
    with np.load(Path(args.source), allow_pickle=False) as z:
        paths = choices(z)
    folder.mkdir(exist_ok=False)
    np.savez_compressed(folder/"choices.npz", **paths)
    print(folder/"choices.npz")


if __name__ == "__main__":
    main()
