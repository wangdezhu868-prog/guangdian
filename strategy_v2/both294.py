"""Portable 105/111 s policy. NumPy only. Paths encode 3 * first + last.

Closed-loop re-evaluation with a vector of predicted measurements.
https://openreview.net/forum?id=rJLS7qKel
https://github.com/isl-org/DirectFuturePrediction
The measurement choices and weights are specific to this simulator.
"""
from pathlib import Path
from hashlib import sha256
import json

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "both294"
HEADS = ("win", "draw", "own_out", "own_in", "rival_out", "rival_in",
         "alert", "turn", "adverse_turn", "paired_gain")
MODES = ("both", "both_no_score", "both_no_turn", "both_result", "both_cap", "both_commit")
SIZES = {"x": (11, 66), "p": (32, 14), "h": (17,), "past": (11, 58)}
LIMIT = .025


def digest(path):
    with Path(path).open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def design(arg, late):
    n = len(arg["x"])
    for key, tail in SIZES.items():
        a = arg[key]
        if a.shape != (n, *tail) or a.dtype != np.float32 or not np.isfinite(a).all() or not n:
            raise ValueError(f"bad local input {key}")
    x, p, h, past = (arg[key] for key in SIZES)
    if (not np.isin(h, [0, 1]).all() or (h[:, -1] != int(late)).any() or
            any((h[:, a:b].sum(1) != 1).any() for a, b in ((0, 10), (10, 13), (13, 16))) or
            (not late and not (h[:, 13] == 1).all())):
        raise ValueError("stage or action encoding")
    # Side-normalized local tracks. Aggregate each team's observed value in
    # goal, near the entrance, and inside the lateral width of each car.
    obs = x[:, -1]
    masks = [p[:, :, 11] > .5, p[:, :, 12] > .5,
             (p[:, :, 0] < .26) & (abs(p[:, :, 1]) < .45),
             (p[:, :, 0] > .74) & (abs(p[:, :, 1]) < .45)]
    for car in (0, 2):
        masks.extend([abs(p[:, :, 0]-obs[:, None, car]) < .05,
                      abs(p[:, :, 1]-obs[:, None, car+1]) < .15])
    sums = [((m & (p[:, :, 13] > .5))[:, :, None]*p[:, :, 6:8]).sum(1) for m in masks]
    return np.column_stack((obs, h, x[:, :, :19].mean(1), x[:, :, :8].std(1),
                            past[:, -1, :19], past[:, :, :8].mean(1), *sums)).astype("f")


def infer(x, w):
    """Evaluate the exported sklearn splits with float32 input and double cuts."""
    trees = np.arange(len(w["start"]))[None]
    results = []
    for begin in range(0, len(x), 128):
        a = x[begin:begin+128]
        rows = np.arange(len(a))[:, None]
        idx = w["start"][trees]
        for _ in range(int(w["depth"])):
            go = a[rows, w["col"][idx]] <= w["cut"][idx]
            idx = np.where(go, w["left"][idx], w["right"][idx])
        results.append(w["leaf"][w["id"][idx]].mean(1, dtype=np.float64))
    return np.concatenate(results)


def decode(raw, late):
    y = raw.reshape(len(raw), 3 if late else 9, len(HEADS))
    heads = {name: y[:, :, i] for i, name in enumerate(HEADS)}
    for key in HEADS[2:6]:
        heads[key] = heads[key]*10.
    heads["paired_gain"] = heads["paired_gain"]*.5
    return heads


def utility(z):
    # Outcome and optional secondary goals. Opponent movement by itself is
    # never rewarded. Adverse turn is the joint expectation of movement and
    # lost regulation points, not a product of marginal estimates.
    base = z["win"] + .5*z["draw"] - .15*z["alert"]
    score = .008*(z["own_in"]-z["own_out"]+z["rival_out"]-z["rival_in"])
    turn = -.15*z["adverse_turn"]
    v = base + score + turn
    return dict(both=v, both_no_score=base+turn, both_no_turn=base+score,
                both_result=base, both_cap=np.where(z["alert"] <= z["alert"][:, :1], v, -1.e5),
                both_commit=v)


def decide(q, fresh, late):
    """At 105 s compare the best continuations, then revise at 111 s."""
    if q.shape != (len(fresh), 3 if late else 9) or not np.isfinite(q).all():
        raise ValueError("bad action values")
    def choose(v):
        return np.where(fresh & (v.max(1) > v[:, 0]+LIMIT), v.argmax(1), 0)
    if late:
        return choose(q), None
    menu = q.reshape(-1, 3, 3)
    first = choose(menu.max(2))
    return first, choose(menu[np.arange(len(first)), first])


class Both:
    def __init__(self, folder=OUT):
        folder = Path(folder)
        manifest = json.loads((folder / "model.json").read_text("utf8"))
        if manifest["heads"] != list(HEADS) or manifest["policy"] != digest(__file__):
            raise ValueError("frozen implementation mismatch")
        self.weights = []
        for k in ("mid", "late"):
            path = folder/(k+".npz")
            if digest(path) != manifest[k]["sha"]:
                raise ValueError("model checksum mismatch")
            with np.load(path, allow_pickle=False) as f:
                self.weights.append(dict(f))

    def run(self, arg, late):
        z = decode(infer(design(arg, late), self.weights[int(late)]), late)
        return z, utility(z)

    def act(self, arg, late, fresh, mode="both"):
        z, q = self.run(arg, late)
        first, plan = decide(q[mode], fresh, late)
        return first, plan, z
