"""Post-hoc alert diagnostics, independent of the frozen driving policy.

Menon et al., ICLR 2021; https://github.com/google-research/google-research/tree/master/logit_adjustment
"""
from hashlib import sha256
import json

import numpy as np
import onnxruntime as ort
import torch

from strategy_v2.mind_goal import GOALS, zones
from strategy_v2.mind_net import OUT, labels


def metrics(target, guess):
    counts = np.bincount(4 * target + guess, minlength=16).reshape(4, 4)
    hit = counts.diagonal()
    recall = hit / counts.sum(1).clip(1)
    precision = hit / counts.sum(0).clip(1)
    return dict(n=len(target), accuracy=float(hit.sum()/len(target)),
                mean_recall=float(recall[counts.sum(1)>0].mean()),
                recall=recall.tolist(), precision=precision.tolist(), counts=counts.tolist())


def evaluate():
    torch.set_num_threads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    dst = OUT / "intent"
    paths = (OUT / "model" / "opponent.onnx", dst / "goal.onnx")
    opp, goal = [ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"]) for p in paths]
    segments = []
    for tag in ("normal", "randomized"):
        folder = OUT / tag
        seed = json.loads((folder/"manifest.json").read_text("utf8"))["seed"]
        data = torch.load(folder/"data.pt", weights_only=True, map_location="cpu")
        _, ok = labels(data)
        segments.append((data["history"][ok], zones(data)[ok, 0], (data["board"][ok]-seed)%8))
    x, z, split = [torch.cat(a).numpy() for a in zip(*segments)]
    priors = np.eye(4)[z[split>1]].mean(0)
    assert priors.min()>0
    rows = split<2
    pred = []
    for h in x[rows]:
        cmd = opp.run(["pred"], {"history":h[None]})[0]
        pred.append(goal.run(["zone"], {"history":h[None], "forecast":cmd})[0][0, 0])
    pred = np.asarray(pred)
    z, va, te = z[rows], split[rows]==1, split[rows]==0
    report = dict(classes=GOALS, priors=priors.tolist(), weights=[], horizons=[],
                  hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in paths},
                  scope="Exploratory alert, natural arm only. Not a control signal or probability.")
    for j,t in enumerate((1.2, 3., 4.8)):
        def score(mask, alpha):
            y = (pred[mask, j]*priors[j]**(-alpha)).argmax(1)
            return metrics(z[mask,j], y)
        grid = [0., .25, .5, .75, 1.]
        val = [score(va,a)["mean_recall"] for a in grid]
        alpha = grid[int(np.argmax(val))]
        report["weights"].append((priors[j]**(-alpha)).tolist())
        # A second, conservative signal may abstain. Freeze threshold on validation.
        def pressure(mask, threshold):
            yes = z[mask,j]==2
            calls = pred[mask,j,2]>=threshold
            hits = int(np.sum(calls & yes))
            return dict(threshold=threshold, positives=int(yes.sum()), calls=int(calls.sum()),
                        hits=hits, precision=hits/max(1,int(calls.sum())), recall=hits/max(1,int(yes.sum())))
        options = [pressure(va,i/100.) for i in range(1,101)]
        candidates = [m for m in options if m["precision"]>=.75 and m["calls"]>=25]
        fixed = max(candidates,key=lambda m:(m["recall"],m["precision"]),default=None)
        report["horizons"].append(dict(seconds=t, grid=grid, validation=val, alpha=alpha,
                                       original=score(te,0), alert=score(te,alpha),
                                       cautious_validation=fixed,
                                       cautious_test=pressure(te,fixed["threshold"]) if fixed else None))
        print(t,alpha,report["horizons"][-1]["alert"])
    (dst/"balance.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    evaluate()
