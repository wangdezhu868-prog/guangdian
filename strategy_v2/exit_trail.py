"""Alternative supervision: infer P(currently behind) from the own robot's sensors."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from strategy_v2.exit_decide import _read
from strategy_v2.exit_gates import FEATURES, TIMES
from strategy_v2.paired_review import ROOT, save


def samples(folder):
    x, ok, points = _read(folder, rewards=True)
    ok = ok & (points[0] >= 0)
    before = json.loads((folder / "outcomes.json").read_text("utf8"))["before"]
    own, opp = x.new_tensor(before).unbind(-1)
    # Privileged supervision at training time only. No mapping from identity to policy.
    return x[ok], (own < opp)[ok].double()


def fit_trail(root):
    training = [root / k for k in ("train", "train_dr")]
    x, y = [torch.cat(v) for v in zip(*(samples(f) for f in training))]
    mu, sigma = x.mean(0), x.std(0, correction=0).clamp_min(.001)
    z = (x-mu)/sigma
    theta = x.new_zeros(x.shape[1]+1, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=.05)
    for _ in range(200):
        score = z @ theta[:-1] + theta[-1]
        loss = F.binary_cross_entropy_with_logits(score, y) + .01*theta[:-1].square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    w = theta.detach()[:-1]/sigma
    b = float(theta.detach()[-1] - mu @ w)
    diagnostics = {}
    for k in ("select", "select_dr"):
        u, label = samples(root / k)
        p = torch.sigmoid(u @ w + b)
        take = (u @ w + b > .35) & (u[:,0]*30 >= 9.) & ((u[:,6]<.5) | (u[:,2]<.05))
        diagnostics[k] = dict(samples=len(p), behind=int(label.sum()), high=int(take.sum()),
                              high_behind=int(label[take].sum()), brier=float(((p-label)**2).mean()),
                              constant_brier=float(((label-y.mean())**2).mean()))
    out = root / "trail"
    out.mkdir(parents=True, exist_ok=True)
    if (out/"selection.json").exists():
        raise FileExistsError("Already frozen")
    weights = dict(features=FEATURES, times=TIMES, logistic=dict(weights=w.tolist(), bias=b),
                   objective="P(own score < opponent score at decision)", n_rows=len(y),
                   positives=int(y.sum()), diagnostics=diagnostics)
    save(out / "weights.json", weights)
    digest = lambda f: sha256(f.read_bytes()).hexdigest()
    save(out / "selection.json", dict(gate="logistic_safe", threshold_logit=.35,
         threshold_probability=float(torch.sigmoid(x.new_tensor(.35))),
         code={s:digest(ROOT/(s+".py")) for s in ("exit_gates", "exit_trail", "exit_decide", "exit_stats")},
         inputs={f.name:digest(f/"outcomes.json") for f in training},
         weights_sha256=digest(out / "weights.json")))
    print(diagnostics)
    print("Standardized coefficients", sorted(zip(FEATURES, theta[:-1].tolist()), key=lambda row:-abs(row[1]))[:8])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT/"results"/"dynamic_guard")
    fit_trail(parser.parse_args().root)
