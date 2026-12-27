"""Fit two small exit gates on CUDA from paired stay/exit match outcomes.

Pairwise outcome weighting follows the reward contrast in Luckett et al.
https://arxiv.org/abs/1902.05499 . We have both actions in simulation, so
use |exit - stay| times logistic loss with the sign as the target. This is
a logistic surrogate, not the paper's hinge-loss or propensity estimator.
https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html

The depth-two policy tree uses the empirical welfare objective described at
https://github.com/grf-labs/policytree . Search is exhaustive on a finite
quantile grid. The two rewards are observed paired simulator outcomes.
No private state, payoff or opponent identity is an inference feature.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F


L2 = 0.10
STEPS = 180
BINS = 12


def _logistic(x, delta):
    """Full-batch weighted BCE. Fold scaling into raw-feature coefficients."""
    mean = x.mean(0)
    scale = x.std(0, correction=0).clamp_min(1.e-3)
    z = (x - mean) / scale
    theta = x.new_zeros(x.size(1) + 1, requires_grad=True)
    optimizer = torch.optim.Adam([theta], lr=.05)
    target = (delta > 0).to(x.dtype)
    weights = delta.abs() / delta.abs().sum().clamp_min(.5)
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        score = z @ theta[:-1] + theta[-1]
        loss = F.binary_cross_entropy_with_logits(score, target, weight=weights, reduction="sum")
        # Penalize the intercept too. In a one-sided batch it stays finite.
        (loss + .5 * L2 * theta.square().sum()).backward()
        optimizer.step()
    raw = theta.detach()[:-1] / scale
    intercept = theta.detach()[-1] - mean @ raw
    return {"weights": raw.tolist(), "bias": float(intercept)}


@torch.no_grad()
def _tree(x, delta):
    """For every root, maximize left and right subtree welfare in parallel."""
    n, d = x.shape
    q = torch.arange(1, BINS, device=x.device, dtype=x.dtype) / BINS
    cut = torch.quantile(x, q, dim=0, interpolation="lower").reshape(-1)
    fid = torch.arange(d, device=x.device).repeat(BINS - 1)
    masks = (x.T[fid] <= cut[:, None]).to(x.dtype)
    # Index 0 means an unsplit node. Duplicated children make this portable
    # even if future features lie outside the original data range.
    masks = torch.cat([x.new_ones((1, n)), masks])
    fid = torch.cat([fid.new_zeros(1), fid])
    cut = torch.cat([cut.new_zeros(1), cut])
    const = torch.arange(len(cut), device=x.device) == 0
    changed = (delta != 0).to(x.dtype)
    min_rows = max(8, math.ceil(n / BINS))
    min_changes = (changed.sum() / 16.).ceil().clamp_min(3.)

    def best_child(parent):
        count_left = parent @ masks.T
        count_right = parent.sum(1, keepdim=True) - count_left
        changed_left = (parent * changed) @ masks.T
        changed_right = (parent * changed).sum(1, keepdim=True) - changed_left
        valid = ((count_left >= min_rows) & (count_right >= min_rows)
                 & (changed_left >= min_changes) & (changed_right >= min_changes))
        gain_left = (parent * delta) @ masks.T
        gain_right = (parent * delta).sum(1, keepdim=True) - gain_left
        # Baseline outcome is constant across candidate trees. A leaf exits
        # exactly when the sum of its observed exit-minus-stay rewards is >0.
        welfare = gain_left.relu() + gain_right.relu()
        value, split = welfare.masked_fill(~(valid | const), -torch.inf).max(1)
        rows = torch.arange(len(cut), device=x.device)
        left = gain_left[rows, split] > 0
        right = torch.where(split == 0, left, gain_right[rows, split] > 0)
        return value, split, torch.stack([left, right], 1), valid[0]

    lv, ls, la, root_valid = best_child(masks)
    rv, rs, ra, _ = best_child(1. - masks)
    root = (lv + rv).masked_fill(~(root_valid | const), -torch.inf).argmax()
    # Duplicate the left child when an unsplit root won a tie.
    child = torch.where(root == 0, ls[root], rs[root])
    codes = torch.stack([root, ls[root], child])
    actions = torch.cat([la[root], torch.where(root == 0, la[root], ra[root])])
    return {"features": fid[codes].tolist(), "thresholds": cut[codes].tolist(),
            "exits": actions.long().tolist()}


def predict(model, x):
    """Reference CUDA inference from the exact serialized coefficients."""
    if "weights" in model:
        return x @ x.new_tensor(model["weights"]) + model["bias"] > 0
    feature = torch.tensor(model["features"], device=x.device, dtype=torch.long)
    threshold = x.new_tensor(model["thresholds"])
    decisions = (x[:, feature] > threshold).long()
    root = decisions[:, 0]
    child = decisions.gather(1, (1 + root).unsqueeze(1)).flatten()
    return x.new_tensor(model["exits"])[2 * root + child].bool()


def _read(folder, feature_names):
    manifest = (folder / "manifest.json").read_bytes()
    outcomes = (folder / "outcomes.json").read_bytes()
    meta, raw = json.loads(manifest), json.loads(outcomes)
    names = meta["features"]
    if not names or len(set(names)) != len(names) or (feature_names is not None and names != feature_names):
        raise ValueError(f"Inconsistent feature order in {folder}")
    t = len(meta["times"])
    n = 2 * meta["layouts"] * len(meta["opponents"])
    x, eligible, points = (torch.tensor(raw[key], dtype=torch.float32, device="cuda")
                           for key in ("features", "eligible", "points"))
    if (not t or not n or x.shape != (t, n, len(names)) or eligible.shape != (t, n)
            or points.shape != (t + 1, n)):
        raise ValueError(f"Inconsistent trial shape in {folder}")
    if not ((eligible == 0) | (eligible == 1)).all():
        raise ValueError("Eligibility must be binary")
    if not ((points == -1) | (points == 0) | (points == .5) | (points == 1)).all():
        raise ValueError("Expected invalid -1, loss 0, pending 0.5 or win 1")
    mask = eligible.bool() & (points[0] >= 0) & (points[1:] >= 0)
    inputs = x[mask]
    if not torch.isfinite(inputs).all():
        raise ValueError(f"Nonfinite local features in {folder}")
    y = (points[1:] - points[0])[mask]
    provenance = {k: meta[k] for k in ("first_seed", "layouts", "opponents", "times", "dr")}
    provenance.update(manifest_sha256=sha256(manifest).hexdigest(), outcomes_sha256=sha256(outcomes).hexdigest(),
                      eligible_valid_by_time=mask.sum(1).tolist(), changed_by_time=((points[1:] != points[0]) & mask).sum(1).tolist())
    return names, inputs, y, provenance


def fit(folders: list[Path]) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("Exit fitting requires CUDA")
    if not folders:
        raise ValueError("Provide paired training trials")
    names, inputs, labels, training = None, [], [], []
    for folder in folders:
        names, x, delta, source = _read(Path(folder), names)
        inputs.append(x)
        labels.append(delta)
        training.append(source)
    x = torch.cat(inputs)
    delta = torch.cat(labels)
    if not len(delta):
        raise ValueError("No eligible decision with both counterfactuals valid")
    models = {"logistic": _logistic(x, delta), "tree": _tree(x, delta)}
    diagnostics = {}
    for key, model in models.items():
        decisions = predict(model, x)
        diagnostics[key] = {"exits": int(decisions.sum()), "sum_delta": float(delta[decisions].sum())}
    return dict(**models, features=names, training=training, n_rows=len(delta),
                improved_rows=int((delta > 0).sum()), worse_rows=int((delta < 0).sum()),
                device=torch.cuda.get_device_name(), source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                hyperparameters=dict(logistic_l2=L2, steps=STEPS, quantile_bins=BINS),
                training_decisions_only=diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = fit(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps({k: result[k] for k in ("n_rows", "improved_rows", "worse_rows",
                                              "training_decisions_only", "logistic", "tree")}))
