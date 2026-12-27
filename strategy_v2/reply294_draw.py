"""A 102 s golden-goal prior. Deployment uses NumPy, no opponent ID or referee.

Training references
https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np


BASE = Path(__file__).resolve().parent / "results"
OUT = BASE / "reply294" / "draw"
OLD = [(name, tag) for name in ("reserve", "confirm294") for tag in ("fixed", "noise")]
OLD += [("whole294", tag) for tag in ("standard", "random")]
NEW = ("fixed", "noise")
KEYS = ("role", "board", "side")
SEED = 294
C = 0.0002


def features(tape, side):
    """Only observable opponent tracking statistics and the car's known color."""
    t = np.asarray(tape)
    s = np.asarray(side)
    if (t.shape != (len(s), 171, 58) or not np.isin(s, [0, 1]).all()
            or not np.isfinite(t).all()):
        raise ValueError("expected local tape [N,171,58] and own color [N]")
    out = [s.astype(float)]
    for segment in (t[:, :31], t[:, 31:]):
        x, y, vx, vy, available = np.moveaxis(segment[:, :, 2:7].astype(float), 2, 0)
        ok = available > .5
        count = np.maximum(ok.sum(1), 1)
        out.append(ok.mean(1))
        for value in (x, abs(y), np.hypot(vx, vy), abs(vx), abs(vy),
                      (x > .70) & (abs(y) < .58), (x < .33) & (abs(y) < .58)):
            out.append((value * ok).sum(1) / count)
    return np.column_stack(out)


def _logistic(x, weight, bias):
    return 1 / (1 + np.exp(-np.clip(x @ weight + bias, -40, 40)))


def predict(tape, side, path=OUT / "model.npz"):
    x = features(tape, side)
    with np.load(path, allow_pickle=False) as model:
        return _logistic(x, model["weight"], model["bias"]).astype("f")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), "utf8")


def ordered(exp, tag):
    folder = BASE / exp / tag
    m = json.loads((folder / "manifest.json").read_text("utf8"))
    files = m.get("files", {"data.npz": m.get("sha")})
    for name, sha in files.items():
        if digest(folder / name) != sha:
            raise ValueError(f"input digest mismatch {folder / name}")
    wk = exp == "whole294"
    with np.load(folder / ("prefix.npz" if wk else "data.npz")) as z:
        keys = {k: z[k] for k in KEYS}
        if not wk:
            tape = z["tape"]
    if wk:
        with np.load(folder / "pass0.npz") as a, np.load(folder / "pass1.npz") as b:
            tape = a["tape"]
            np.testing.assert_array_equal(tape, b["tape"])
    n = m["layouts"]
    r = np.arange(n * 2 * len(m["roles"]))
    for k, expected in zip(KEYS, (r // (2*n), m["seed"] + (r//2) % n, r % 2)):
        np.testing.assert_array_equal(keys[k], expected)
    return keys, tape, m


def labels(exp, tag, m):
    path = BASE / exp / (tag + "_gold.json")
    q = json.loads(path.read_text("utf8"))
    if ((q["seed"], q["dr"], q["n"], q["rivals"], q["plan"]) !=
            (m["seed"] + 800000, m["dr"], m["layouts"], m["roles"][:8], m["plan"])):
        raise ValueError(f"gold protocol mismatch {path}")
    z = q["result"]
    winner, valid = np.asarray(z["winner"]), np.asarray(z["valid"], bool)
    if (winner.shape != (16*q["n"],) or valid.shape != winner.shape
            or not np.isin(winner[valid], [-1, 0, 1]).all()
            or np.any(np.asarray(z["health"])[valid])):
        raise ValueError("invalid winner labels")
    y = (winner == np.arange(len(winner)) % 2).astype(int)
    return valid, y, int(((winner == -1) & valid).sum())


def train(x, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(C=C, solver="lbfgs", tol=1e-9, max_iter=500).fit(scaler.transform(x), y)
    w = clf.coef_[0] / scaler.scale_
    b = clf.intercept_[0] - scaler.mean_ @ w
    np.testing.assert_allclose(clf.predict_proba(scaler.transform(x))[:, 1],
                               _logistic(x, w, b), atol=1e-10)
    return w, b


def fit():
    import sklearn
    from sklearn.model_selection import GroupKFold
    OUT.mkdir(parents=True, exist_ok=True)
    rows, provenance = [], {}
    for exp, tag in OLD:
        keys, tape, m = ordered(exp, tag)
        ok, y, unresolved = labels(exp, tag, m)
        rows.append(dict(x=features(tape, keys["side"])[:len(y)][ok], y=y[ok],
                         **{k: v[:len(y)][ok] for k, v in keys.items()}))
        provenance[exp + "/" + tag] = dict(n=int(ok.sum()), unresolved=unresolved,
            manifest=digest(BASE / exp / tag / "manifest.json"),
            gold=digest(BASE / exp / (tag + "_gold.json")))
    data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    x, y, groups = data.pop("x"), data["y"], data["board"]
    if len(np.unique(groups)) != 576:
        raise ValueError("unexpected training board count")
    fold = np.full(len(y), -1)
    p, p0, side_only = [np.empty(len(y)) for _ in range(3)]
    for i, (tr, va) in enumerate(GroupKFold(6, shuffle=True, random_state=SEED).split(x, y, groups)):
        assert not set(groups[tr]) & set(groups[va])
        fold[va] = i
        p[va] = _logistic(x[va], *train(x[tr], y[tr]))
        side_only[va] = _logistic(x[va, :1], *train(x[tr, :1], y[tr]))
        p0[va] = y[tr].mean()
    assert (fold >= 0).all()
    np.savez_compressed(OUT / "oof.npz", **data, p=p, p0=p0, fold=fold, side_only=side_only)
    w, b = train(x, y)
    sw, sb = train(x[:, :1], y)
    np.savez(OUT / "model.npz", weight=w, bias=b, p0=y.mean(), side_weight=sw, side_bias=sb)
    save("lock.json", dict(sklearn=sklearn.__version__, C=C, folds=6, seed=SEED, sources=provenance,
        model=digest(OUT/"model.npz"), implementation=digest(__file__),
        primary="All valid external PPO golden trials pooled, Brier vs old mean. No threshold tuning.",
        evaluation="reply294 fixed + noise, by domain and pooled. Grouped by board. Unresolved non-win."))
    print("old rows", len(y), "p0", y.mean(), flush=True)


def export():
    lock = json.loads((OUT / "lock.json").read_text("utf8"))
    assert lock["model"] == digest(OUT/"model.npz") and lock["implementation"] == digest(__file__)
    with np.load(OUT / "oof.npz") as d:
        used = set(d["board"])
    for tag in NEW:
        keys, tape, _ = ordered("reply294", tag)
        fresh = set(keys["board"])
        assert not used.intersection(fresh)
        used.update(fresh)
        p = predict(tape, keys["side"])
        with np.load(OUT / "model.npz") as m:
            p0 = np.full_like(p, m["p0"])
        np.savez_compressed(OUT / (tag + ".npz"), **keys, p=p, p0=p0)
        print(tag, len(p), "p range", p.min(), p.max(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["fit", "export"])
    task = parser.parse_args().task
    if task == "fit":
        fit()
    else:
        export()
