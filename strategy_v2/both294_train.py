"""Freeze a two-stage multi-target ExtraTrees policy on prior experiments only.
https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"

import json
from time import monotonic
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from strategy_v2.both294 import OUT, HEADS, ROOT, digest, infer, utility, decide, decode
from strategy_v2.both294_data import FIT, CHECK, archive, collect


PARAM = dict(n_estimators=64, min_samples_leaf=16, max_features=16, max_depth=12,
             n_jobs=2, random_state=294)


def dump(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), "utf8")


def export(model, x, name):
    # Concatenate ragged forests and store values only at leaves.
    ts = [m.tree_ for m in model.estimators_]
    start = np.cumsum([0]+[t.node_count for t in ts[:-1]], dtype=np.int32)
    w = dict(start=start, depth=np.array(max(t.max_depth for t in ts)))
    for k, attr in (("left", "children_left"), ("right", "children_right")):
        w[k] = np.concatenate([offset+np.where(getattr(t, attr) < 0, np.arange(t.node_count),
                                                getattr(t, attr)) for t, offset in zip(ts, start)]).astype("i")
    w["col"] = np.concatenate([np.maximum(t.feature, 0) for t in ts]).astype("i")
    w["cut"] = np.concatenate([t.threshold for t in ts])
    w["id"] = np.cumsum(np.concatenate([t.children_left < 0 for t in ts]), dtype=np.int32)-1
    w["leaf"] = np.concatenate([t.value[t.children_left < 0, :, 0] for t in ts])
    error = float(np.max(np.abs(model.predict(x)-infer(x, w))))
    assert error < 1.e-10
    path = OUT/(name+".npz")
    np.savez_compressed(path, **w)
    return dict(n=len(x), leaves=len(w["leaf"]), max_error=error, sha=digest(path))


def stack(rows):
    return {k: np.concatenate([a[k] for a in rows]) for k in rows[0]}


def fit(d):
    keep = d["keep"]
    x = d["x"][keep]
    y = d["y"][keep].reshape(len(x), -1)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return ExtraTreesRegressor(**PARAM).fit(x, y)


def main():
    start = monotonic()
    OUT.mkdir(exist_ok=True, parents=True)
    if (OUT/"model.json").exists():
        raise FileExistsError("model already frozen")
    report = dict(heads=HEADS, params=PARAM, policy=digest(ROOT/"both294.py"),
                  train=digest(__file__), data=digest(ROOT/"both294_data.py"),
                  sklearn=sklearn.__version__, sources={})
    rows = [[], []]
    check_labels = []
    seen = set()
    for exp, tag in FIT+CHECK:
        d = archive(exp, tag)
        boards = set(d["board"])
        assert not seen.intersection(boards)
        seen.update(boards)
        for late in (False, True):
            rows[int(late)].append(collect(d, late))
        report["sources"][exp+"/"+tag] = dict(
            boards=len(boards), holdout=(exp, tag) in CHECK,
            digest=digest(ROOT/"results"/exp/tag/"manifest.json"))
        if (exp, tag) in CHECK:
            check_labels.append(dict(board=d["board"], side=d["side"], role=d["role"],
                                     points=d["points"], score=d["score"],
                                     alert=(d["risk"] > d["first_base"][:, None, 4:7]).any(2)))
        print(exp, tag, round(monotonic()-start, 1), flush=True)
        del d
    out = stack(check_labels)
    for j, name in enumerate(("mid", "late")):
        train = stack(rows[j][:len(FIT)])
        check = stack(rows[j][len(FIT):])
        assert not set(train["board"]).intersection(check["board"])
        model = fit(train)
        pred = model.predict(check["x"])
        out.update({name+"_prediction": pred, name+"_truth": check["y"],
                    name+"_fresh": check["fresh"], name+"_keep": check["keep"]})
        del model
        print(name, "held out", round(monotonic()-start, 1), flush=True)
    np.savez_compressed(OUT/"history.npz", **out)
    report["history"] = digest(OUT/"history.npz")
    for j, name in enumerate(("mid", "late")):
        d = stack(rows[j])
        model = fit(d)
        report[name] = export(model, d["x"][d["keep"]], name)
        print(name, report[name], round(monotonic()-start, 1), flush=True)
        del model
    dump("model.json", report)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
