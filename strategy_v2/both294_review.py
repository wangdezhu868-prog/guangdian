"""Historical archive holdout, grouped by board. Never reads new evaluation data."""
import json

import numpy as np

from strategy_v2.both294 import ROOT, OUT, HEADS, decode, utility, decide, digest
from strategy_v2.both294_data import archive, inputs
from strategy_v2.both294_guard import fallback
from strategy_v2.pulse_data import join
from strategy_v2.reserve_backward import infer, select, restore, design


def forecasts(h, name, selected):
    late = name == "late"
    keep = h[name+"_keep"] & selected
    truth = decode(h[name+"_truth"][keep], late)
    pred = decode(h[name+"_prediction"][keep], late)
    result = dict(prefixes=int(keep.sum()))
    for k in HEADS:
        y = truth[k]
        p = pred[k]
        if k in ("turn", "adverse_turn"):
            # Compare actual interventions to continuing, not trivial self-pairs.
            sel = [1, 2] if late else [3, 6]
            y, p = y[:, sel], p[:, sel]
        result[k] = dict(actual=float(y.mean()), predicted=float(p.mean()),
                         mae=float(abs(y-p).mean()), mse=float(((y-p)**2).mean()),
                         zero_mse=float((y**2).mean()))
    return result


def historical_choices(h):
    def head(name):
        return utility(decode(h[name+"_prediction"], name == "late"))
    mid, late = head("mid"), head("late")
    r = np.arange(len(h["board"]))
    ans = {}
    for name in mid:
        a, plan = decide(mid[name], h["mid_fresh"], False)
        ix = 3*r+a
        fresh = h["late_fresh"][ix]
        b = (np.where(fresh, plan, 0) if name == "both_commit"
             else decide(late[name][ix], fresh, True)[0])
        ans[name] = 3*a+b
    return ans


def interval(d, valid, diff):
    # Board bootstrap within domains keeps sides and opponent roles together.
    rng = np.random.default_rng(294)
    num, den = np.zeros((2, 16384))
    for tag in (0, 1):
        use = d["domain"] == tag
        board, idx = np.unique(d["board"][use], return_inverse=True)
        count = np.bincount(idx, weights=valid[use])
        total = np.bincount(idx, weights=(valid*diff)[use])
        draws = rng.integers(len(board), size=(len(num), len(board)))
        num += total[draws].sum(1)
        den += count[draws].sum(1)
    return np.percentile(100*num/den, [2.5, 97.5]).tolist()


def paired(d, choices, other, policy="both"):
    r = np.arange(len(d["board"]))
    a, b = (r, choices[policy]), (r, choices[other])
    ok = (d["role"] < 8) & d["valid"][a] & d["valid"][b]
    w = d["win"].astype(int)
    diff = w[a]-w[b]
    score = d["score"][a].astype(float)-d["score"][b].astype(float)
    alert = d["alert"].astype(int)
    return dict(n=int(ok.sum()), changes=int(((a[1] != b[1]) & ok).sum()),
                wins=int(w[a][ok].sum()), opposite_wins=int(w[b][ok].sum()),
                plus=int(((diff > 0) & ok).sum()), minus=int(((diff < 0) & ok).sum()),
                pp=float(diff[ok].mean()*100), ci95=interval(d, ok, diff),
                alert_delta=int((alert[a]-alert[b])[ok].sum()),
                mean_score_delta=score[ok].mean(0).tolist())


def inspect():
    model = json.loads((OUT/"model.json").read_text("utf8"))
    assert model["history"] == digest(OUT/"history.npz")
    with np.load(OUT/"history.npz") as z:
        h = dict(z)
    paths = historical_choices(h)
    actual, refs = [], []
    old_late = []
    for j, tag in enumerate(("fixed", "noise")):
        folder = ROOT / "results" / "reply294" / tag
        with np.load(folder/"outcomes.npz") as z:
            t = {k: z[k] for k in ("board", "side", "role", "valid", "alert", "score", "win")}
            t["domain"] = np.full(len(t["board"]), j)
            actual.append(t)
        with np.load(folder/"choices.npz") as z:
            refs.append({k: z[k] for k in ("whole", "reply")})
        arg, fresh = inputs(archive("reply294", tag), True)
        old_late.append(select(infer(design(arg), restore("late")), fresh))
    paths.update(join(refs))
    old = np.concatenate(old_late)
    rows = np.arange(len(paths["whole"]))
    np.testing.assert_array_equal(old[3*rows+paths["whole"]//3], paths["whole"]%3)
    first = fallback(decode(h["mid_prediction"], False),
                     paths["both"]//3, paths["whole"]//3, False)
    leaf = decode(h["late_prediction"], True)
    last = decide(utility(leaf)["both"], h["late_fresh"], True)[0]
    paths["both_guard"] = 3*first+fallback(leaf, last, old, True)[3*rows+first]
    d = join(actual)
    for k in ("board", "side", "role", "score", "alert"):
        np.testing.assert_array_equal(h[k], d[k])
    ext = h["role"] < 8
    mid = forecasts(h, "mid", ext)
    reached = (np.repeat(ext, 3) &
               (np.tile(np.arange(3), len(ext)) == np.repeat(paths["both"]//3, 3)))
    late = forecasts(h, "late", reached)
    report = dict(
        scope="Out-of-archive predictions from the first seven datasets, before refit on all nine.",
        compare={k: paired(d, paths, k) for k in paths if k != "both"},
        exploratory_guard_after_review=paired(d, paths, "whole", "both_guard"),
        mid=mid, late=late, model=digest(OUT/"model.json"))
    np.savez_compressed(OUT/"historical_choices.npz", **paths)
    (OUT/"review.json").write_text(json.dumps(report, indent=2, allow_nan=False), "utf8")
    for name, value in report["compare"].items():
        print(name, value)
    return report


if __name__ == "__main__":
    inspect()
