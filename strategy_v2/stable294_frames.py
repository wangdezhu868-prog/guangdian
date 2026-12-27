"""Standalone HTML playback of the 102..120 second Mini294 counterfactuals.

Final rendering only reads the archived outputs. The optional preview uses
old replay data with CPU ONNX predictions, never the new evaluation set.
"""
import argparse
import base64
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"/"stable294"
NAMES = ("whole", "safe_net", "both_guard", "both")
RAW = ("start", "first_mm", "mid_mm", "mm", "color", "value", "first_base",
       "mid_info", "info", "mid_position", "position", "final", "stop", "points",
       "board", "role", "side", "first_act")
STAGES = ("mid", "late")


def digest(f):
    h = sha256()
    with Path(f).open("rb") as s:
        for block in iter(lambda: s.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(f):
    return f.read_text(encoding="utf8")


def load_json(f):
    return json.loads(read(f))


def compact(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False, ensure_ascii=True).replace("<", "\\u003c")


def checked(f, expected):
    if digest(f) != expected:
        raise ValueError(f"Archive checksum mismatch: {f}")


def archived(tag, directory, report):
    base = directory/tag
    checked(base/"results.json", report["sources"][tag])
    result = load_json(base/"results.json")
    checked(directory/"comparison.json", result["seal"])
    manifest = load_json(base/"manifest.json")
    if result["proof"]["sample"] != manifest["sha"]:
        raise ValueError("Results and archive sample disagree")
    checked(base/"data.npz", manifest["sha"])
    with np.load(base/"data.npz", allow_pickle=False) as f:
        raw = {k: f[k] for k in RAW}
    tables = []
    for stem in ("outcomes", "choices", "output"):
        path = base/(stem+".npz")
        checked(path, result[stem])
        with np.load(path, allow_pickle=False) as f:
            tables.append(dict(f))
    return encode(raw, *tables, noise=(tag == "noise"))


def integers(x):
    return np.rint(np.asarray(x)).astype(int).tolist()


def permille(x):
    return integers(np.asarray(x)*1000.)


def goal_masks(pos, color):
    """Exact membership before millimetre rounding, one 32-bit mask per frame."""
    c = color[:, None]
    x, y = pos[..., 0], pos[..., 1]
    yes = (y > .7335) & (y < 1.2665) & np.where(
        c == 1, (x > .0335) & (x < .3665), (x > 2.6335) & (x < 2.9665))
    return (yes.astype(np.int64) << np.arange(32)).sum(-1)


def forecast(out, i, late):
    prefix = "late_" if late else "mid_"

    def get(k):
        return out[prefix+k][i]

    # Each stored late record describes ONLY the 105 s parent selected by safe_net.
    pairs = get("pairs")
    if not np.array_equal(pairs[0]//5, pairs[1]//5):
        raise ValueError("Counterfactuals do not share a reference action")
    actual = np.vstack((pairs[:1]//5, pairs % 5))
    err = [int(round(np.linalg.norm(get(k)-get("where"))*1000)) for k in ("prior", "short_prior")]
    directions = np.concatenate((get("natural")[None], get("other")), axis=0)
    return dict(ready=bool(get("ready")), eligible=bool(get("eligible")),
                before=int(get("before")), intent=permille(np.stack([get("intent"), get("short_intent")])),
                error=err, actual=integers(actual), prob=permille(directions),
                turn=permille(get("prob_turn")), short=permille(get("short_turn")),
                net=permille(get("net_flows")), tree=permille(get("tree_flows")),
                truth=integers(get("flows")))


def verify_parent_labels(raw, output, paths, masks):
    """Cross-check the 105/111 observations and the per-disc flow orientation."""
    n = len(paths)
    r = np.arange(n)
    safe_parent = paths[:, 1]//3
    team = raw["side"]
    is_ours = raw["color"] == 1+team[:, None]
    pips = np.arange(32)
    for late, name in enumerate(STAGES):
        idx = 3*safe_parent if late else np.zeros(n, dtype=int)
        xy = raw["mid_mm"][r, safe_parent, -1, :4] if late else raw["first_mm"][:, -1, :4]
        depth = np.where(team == 0, xy[:, 2], 3000-xy[:, 0])
        lateral = np.where(team == 0, xy[:, 3], xy[:, 1])-1000
        np.testing.assert_allclose(1000*output[name+"_where"], np.column_stack((depth, lateral)), atol=.001)
        count = 3 if late else 9
        entry = masks["position" if late else "mid_position"][r, idx]
        start = ((entry[:, None] >> pips) & 1).astype(bool)
        leaf = (r[:, None], idx[:, None]+np.arange(count))
        end = ((masks["final"][leaf][:, :, None] >> pips) & 1).astype(bool)
        actual = np.stack([
            ((change & owner[:, None])*raw["value"][:, None]).sum(2)
            for owner in (is_ours, ~is_ours)
            for change in (start[:, None] & ~end, ~start[:, None] & end)
        ], -1)
        valid = raw["points"][leaf] >= 0
        np.testing.assert_allclose(output[name+"_flows"][valid], actual[valid], atol=1.e-4)


def encode(raw, game, choices, output, noise):
    for key in ("side", "board", "role"):
        np.testing.assert_array_equal(game[key], raw[key])
    np.testing.assert_array_equal(game["first"], raw["first_act"])
    np.testing.assert_array_equal(choices["safe_net"], 3*output["mid_selected"]+output["late_selected"])
    paths = np.stack([choices[k] for k in NAMES], axis=1)
    if not np.isin(paths, np.arange(9)).all():
        raise ValueError("Unsupported action path")
    for stage, size in zip(STAGES, (9, 3)):
        for name in ("net_flows", "tree_flows", "flows"):
            if output[stage+"_"+name].shape != (len(paths), size, 4):
                raise ValueError(f"Invalid flow shape: {stage}_{name}")
    valid = game["valid"][np.arange(len(paths))[:, None], paths].astype(bool)
    masks = {k: goal_masks(raw[k], raw["color"]) for k in ("mid_position", "position", "stop", "final")}
    verify_parent_labels(raw, output, paths, masks)
    rows = []
    for i in np.flatnonzero(valid[:, 0] & valid[:, 1:].any(1)):
        safe = int(paths[i, 1])
        parent = safe//3
        recorded = np.where(valid[i], paths[i], -1)
        useful = sorted(set(int(k) for k in recorded if k >= 0))
        initial = np.concatenate((raw["start"][i, None], raw["first_mm"][i]))
        groups = [initial]
        routes = {}
        for leaf in useful:
            a = leaf//3
            tail = raw["mm"][i, leaf]
            settle = np.r_[tail[-1, :4], np.rint(raw["final"][i, leaf].reshape(-1)*1000).astype(int)]
            groups.extend((raw["mid_mm"][i, a], tail, settle[None]))
            stop = game["at_stop"][i, leaf]
            final = game["score"][i, leaf]
            # Parent-specific exact scores. Intermediate frames are approximate.
            checkpoint = [raw["first_base"][i, 2:4], raw["mid_info"][i, 0, 2:4],
                          raw["info"][i, 3*a, 2:4], stop, final]
            routes[leaf] = dict(offset=6+26*len(routes), scores=integers(checkpoint),
                mask=[int(masks["mid_position"][i, 0]), int(masks["position"][i, 3*a]),
                      int(masks["stop"][i, leaf]), int(masks["final"][i, leaf])],
                win=int(game["win"][i, leaf]), warnings=int(game["warnings"][i, leaf]),
                allWarnings=int(game["match_warnings"][i, leaf]))
        mid, late = (forecast(output, i, b) for b in (False, True))
        legal = (raw["points"][i, :9] >= 0).reshape(3, 3)
        mid["available"] = legal.any(1).tolist()
        late["available"] = legal[parent].tolist()
        turned = any(a and s["available"][0] and s["available"][a]
                     and s["actual"][a][1] != s["actual"][0][1]
                     for s, a in ((mid, parent), (late, safe % 3)))
        extra = dict(colors=integers(raw["color"][i]), values=integers(raw["value"][i]),
                     first=int(game["first"][i]), option=int(game["first_option"][i]),
                     opening=int(output["opening"][i]), gold=int(game["gold"][i]),
                     legal=(raw["points"][i, :9] >= 0).tolist(),
                     routes=routes, safe=safe, mid=mid, late=late)
        all_frames = np.concatenate(groups)
        delta = np.diff(all_frames, axis=0, prepend=np.zeros_like(all_frames[:1])).astype("<i2")
        if len(all_frames) != 6+26*len(routes) or not np.array_equal(delta.cumsum(0), all_frames):
            raise ValueError("frame encoding would lose a coordinate")
        payload = compact(extra).encode("ascii")+b"\n"+delta.tobytes()
        rows.append(dict(board=int(game["board"][i]), side=int(game["side"][i]), role=int(game["role"][i]),
                         noise=noise, paths=integers(recorded),
                         win=[routes[int(k)]["win"] if k>=0 else -1 for k in recorded],
                         alert=[int(game["alert"][i, k]) if k>=0 else -1 for k in recorded],
                         revised=bool(safe % 3 != extra["opening"]), turned=bool(turned),
                         probe=extra["first"] == 1, opener=extra["option"],
                         code=base64.b64encode(gzip.compress(payload, compresslevel=3, mtime=0)).decode()))
    return rows


def aggregate(rows, report=None):
    """Pairwise denominators remain independent for the three comparisons."""
    stats = []
    for j, key in enumerate(NAMES[1:], 1):
        linked = [r for r in rows if r["role"] < 8 and r["paths"][j] >= 0]
        n = len(linked)
        w = sum(r["win"][j] for r in linked)
        old = sum(r["win"][0] for r in linked)
        plus = sum(r["win"][j] > r["win"][0] for r in linked)
        minus = sum(r["win"][j] < r["win"][0] for r in linked)
        alerts = sum(r["alert"][j]-r["alert"][0] for r in linked)
        if not n:
            raise ValueError(f"No valid pairs for {key}")
        item = dict(n=n, w=w, old=old, plus=plus, minus=minus, alert=alerts)
        if report is not None:
            ref = report["stats"][key]
            change = ref["changes"][key+"_whole"]
            expected = (ref["n"], ref["plans"][key]["win"], ref["plans"]["whole"]["win"],
                        change["plus"], change["minus"], ref["effects"][key+"_whole_alert"]["net"])
            if expected != (n, w, old, plus, minus, alerts):
                raise ValueError(f"Summary disagrees with trajectories for {key}")
            item.update(ci=ref["simultaneous"], passed=key in report["passed"])
        stats.append(item)
    return stats


def render(rows, roles, dest, report=None):
    meta = dict(names=NAMES, roles=roles, stats=aggregate(rows, report), preview=report is None,
                stable=None if report is None else bool(report["stable"]))
    template = (ROOT/"stable294_frames.html").read_text("utf8")
    dest.write_text(template.replace("%%META%%", compact(meta)).replace("%%ROWS%%", compact(rows)), "utf8")
    print("cases", len(rows), "bytes", dest.stat().st_size, "sha256", digest(dest), flush=True)
    return meta


def final():
    report = load_json(OUT/"report.json")
    checked(OUT/"comparison.json", report["seal"])
    checked(OUT/"design.json", load_json(OUT/"comparison.json")["protocol"])
    rows = []
    for tag in ("fixed", "noise"):
        rows.extend(archived(tag, OUT, report))
    path = OUT/"review.html"
    render(rows, load_json(OUT/"design.json")["roles"], path, report)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["final", "preview", "check"])
    ap.add_argument("--browser", action="store_true")
    opts = ap.parse_args()
    with TemporaryDirectory(dir=OUT) as tmp:
        if opts.mode == "preview":
            from strategy_v2.stable294_frames_preview import old_cases
            path = Path(tmp)/"old.html"
            render(*old_cases(), path)
        elif opts.mode == "final":
            path = final()
        else:
            path = OUT/"review.html"
        if opts.browser or opts.mode == "check":
            from strategy_v2.stable294_frames_browser import test_page
            test_page(path)
