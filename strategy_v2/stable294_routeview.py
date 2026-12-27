"""Build an offline view of archived 0–96 s local opponent forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np

from strategy_v2.stable294_routes import Routes, bounded
from strategy_v2.stable294_routes_data import FOLDER, ROOT, DELAYS, supervised, target, read, digest
from strategy_v2.stable294_routes_eval import bins, recompute


DEST = FOLDER/"tracker.html"
TAGS = ("fixed", "noise")
SCALE = np.array([3., 1.], np.float32)
HORIZONS = np.array([1.2, 3., 6.], np.float32)


def plain(a, digits=6):
    return np.round(np.asarray(a, dtype=np.float64), digits).tolist()


def mm(x):
    """Own goal on left, positive y downward. Network y is centered at 1 m."""
    return plain((np.asarray(x, dtype=np.float64)+[0., 1.])*1000., 2)


def encode(tape, net):
    if tape.shape != (8, 171, 58) or not np.isfinite(tape).all():
        raise ValueError("expected eight local trajectories of length 171")
    current, truth, ok = target(tape)
    local = supervised(tape)
    if local.shape != (8, 161, 58):
        raise ValueError("forecast origins are 0 to 96 seconds only")
    prob, disp, zone, final = net.batch(local)
    # Check the streaming path across all eight example histories. Future
    # frames cannot contribute to any predicted probability or position.
    memory = None
    peak = 0.
    for j in range(161):
        p, d, z, memory = net.batch(local[:, j:j+1], memory)
        for online, full in ((p, prob), (d, disp), (z, zone)):
            peak = max(peak, float(np.max(np.abs(online[:, 0]-full[:, j]))))
    if peak >= .00005 or not np.allclose(memory, final, atol=.00005):
        raise ValueError("streaming vs batch prediction mismatch")
    np.testing.assert_allclose(disp, (prob @ net.centers.reshape(64, 6)).reshape(disp.shape), atol=1.e-5)
    top = np.argsort(-prob, axis=-1)[:, :, :3]
    modes = bounded(current[:, :, None, None]+net.centers[top])
    exp = bounded(current[:, :, None]+disp)
    stay = np.broadcast_to(current[:, :, None], exp.shape)
    velocity = bounded(stay+local[:, :, None, 4:6]*.90*HORIZONS[:, None])
    preds = np.concatenate([modes, exp[:, :, None], stay[:, :, None], velocity[:, :, None]], axis=2)
    distance = np.linalg.norm(preds-truth[:, :, None], axis=-1)*1000.
    actual = bins(truth)
    output = []
    for i, series in enumerate(tape):
        seen = series[:, 6] > .5
        xy = mm(series[:, 2:4]*SCALE)
        entry = dict(own=mm(series[:161, :2]*SCALE), rival=[v if seen[j] else None for j, v in enumerate(xy)],
                     frames=[])
        for t in range(161):
            if not seen[t]:
                entry["frames"].append(None)
                continue
            ids = top[i, t]
            visible = seen[t+np.asarray(DELAYS)]
            entry["frames"].append(dict(
                ids=ids.tolist(), mass=plain(prob[i, t, ids], 8), paths=mm(preds[i, t]),
                zone=plain(zone[i, t]), valid=bool(ok[i, t]),
                targets=[actual[i, t, h].tolist() if fresh else None for h, fresh in enumerate(visible)],
                error=[[round(float(e), 1) if visible[h] else None for h, e in enumerate(row)]
                       for row in distance[i, t]]))
        output.append(entry)
    return output, peak


def build():
    report = read(FOLDER/"report.json")
    if report["model"] != digest(FOLDER/"net.json"):
        raise ValueError("forecast weights changed")
    plan = read(FOLDER/"plan.json")
    if read(FOLDER/"net.json")["plan"] != digest(FOLDER/"plan.json"):
        raise ValueError("forecast study design changed")
    for name, sha in plan["files"].items():
        if digest(ROOT/(name+".py")) != sha:
            raise ValueError(f"source changed: {name}")
    net = Routes()
    if net.model.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("CPU-only inference required")
    roles = read(FOLDER.parent/"design.json")["roles"][:8]
    tapes = []
    peak = 0.
    for tag in TAGS:
        path = FOLDER/(tag+".npz")
        if digest(path) != report["data"][tag]:
            raise ValueError(f"archive mismatch: {tag}")
        with np.load(path, allow_pickle=False) as f:
            group, err = encode(f["examples"], net)
        peak = max(peak, err)
        tapes.append(group)
    # Rebuild the paired statistics using only the compact board sums.
    check = recompute()
    for key, values in report["result"].items():
        if isinstance(values, dict):
            for field, value in values.items():
                np.testing.assert_allclose(check[key][field], value, atol=1.e-8)
        else:
            np.testing.assert_allclose(check[key], values, atol=1.e-8)
    data = dict(roles=roles, tapes=tapes, result=report["result"], streamingError=peak,
                source=digest(FOLDER/"report.json"))
    raw = json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    if template.count("%%DATA%%") != 1:
        raise ValueError("invalid HTML template")
    DEST.write_text(template.replace("%%DATA%%", raw), encoding="utf8")
    print("CPU forecast replay", DEST, DEST.stat().st_size, digest(DEST), "max error", peak, flush=True)
    return DEST


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--browser", action="store_true")
    cli.add_argument("--check", action="store_true", help="Only validate the existing tracker")
    args = cli.parse_args()
    if not args.check:
        build()
    if args.browser or args.check:
        from strategy_v2.stable294_routeview_browser import verify
        verify(DEST)
