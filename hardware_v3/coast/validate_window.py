"""Audit the 100 mm assumption against passive, offline free-slide captures only."""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

from hardware_v3.coast_io import analysis, capture, tracking
from hardware_v3.field.session import read, write
from hardware_v3.stop.log import check, CLOCK


DISTANCE_MM = (85., 115.)
EXTRA_MARGIN_MM = 10.


def assumptions():
    from .release_window import window

    nominal = window(100, EXTRA_MARGIN_MM)["nominal"]
    check(nominal is not None, "revisit the 100 mm model")
    return dict(mu=[.24, .40], heading_deg=[-4., 4.],
                speed_mm_s=[nominal*920, nominal*1080],
                distance_mm=list(DISTANCE_MM), extra_margin_mm=EXTRA_MARGIN_MM)


def compare(interval, limits):
    if interval is None:
        return "missing"
    lo, hi = interval
    check(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, "invalid interval")
    if lo >= limits[0] and hi <= limits[1]:
        return "inside"
    if hi < limits[0] or lo > limits[1]:
        return "outside"
    return "uncertain"


def bounds(seconds, xy, final, error_mm):
    """Bound the free segment under the same straight constant-deceleration model.

    Before rest, sqrt(remaining distance) is affine with slope -sqrt(a/2).
    Each observed remaining distance can be off by up to twice the position
    bound. Intersect every resolvable sample's interval, never counting samples
    already indistinguishable from rest as moving.
    """
    t = np.asarray(seconds, float)
    p = np.asarray(xy, float)
    end = np.asarray(final, float)
    check(len(t) >= 6 and p.shape == (len(t), 2) and end.shape == (2,) and
          t[0] == 0 and np.all(np.diff(t) > 0) and np.isfinite(t).all() and
          np.isfinite(p).all() and np.isfinite(end).all() and
          math.isfinite(error_mm) and error_mm > 0, "invalid trace")
    d = np.linalg.norm(end-p, axis=1)
    e = 2*error_mm
    moving = (d > e) & (t > 0)
    if d[0] <= e or moving.sum() < 5:
        return None
    low = math.sqrt(d[0]-e)
    high = math.sqrt(d[0]+e)
    slopes_min = (low - np.sqrt(d[moving]+e))/t[moving]
    slopes_max = (high - np.sqrt(d[moving]-e))/t[moving]
    a, b = max(0., float(slopes_min.max())), float(slopes_max.min())
    if not 0 < a <= b:
        return None
    dx, dy = end-p[0]
    angle = math.degrees(math.atan2(dy, dx))
    spread = math.degrees(math.asin(e/d[0]))
    return dict(mu=[2*a*a/9810., 2*b*b/9810.],
                clear_speed_mm_s=[2*a*low, 2*b*high],
                heading_deg=[angle-spread, angle+spread])


def diagnose(report):
    """Numerical diagnostics only. Admission as capture data is handled by audit()."""
    c = report["settings"]
    fit = report["coast_fit"]
    if not fit or not fit["accepted"] or report["initial_window"] is None:
        return dict(unresolved="no accepted free fit and four-frame separation window")
    tr = report["trajectory"]
    j = report["initial_window"][0]
    ns = np.asarray(tr["sample_ns"], dtype=np.int64)
    check(j > 0 and ns[j] == report["first_clear_ns"], "mismatched separation")
    eps = c["optics"]["pose_bound_mm"]
    # Final is a componentwise median of a stationary tail. Use a bound covering
    # both the per-frame position uncertainty and the full observed rest scatter.
    xy = np.asarray(tr["id4"], float)[:, :2]
    final = report["final_centres_mm"]["4"]
    point_error = eps+c["optics"]["rest_jitter_mm"]
    result = bounds((ns[j:]-ns[j])*1e-9, xy[j:], final, point_error)
    if result is None:
        return dict(unresolved="short track or inconsistent constant drag")
    lag = float(ns[j]-ns[j-1])*1e-9
    speed = result["clear_speed_mm_s"]
    # Never equate the first verifiably clear frame with the instant of release.
    conditional = None
    if (0 < lag <= .036 and abs(tr["gap_mm"][j-1]) <= 2*eps+1 and
            min(tr["gap_mm"][j:]) > 2*eps+1):
        conditional = [speed[0], speed[1]+result["mu"][1]*9810*lag]
    limits = assumptions()
    return dict(continuous_fit_mu=fit["continuous_a_over_g"],
                fit_at_first_clear_mm_s=fit["v_start_mm_s"],
                intervals=result, prior_frame_gap_ms=lag*1000,
                release_if_separated_in_last_gap_mm_s=conditional,
                mu_check=compare(result["mu"], limits["mu"]),
                heading_check=compare(result["heading_deg"], limits["heading_deg"]),
                conditional_speed_check=compare(conditional, limits["speed_mm_s"]))


def load_trial(folder, cfg, lens, seen, *, declared=None):
    """Require original Pi metadata plus raw luma, no precomputed report input."""
    tracking.config(cfg)
    check(cfg["mode"] == "free", "only unobstructed free trials")
    meta = read(folder/"metadata.json")
    check(meta["source"] == cfg["source"] == lens["source"] == "pi" and
          meta["run_id"] == cfg["run_id"] and meta["clock"] == CLOCK and
          re.fullmatch("[0-9a-f]{64}", meta["boot"]) and
          re.fullmatch("[0-9a-f]{64}", meta["raw_sha256"]) and
          meta["profile"]["id"] != "SIM" and meta["profile"]["optics"] != "virtual" and
          all("corners" not in e for e in meta["events"]), "original Pi acquisition required")
    first, last = meta["events"][0]["sensor_ns"], meta["events"][-1]["saved_ns"]
    if declared is not None:
        check(declared["boot"] == meta["boot"] and declared["clock"] == meta["clock"]
              and declared["declared_ns"] < first, "declare on the same boot before acquisition")
    identity = (cfg["setup_id"], cfg["surface"])
    for old in seen:
        check(old["identity"] == identity, "separate batches for different rigs or surfaces")
        check(meta["run_id"] != old["id"] and meta["raw_sha256"] != old["sha"],
              "duplicate run or repeated raw stream")
        check(meta["boot"] != old["boot"] or first > old["end"] or last < old["start"],
              "overlapping capture on same boot")
    log = capture.decode(folder, lens)
    check(log["raw_sha256"] == meta["raw_sha256"] and log["boot"] == meta["boot"] and
          log["events"][0]["sensor_ns"] == first and log["events"][-1]["saved_ns"] == last,
          "record changed during decode")
    report = analysis.analyze(log, lens, cfg)
    seen.append(dict(identity=identity, id=meta["run_id"], sha=meta["raw_sha256"],
                     boot=meta["boot"], start=first, end=last))
    return report


def admit(folder, cfg, lens, seen):
    report = load_trial(folder, cfg, lens, seen)
    return dict(run_id=cfg["run_id"], piece=cfg["piece_id"], setup=cfg["setup_id"],
                surface=cfg["surface"], split=cfg["split"], raw_sha256=report["raw_sha256"],
                lens_sha256=report["lens_sha256"], observations=diagnose(report))


def audit(lens_path=None, trials=()):
    result = dict(scope="passive free slide only", validated_release=False, auto_apply=False,
                  assumptions=assumptions(), records=[], counts={},
                  unmeasured=["instant of separation", "actuator repeatability",
                              "actual release distance to goal", "in-play return time"])
    if not trials:
        result["status"] = "missing_raw_trials"
        return result
    check(lens_path is not None, "calibration required")
    lens = read(lens_path)
    seen = []
    for folder, settings in trials:
        result["records"].append(admit(Path(folder), read(settings), lens, seen))
    for split in ("fit", "holdout"):
        obs = [r["observations"] for r in result["records"] if r["split"] == split]
        result["counts"][split] = {
            key: {label: sum(r.get(key, "missing") == label for r in obs)
                  for label in ("inside", "outside", "uncertain", "missing")}
            for key in ("mu_check", "heading_check", "conditional_speed_check")}
    result["status"] = "passive_diagnostics_only"
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lens", type=Path)
    p.add_argument("--trial", nargs=2, metavar=("RAW_DIR", "SETTINGS"), action="append")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = audit(args.lens, args.trial)
    if args.out:
        write(args.out, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
