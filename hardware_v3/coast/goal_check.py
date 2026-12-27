"""Predeclare one virtual goal for passive +X slides and audit raw Pi captures offline."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from hardware_v3.coast_io import analysis, tracking
from hardware_v3.field.session import read, write
from hardware_v3.stop import log
from hardware_v3.stop.log import check
from hardware_v3.stop.overhead import lens_hash as digest
from .validate_window import DISTANCE_MM, EXTRA_MARGIN_MM, compare, load_trial


def geometry(cfg, clear):
    """One fixed goal and a measured, unobstructed rectangle in the ID6 bench frame."""
    tracking.config(cfg)
    check(cfg["mode"] == "free" and cfg["source"] == "pi", "passive free Pi trials only")
    check(len(cfg["front_lines_mm"]) == len(cfg["top_lines_mm"]) == 1,
          "declare a single front and top before acquisition")
    f, top = cfg["front_lines_mm"][0], cfg["top_lines_mm"][0]
    check(len(clear) == 4 and all(tracking.valid_num(x, 0., 1500.) for x in clear),
          "measured clear rectangle required")
    left, upper, right, bottom = clear
    line = cfg["optics"]["line_bound_mm"]
    radius = cfg["plane"]["radius_mm"]
    check(left <= f-DISTANCE_MM[1]-radius-line and right >= f+400.+line
          and upper <= top-line and top+600.+line <= bottom <= 1000.,
          "whole goal and release corridor must fit the measured 1500 x 1000 bench")
    return dict(front_mm=f, top_mm=top, depth_mm=400., width_mm=600., direction="+X")


def validate(plan, lens):
    check(plan["schema"] == 1 and plan["clock"] == log.CLOCK and log.stamp(plan["declared_ns"]) > 0
          and re.fullmatch("[0-9a-f]{64}", plan["boot"]), "wrong declaration clock")
    check(lens["source"] == "pi" and not lens["reject"] and plan["lens_sha256"] == digest(lens),
          "use the declared Pi lens")
    configs = plan["settings"]
    check(configs and len({c["run_id"] for c in configs}) == len(configs), "one setup per unique run")
    for cfg in configs:
        check(geometry(cfg, plan["clear_mm"]) == plan["goal"] and
              all(cfg[k] == configs[0][k] for k in ("setup_id", "surface")),
              "one rig, surface and goal per declaration")


def declare(configs, clear, lens):
    """Call before capture on the Pi. This only reads setup data and the host clock."""
    check(configs, "missing trial settings")
    plan = dict(schema=1, clock=log.CLOCK, boot=log.boot_id(), declared_ns=log.ns(),
                lens_sha256=digest(lens), clear_mm=clear, goal=geometry(configs[0], clear),
                settings=configs)
    validate(plan, lens)
    return plan


def separation(report):
    """Conditional on separation between the near and clear images, with monotone +X travel."""
    tr, cfg = report["trajectory"], report["settings"]
    times = tr["sample_ns"]
    gap = np.asarray(tr["gap_mm"], float)
    xyz = np.asarray(tr["id4"], float)
    eps = cfg["optics"]["pose_bound_mm"]
    line = cfg["optics"]["line_bound_mm"]
    front = cfg["front_lines_mm"][0]
    mid = cfg["top_lines_mm"][0] + 300.
    result = dict(distance_check="missing", conditional_distance_mm=None, bracket_ns=None)
    first = report["first_clear_ns"]
    if first is None:
        return dict(result, reason="no_clear_or_possible_recontact")
    j = times.index(first)
    # Use the existing gap and sampling limits. At least the four samples of
    # the coast replay window must be clear, and all subsequent samples too.
    if j == 0 or len(times)-j < 4 or not 0 < first-times[j-1] <= 36_000_000:
        return dict(result, reason="unresolved_frame_interval")
    if abs(gap[j-1]) > 2*eps+1. or np.min(gap[j:]) <= 2*eps+1.:
        return dict(result, reason="not_near_then_continuously_clear")
    x0, x1 = xyz[j-1, 0], xyz[j, 0]
    if x1+eps < x0-eps:
        return dict(result, reason="backward_between_samples")
    # Distance is from the centre to the front line. The radius enters the
    # four-edge clearance below, not the nominal 100 mm centre distance.
    interval = [float(front-x1-eps-line), float(front-x0+eps+line)]
    return dict(distance_check=compare(interval, DISTANCE_MM), conditional_distance_mm=interval,
                bracket_ns=[times[j-1], first], near_clear_y_offsets_mm=(xyz[j-1:j+1, 1]-mid).tolist())


def measure(report, clear):
    """Independent geometric observations. Does not infer release speed from the endpoint."""
    cfg, tr = report["settings"], report["trajectory"]
    f, top = cfg["front_lines_mm"][0], cfg["top_lines_mm"][0]
    r = cfg["plane"]["radius_mm"]
    opts = cfg["optics"]
    err = opts["pose_bound_mm"] + opts["line_bound_mm"]
    t = np.asarray(tr["sample_ns"], dtype=np.int64)
    xy = np.asarray(tr["id4"], float)[:, :2]
    left, upper, right, bottom = clear
    # The approach rail can be upstream of the free patch. Include the last
    # sample before the sled stops, since it can bracket first separation.
    pin = tr["sample_ns"].index(report["pin_ns"])
    corridor = xy[max(0, pin-1):]
    bounds = np.minimum(corridor-[left, upper], [right, bottom]-corridor)
    check(np.min(bounds) > r+err, "observed disc leaves declared clear area or touches its boundary")
    # Same terminal plateau as coast_io.tracking.measure. Require every
    # observed centre in it to clear all four edges, even with measurement error.
    tail = t >= t[-1]-450_000_000
    d = analysis.margin(xy[tail], f, top, r)
    lo, hi = float(np.min(d)-err), float(np.max(d)+err)
    state = "in" if lo > 0 else "out" if hi < 0 else "uncertain"
    goal, = report["goals"]["4"]
    check((goal["front_mm"], goal["top_mm"]) == (f, top), "different goal used in analysis")
    hit = goal["observed_in_bracket_ns"]
    sep = separation(report)
    window = sep["bracket_ns"]
    # A definitely-out observation at or after the clear frame permits a
    # strictly later observed entry. A crossing during separation is unresolved.
    after = bool(window and hit and hit[0] is not None and hit[0] >= window[1])
    return dict(separation=sep, measured_radius_mm=r, first_full_entry_bracket_ns=hit,
                entry_resolved_after_clear=after, rest_margin_mm=[lo, hi], whole_at_rest=state,
                extra_margin_at_rest=lo > EXTRA_MARGIN_MM,
                sampled_in_then_out=bool(hit and state == "out"),
                conditional_100mm_observed=bool(after and sep["distance_check"] == "inside"
                                               and state == "in"))


def verify(plan, expected_sha256, lens, trials):
    check(digest(plan) == expected_sha256, "declaration differs from the recorded digest")
    validate(plan, lens)
    folders = dict(trials)
    check(len(folders) == len(trials) and set(folders) <= {c["run_id"] for c in plan["settings"]},
          "duplicate or undeclared run")
    out = dict(scope="passive virtual goal only", validated_release=False, match_score=None,
               auto_apply=False, declared_sha256=expected_sha256, goal=plan["goal"],
               clear_mm=plan["clear_mm"], target_distance_mm=list(DISTANCE_MM),
               extra_margin_mm=EXTRA_MARGIN_MM, records=[], missing=[])
    seen = []
    for cfg in plan["settings"]:
        key = cfg["run_id"]
        if key not in folders:
            out["missing"].append(key)
            continue
        report = load_trial(Path(folders[key]), cfg, lens, seen, declared=plan)
        out["records"].append(dict(run_id=key, split=cfg["split"], piece_id=cfg["piece_id"],
                                   raw_sha256=report["raw_sha256"], observations=measure(
                                       report, plan["clear_mm"])))
    out["status"] = "missing_raw_trials" if out["missing"] else "passive_diagnostics_only"
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("declare")
    b = sub.add_parser("verify")
    for cmd in (a, b):
        cmd.add_argument("--lens", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
    a.add_argument("--settings", type=Path, nargs="+", required=True)
    a.add_argument("--clear-mm", type=float, nargs=4, required=True, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    b.add_argument("--plan", type=Path, required=True)
    b.add_argument("--sha256", required=True)
    b.add_argument("--trial", nargs=2, action="append", default=[], metavar=("RUN_ID", "RAW_DIR"))
    args = p.parse_args()
    lens = read(args.lens)
    if args.action == "declare":
        plan = declare([read(path) for path in args.settings], args.clear_mm, lens)
        write(args.out, plan)
        print(digest(plan))
    else:
        data = verify(read(args.plan), args.sha256, lens, args.trial)
        write(args.out, data)
        print(json.dumps(data, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
