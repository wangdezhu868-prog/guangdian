"""Compare recorded direct and neutral reversals offline. No serial or motor access."""
from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from hardware_v3.stop import dispatch
from hardware_v3.stop.geometry import Reference
from hardware_v3.stop.log import check, load
from hardware_v3.stop.overhead import extract
from . import grip
from .fit import CMD, plateau, read, write
from .reversal import measure

PROFILES = ("reverse", "neutral")
MS = 1_000_000


def template(sheet, wheel, face, repeats):
    check(wheel in grip.WHEELS and face in CMD and 1 <= repeats <= 100, "invalid cell")
    with Path(sheet).open("x", encoding="utf-8-sig", newline="") as out:
        rows = csv.DictWriter(out, grip.FIELDS)
        rows.writeheader()
        for i in range(repeats):
            pair = f"{wheel}-{face}-{i+1}"
            for profile in PROFILES[::1 if i % 2 == 0 else -1]:
                run = pair + "-" + profile
                rows.writerow(dict(pair=pair, profile=profile, wheel=wheel, face=face, pieces=0,
                                    run_id=run, layout="empty", piece_set="empty",
                                    body=run+"/body.jsonl", log=run+"/top.json",
                                    settings=run+"/settings.json", lens=run+"/lens.json"))


def _protocol(tx, face, profile):
    """Classify actual host writes, never infer a delivery or a sampled zero."""
    a, b = CMD[face]
    starts, values = [], []
    for i, w in enumerate(tx):
        x, y, yaw = w["body_mm_s"]
        value = x*a + y*b
        check((x, y, yaw) == (a*value, b*value, 0) and abs(value) <= 650, "not an axial trial")
        if value or values:
            if not values or value != values[-1]:
                values.append(value)
                starts.append(i)
    check(profile in PROFILES and len(values) == (4 if profile == "neutral" else 3)
          and values[0] < 0 < values[-2] and values[-1] == 0
          and (profile == "reverse" or values[1] == 0), "wrong reversal stages or missing neutral")
    check([i for i, w in enumerate(tx) if w["brake"]] == [starts[-1]], "terminal brake tag")
    check(all(p["decision_ns"] <= q["decision_ns"] for p, q in zip(tx, tx[1:])), "decision order")
    first, positive = starts[1], starts[-2]
    decision = tx[first]["decision_ns"]
    check(tx[first-1]["decision_ns"] < decision and
          all(w["decision_ns"] == decision and w["frame_seq"] == tx[first]["frame_seq"]
              for w in tx[first:positive+1]), "transition requires one fresh decision")
    check(tx[starts[-1]]["sent_ns"] - tx[positive]["sent_ns"] >= 300*MS,
          "need 300 ms of unbroken reverse command")
    return dict(commands_mm_s=values, begin_ns=tx[starts[0]]["sent_ns"], decision_ns=decision,
                event_sent_ns=tx[first]["sent_ns"], reverse_sent_ns=tx[positive]["sent_ns"],
                neutral_sent_ns=[w["sent_ns"] for w in tx[first:positive]],
                brake_sent_ns=tx[starts[-1]]["sent_ns"],
                decision_to_event_ms=(tx[first]["sent_ns"] - decision)/MS,
                decision_to_reverse_ms=(tx[positive]["sent_ns"] - decision)/MS,
                write_gap_ms=(tx[positive]["sent_ns"] - tx[first]["sent_ns"])/MS)


def _advance(t, x, eps_s, eps_mm):
    """First observed positive displacement beyond both position error bounds.

    Times originate at the reverse write. Retain disjoint, ordered exposures.
    The interval proves some forward progress, not the instant of reversal.
    """
    i = 0
    low = None
    for j in range(len(t)):
        while i < j and t[i] + eps_s < t[j] - eps_s:
            if t[i] >= eps_s and (low is None or x[i] < x[low]):
                low = i
            i += 1
        if low is not None and x[j] - x[low] > 2*eps_mm:
            return dict(first_ms=float(t[low]*1000), second_ms=float(t[j]*1000),
                        interval_ms=[float((t[low]-eps_s)*1000), float((t[j]+eps_s)*1000)],
                        observed_mm=float(x[j]-x[low]), minimum_mm=float(x[j]-x[low]-2*eps_mm))
    return None


def _offsets(t, xy, anchor, stop, dt, cfg):
    # Same sign and interpolation as the existing three-stage audit. Do not use
    # a post-brake exposure to estimate the end of a pre-brake horizon.
    rows = np.column_stack(((t-anchor)*1000, xy, np.ones(len(t))))
    d = measure(rows, "+x", min(150., cfg["max_frame_gap_ms"]+1e-6))
    for ms in (150, 300):
        j = np.searchsorted(t, anchor+ms/1000.)
        if j >= len(t) or t[j]+dt >= stop:
            d[f"signed_mm_{ms}"] = None
            if ms == 300:
                d["cross_axis_mm_300"] = d["behind_start_300"] = None
    return d


def _metrics(header, streams, ref, row, scale, error):
    tx = [w for w in streams["tx"] if ref.start <= w["sent_ns"] <= ref.end]
    rx = [w for w in streams["feedback"] if ref.start <= w["received_ns"] <= ref.end]
    cfg = ref.quality
    for rows, key in ((tx, "sent_ns"), (rx, "received_ns")):
        times = [ref.start, *(w[key] for w in rows), ref.end]
        check(len(rows) >= 6 and max(b-a for a,b in zip(times,times[1:]))/MS
              <= cfg["max_tx_gap_ms"]+1e-6, "missing tx or feedback heartbeat")
    check(not any(w["state"].disabled for w in rx), "disabled feedback")
    host = _protocol(tx, row["face"], row["profile"])
    audit = dispatch.analyze(header, streams)
    check(not audit["nonzero_age_ge220_at_write_return"] and
          not audit["nonzero_older_than_latest_ready_at_write_return"], "old motion decision")
    begin, decision, event, reverse, stop = (ref.seconds(host[k]) for k in
        ("begin_ns", "decision_ns", "event_sent_ns", "reverse_sent_ns", "brake_sent_ns"))
    pre = cfg["pre_duration_s"]
    dt, err = ref.max_error_ms*.001, cfg["reference_error_mm"]
    check(pre > 4*dt and event-begin >= pre+dt and decision-begin >= .15,
          "insufficient approach or missing decision anchor")
    t, xy, yaw = grip.track(ref, row["face"])
    prior = (t >= event-pre) & (t < event-dt)
    line, _ = plateau(t[prior]-event, -xy[prior,0], err, dt)
    a, b = CMD[row["face"]]
    feedback = [(w["received_ns"], (w["state"].forward*a+w["state"].left*b)*1000*scale,
                 w["state"].battery_v) for w in rx]
    before = [(-v, volt) for ns,v,volt in feedback if event-pre <= ref.seconds(ns) < event-dt]
    check(len(before) >= 5 and min(volt for _,volt in before) > 0, "insufficient approach feedback")
    encoder = statistics.median(v for v,_ in before)
    voltage = statistics.median(volt for _,volt in before)
    hits = [(ns,v) for ns,v,_ in feedback if host["event_sent_ns"] <= ns < host["brake_sent_ns"]]
    pos_ns = next((ns for ns,v in hits if v > error), None)
    zero_ns = next((ns for ns,v in hits if v == 0 and (pos_ns is None or ns < pos_ns)), None)
    receipt = dict(first_positive_received_ns=pos_ns, zero_before_positive_received_ns=zero_ns,
                   first_positive_from_decision_ms=None if pos_ns is None else
                   (pos_ns-host["decision_ns"])/MS,
                   positive_predates_reverse_write=None if pos_ns is None else pos_ns < host["reverse_sent_ns"])
    use = (t >= reverse+dt) & (t < stop-dt)
    advance = _advance(t[use]-reverse, xy[use,0], dt, err)
    decision_pos = _offsets(t, xy, decision, stop, dt, cfg)
    event_pos = _offsets(t, xy, event, stop, dt, cfg)
    # Eligibility is determined by the approach alone. Retain negative or
    # unresolved post-change displacement to avoid success-only comparisons.
    reasons = []
    if not grip.approach_resolved(dict(approach=line)) or event_pos["prior_150ms_mean_signed_mm_s"]*.15 >= -2*err:
        reasons.append("unresolved_approach")
    else:
        lo, hi = line["speed_interval_mm_s"]
        if not lo <= -host["commands_mm_s"][0] <= hi:
            reasons.append("untracked_approach")
        lower = min(v for v,_ in before)-error
        if lower <= 0 or lower > hi or encoder+error < lo:
            reasons.append("encoder_disagreement")
    return dict(host=host, dispatch=audit, feedback=receipt, mcu_received_ns=None,
                mcu_sampled_zero=None, approach=line, approach_encoder_mm_s=encoder,
                battery_v=voltage, excluded=reasons, yaw_peak_deg=float(abs(yaw).max()),
                advance_after_reverse_write=advance,
                interpolated_from_decision=decision_pos, interpolated_from_event=event_pos)


def analyze(base, row, *, synthetic=False):
    """Read a single original trial. A metrics JSON is never a source."""
    check(all(row.get(k) and row[k].strip() for k in grip.FIELDS
              if k not in ("witness", "advanced200", "load_trace")), "missing trial fields")
    check(row["wheel"] in grip.WHEELS and row["face"] in CMD and row["profile"] in PROFILES,
          "unknown cell")
    check(row["pieces"] == "0" and row["layout"] == row["piece_set"] == row["contact_checked"] == "empty"
          and row["fixed_checked"] == "yes" and not (row.get("advanced200") or "").strip()
          and not (row.get("load_trace") or "").strip(), "fixed plate and empty trial required")
    paths = {k:Path(base)/row[k] for k in grip.PATHS}
    hashes = {k:grip.evidence(p) for k,p in paths.items()}
    header, streams = load(paths["body"])
    check(header["source"] == ("synthetic" if synthetic else "pi"), "wrong source for audit")
    check("stationary" not in header, "stationary hand trial")
    top, lens, settings = (read(paths[k]) for k in ("log", "lens", "settings"))
    check(header["run_id"] == row["run_id"] and settings["mode"] == "open_brake" and
          isinstance(settings["setup_id"], str) and settings["setup_id"].strip(), "run or setup")
    check(not any("6" in f["corners"] for f in top["events"]), "dummy not allowed")
    if not synthetic:
        check(not row["run_id"].upper().startswith("SYN-") and top["profile"]["id"] not in ("", "SIM")
              and top["profile"]["optics"] != "SIM", "synthetic markers on pi input")
        for obj in (header, top):
            boot = obj["boot"]
            check(isinstance(boot,str) and len(boot) == 64 and all(c in "0123456789abcdef" for c in boot),
                  "expected Pi boot identity")
    marked = (top.get("kind") == "stop_luma" or "meta_sha256" in top or "raw_sha256" in top
              or any("saved_ns" in f for f in top["events"]))
    proof = None
    if (row.get("witness") or "").strip():
        from hardware_v3.stop.witness import verify
        proof = verify(Path(base)/row["witness"], top, lens, settings, 0, None)
    check(not marked or proof, "original raw.y8 required")
    ref = Reference(header, streams, extract(top, lens, settings), settings)
    scale, error = grip.positive(row["encoder_scale"]), grip.positive(row["encoder_error_mm_s"])
    metrics = _metrics(header, streams, ref, row, scale, error)
    check(all(hashes[k] == grip.evidence(p) for k,p in paths.items()), "recording changed")
    return dict(source=header["source"], run_id=row["run_id"], pair=row["pair"], wheel=row["wheel"],
                face=row["face"], profile=row["profile"], mass_g=grip.positive(row["mass_g"]),
                scale=scale, encoder_error=error, conditions={k:row[k] for k in grip.CONDITIONS},
                setup={k:settings[k] for k in ("setup_id","own","world_from_bench_mm_deg",
                                               "analysis","optics","sync")},
                segment=[header["boot"], ref.start, ref.end],
                overhead=[top["boot"], top["events"][0]["sensor_ns"], top["events"][-1]["sensor_ns"]],
                reference=ref.report, sha256=hashes, video_sha256=proof, metrics=metrics,
                witness_level="same_exposure_y8" if proof else "legacy_corners_only")


def compare(runs, max_dv, max_dm, max_speed_diff):
    for limit in (max_dv, max_dm, max_speed_diff):
        grip.positive(limit)
    check(runs and len({r["source"] for r in runs}) == 1, "mixed or empty sources")
    check(len({r["run_id"] for r in runs}) == len(runs), "duplicate run")
    for name in ("body", "log"):
        check(len({r["sha256"][name] for r in runs}) == len(runs), "duplicate "+name)
    raw = [r["video_sha256"] for r in runs if r["video_sha256"]]
    check(len(raw) == len(set(raw)), "duplicate original video")
    source = runs[0]["source"]
    if source == "pi":
        for key in ("segment","overhead"):
            windows = sorted(r[key] for r in runs)
            check(all(a[0] != b[0] or a[2] < b[1] for a,b in zip(windows, windows[1:])),
                  "overlapping "+key)
    pairs = defaultdict(dict)
    for r in runs:
        p = pairs[r["pair"]]
        check(r["profile"] not in p, "duplicate profile")
        p[r["profile"]] = r
    details = []
    for pair, p in pairs.items():
        check(set(p) == set(PROFILES), "missing paired reversal")
        a, b = (p[k] for k in PROFILES)
        check(all(a[k] == b[k] for k in ("wheel","face","setup","conditions","scale",
                                         "encoder_error","witness_level")) and
              a["sha256"]["lens"] == b["sha256"]["lens"], "different trial conditions")
        x, y = a["metrics"], b["metrics"]
        v, w = (m["host"]["commands_mm_s"] for m in (x, y))
        check(v == [w[0], *w[2:]], "different commanded speeds")
        reasons = [f"{r['profile']}.{reason}" for r in (a,b) for reason in r["metrics"]["excluded"]]
        if abs(a["mass_g"]-b["mass_g"]) > max_dm:
            reasons.append("mass")
        if abs(x["battery_v"]-y["battery_v"]) > max_dv:
            reasons.append("voltage")
        if abs(x["approach"]["slope_mm_s"]-y["approach"]["slope_mm_s"]) > max_speed_diff:
            reasons.append("speed")
        delta = {}
        if not reasons:
            for anchor in ("interpolated_from_decision", "interpolated_from_event"):
                delta[anchor] = {k:y[anchor][k]-x[anchor][k] for k in
                    ("signed_mm_150", "signed_mm_300", "cross_axis_mm_300")
                    if None not in (x[anchor][k], y[anchor][k])}
            delta["decision_to_reverse_ms"] = y["host"]["decision_to_reverse_ms"]-x["host"]["decision_to_reverse_ms"]
        details.append(dict(pair=pair, face=a["face"], wheel=a["wheel"], excluded=reasons,
                            runs={k:p[k]["run_id"] for k in PROFILES},
                            advance_observed={k:p[k]["metrics"]["advance_after_reverse_write"] is not None
                                              for k in PROFILES}, neutral_minus_reverse=delta))
    return dict(source=source, evidence="synthetic_only" if source == "synthetic" else "pi_manual_review",
                motion_authorized=False, fan_authorized=False, inference="observations_only_no_gmr_replay",
                bounds=dict(voltage_v=max_dv, mass_g=max_dm, incoming_mm_s=max_speed_diff),
                comparisons=details, runs=runs)


def batch(sheet, max_dv, max_dm, max_speed_diff, *, synthetic=False):
    sheet = Path(sheet)
    digest = grip.evidence(sheet)
    runs = []
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        check(tuple(rows.fieldnames or ()) == grip.FIELDS, "use generated sheet")
        for row in rows:
            try:
                check(None not in row and None not in row.values(), "row length")
                runs.append(analyze(sheet.parent, row, synthetic=synthetic))
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ValueError(f"row {rows.line_num} - {exc}") from exc
    check(digest == grip.evidence(sheet), "sheet changed")
    return dict(compare(runs, max_dv, max_dm, max_speed_diff), sheet_sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    init = tasks.add_parser("init")
    init.add_argument("sheet", type=Path)
    init.add_argument("--face", choices=CMD, required=True)
    init.add_argument("--wheel", choices=grip.WHEELS, required=True)
    init.add_argument("--repeats", type=int, default=1)
    audit = tasks.add_parser("audit")
    audit.add_argument("sheet", type=Path)
    audit.add_argument("--out", type=Path, required=True)
    audit.add_argument("--synthetic", action="store_true")
    for flag in ("voltage-v", "mass-g", "speed-mm-s"):
        audit.add_argument("--max-"+flag, type=float, required=True)
    args = parser.parse_args()
    if args.task == "init":
        template(args.sheet, args.wheel, args.face, args.repeats)
    else:
        result = batch(args.sheet, args.max_voltage_v, args.max_mass_g, args.max_speed_mm_s,
                       synthetic=args.synthetic)
        write(args.out, result)
        print(result["evidence"], len(result["comparisons"]), "pairs")


if __name__ == "__main__":
    main()
