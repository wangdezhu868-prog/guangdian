"""Paired stock/silicone replay. Uses existing recorder files, never commands a vehicle."""
import argparse
import csv
import hashlib
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from hardware_v3.stop.geometry import Reference, rotation
from hardware_v3.stop.log import check, load, stamp
from hardware_v3.stop.sync import ClockMap
from hardware_v3.stop.overhead import extract
from .fit import HEAD, CMD, measure as braking, plateau, read, write
from .reversal import measure as reversal

PATHS = ("body", "log", "lens", "settings")
CONDITIONS = ("session", "surface", "controller", "plate", "layout", "piece_set")
FIELDS = ("pair", "wheel", "face", "profile", "pieces", "run_id", *CONDITIONS,
          "mass_g", "encoder_scale", "encoder_error_mm_s", "advanced200", "fixed_checked",
          "contact_checked", "witness", *PATHS, "load_trace")
WHEELS = ("stock", "silicone")
CELLS = [(face, "stop", n) for n in (0, 1, 5, 15) for face in CMD]
CELLS += [(face, "reverse", 0) for face in CMD]


def template(path, repeats):
    check(1 <= repeats <= 100, "repeat count")
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, FIELDS)
        writer.writeheader()
        for i in range(repeats):
            for j, (face, profile, n) in enumerate(CELLS):
                pair = f"{face}-{profile}-{n}-{i+1}"
                for wheel in WHEELS[::(-1 if (i+j) % 2 else 1)]:
                    run = pair + "-" + wheel
                    writer.writerow(dict(pair=pair, run_id=run, face=face, profile=profile,
                                         pieces=n, wheel=wheel, body=run+"/body.jsonl",
                                         log=run+"/top.json", settings=run+"/settings.json",
                                         lens=run+"/lens.json"))


def positive(v):
    x = float(v)
    check(math.isfinite(x) and x > 0, "positive finite measurement required")
    return x


def track(ref, face):
    origin = np.asarray(ref.cfg["world_from_bench_mm_deg"], float)
    theta = math.radians(origin[2])
    t, p = ref.poses["own"]
    local = (p[:, :2] - origin[:2]) @ rotation(theta)
    delta = p[:, 2] - theta - math.radians(HEAD[face])
    yaw = np.rad2deg((delta + math.pi) % (2*math.pi) - math.pi)
    check(abs(yaw).max() < 10, "selected face not aligned with bench +X")
    return t, local, yaw


def approach_resolved(m):
    # Same numerical tolerance as fit.lag. The actual uncertainty comes from
    # the speed feasibility region, not a fixed minimum trial speed.
    line = m.get("approach",{})
    bounds = line.get("speed_interval_mm_s")
    return bool(line.get("linear_fit_within_bounds") and bounds and bounds[0] > 1.e-7)


def metrics(ref, streams, face, mode, scale, encoder_error):
    # Commands and D feedback live in the same body clock. Only compare steady plateaus.
    tx = [r for r in streams["tx"] if ref.start <= r["sent_ns"] <= ref.end]
    rx = [r for r in streams["feedback"] if ref.start <= r["received_ns"] <= ref.end]
    cfg = ref.quality
    for rows, key in ((tx, "sent_ns"), (rx, "received_ns")):
        stamps = [ref.seconds(r[key]) for r in rows]
        check(len(rows) >= 6 and np.diff([0., *stamps, ref.length]).max()*1000
              <= cfg["max_tx_gap_ms"] + 1e-6, "missing tx or feedback heartbeat")
    check(all(not r["state"].disabled for r in rx), "disabled feedback")
    check(all(a["decision_ns"] <= b["decision_ns"] for a,b in zip(tx,tx[1:])),
          "decision order")
    axis = np.asarray(CMD[face])
    wire = np.array([r["body_mm_s"] for r in tx])
    u = wire[:, :2] @ axis
    check(not wire[:, 2].any() and np.array_equal(wire[:, :2], u[:, None]*axis),
          "not an axial trial")
    starts = np.r_[0, np.flatnonzero(np.diff(u)) + 1]
    if not u[0]:
        starts = starts[1:]
    signature = tuple(int(u[i]) for i in starts)
    check((mode == "stop" and len(starts) == 2 and signature[0] > 0 and signature[1] == 0)
          or (mode == "reverse" and len(starts) == 3 and signature[0] < 0 < signature[1]
              and signature[2] == 0), "expected one-step stop or opposite to selected face to zero")
    check([i for i,r in enumerate(tx) if r["brake"]] == [starts[-1]], "terminal brake tag")
    begin, event = (ref.seconds(tx[i]["sent_ns"]) for i in starts[:2])
    stop = ref.seconds(tx[starts[-1]]["sent_ns"])
    t, xy, yaw = track(ref, face)
    err = cfg["reference_error_mm"]
    dt = ref.max_error_ms * .001
    sign = 1 if mode == "stop" else -1
    pre = cfg["pre_duration_s"]
    check(pre > 4*dt and event - begin >= pre + dt, "insufficient approach")
    use = (t >= event - pre) & (t < event - dt)
    line, _ = plateau(t[use]-event, sign*xy[use, 0], err, dt)
    before = [r["state"] for r in rx if event-pre <= ref.seconds(r["received_ns"]) < event-dt]
    check(len(before) >= 5, "feedback plateau too short")
    reported = np.array([[s.forward, s.left] for s in before]) @ axis * (sign*1000*scale)
    voltage = statistics.median(s.battery_v for s in before)
    check(voltage > 0, "invalid battery feedback")
    center = float(np.median(reported))
    speed = gap = ratio = None
    separated = None
    if line["linear_fit_within_bounds"]:
        speed = line["slope_mm_s"]
        gap = center - speed
        # Residual sensitivity includes feedback variation, metrology and stated calibration.
        lo = float(reported.min()) - encoder_error
        bound = line["speed_interval_mm_s"]
        separated = bool(lo > bound[1])
        if lo > 0:
            ratio = gap / center
    result = dict(commands_mm_s=signature, approach_duration_s=event-begin,
                  event_sent_ns=tx[starts[1]]["sent_ns"],
                  battery_v=voltage, approach=line,
                  approach_ground_mm_s=speed, approach_encoder_mm_s=center,
                  encoder_minus_ground_mm_s=gap, slip_proxy=ratio,
                  encoder_above_ground_band=separated,
                  yaw_peak_deg=float(abs(yaw).max()), drift_range_mm=float(np.ptp(xy[:,1])))
    status = ("moving" if approach_resolved(result) else
              "unstable" if speed is None else "zero_not_excluded")
    result["approach_status"] = status
    if mode == "stop":
        # Reuse existing plateau, braking, stationary-tail and front edge checks. Its virtual
        # line and edge-error fields do not enter the centre measurements reported here.
        end = braking(ref, streams, face, 750., 33.5, .15)["events"]["zero"]
        if status == "moving":
            result.update(stop_final_mm=end["final_center_mm"],
                          stop_peak_mm=end["sampled_peak_center_mm"],
                          edge_peak_mm=end["sampled_peak_front_edge_mm"],
                          lag_ms=end["fit"]["equivalent_ms"] if end["fit"]["status"] == "resolved_positive" else None)
        else:
            result.update(stop_final_mm=None,stop_peak_mm=None,edge_peak_mm=None,lag_ms=None)
    else:
        check(stop-event >= .3-1e-9 and event - begin >= .15 and
              event + .3 <= ref.length, "need 300 ms unbroken new command")
        rows = np.column_stack([(t-event)*1000, xy, np.ones(len(t))])
        m = reversal(rows, "+x", min(150., cfg["max_frame_gap_ms"]+1e-6))
        if status != "moving":
            result.update(signed_mm_150=None,signed_mm_300=None,cross_mm_300=None,
                          prior_mm_s=m["prior_150ms_mean_signed_mm_s"])
            return result
        check(m["prior_150ms_mean_signed_mm_s"] * .15 < -2*err,
              "no resolved opposite initial displacement")
        result.update(signed_mm_150=m["signed_mm_150"], signed_mm_300=m["signed_mm_300"],
                      cross_mm_300=m["cross_axis_mm_300"], prior_mm_s=m["prior_150ms_mean_signed_mm_s"])
    return result


def model_gap(profile, pieces, metrics):
    """Compare a matched command event to the free fixed-parameter ArenaV2 response.

    Zero extra latency. Initial signed velocity is the observed pre-event
    plateau. Commands are already WHEELTEC wire values in mm/s. No yaw,
    contacts or load model. Keep the loaded cases separate.
    """
    if pieces:
        return dict(status="loaded_no_free_model")
    speed = metrics["approach_ground_mm_s"]
    if speed is None or speed <= 0 or ("approach" in metrics and not approach_resolved(metrics)):
        return dict(status="unresolved_approach")
    reverse = profile == "reverse"
    velocity = -speed if reverse else speed
    target = metrics["commands_mm_s"][1]
    if abs(target) > 650 or abs(metrics["commands_mm_s"][0]) > 650:
        return dict(status="outside_speed_envelope")
    out = dict(status="unladen_nominal", arrival_mm_s=velocity,
               request_after_mm_s=target, sim_mm={}, observed_minus_sim_mm={})
    # strategy_v2.arena_v2._drive_v2 + 5 ms semi-implicit Euler.
    position = 0.
    for i in range(1,401):
        velocity += .005*max(-1800.,min(1800.,(target-velocity)/.035))
        position += velocity*.005
        key = None
        if reverse and i in (30,60):
            key = "signed_mm_"+str(i*5)
        elif not reverse and i == 400 and abs(velocity) < .001:
            key = "stop_final_mm"
        if key is not None:
            out["sim_mm"][key] = position
            out["observed_minus_sim_mm"][key] = metrics[key]-position
    return out


def evidence(path):
    """Archive provenance only. A digest does not prove what was visible in the video."""
    check(path.is_file() and path.stat().st_size > 0, "missing recording")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_load(trace, proof, header, streams, ref, event, n):
    """Count retained pieces at manually reviewed exposure times on the recorder clock.

    Require bracketing samples whose entire uncertainty intervals lie beyond the
    window endpoints. Unknown or missing observations cannot confirm the load.
    """
    if not n:
        check(trace is None, "no contact annotations in empty-course trials")
        return dict(status="empty", approach_full=True, braking_full=True)
    if trace is None:
        return dict(status="unverified", approach_full=False, braking_full=False)
    check(trace.get("schema") == 1 and trace["video_sha256"] == proof and
          trace["pieces"] == n and trace["run_id"] == header["run_id"],
          "load trace identity or recording mismatch")
    frames = trace["events"]
    cfg = ref.quality
    check(frames and trace["sync"]["mode"] in ("shared_host","optical"), "load clock mode")
    if header["source"] == "pi":
        boot = trace["boot"]
        check(isinstance(boot,str) and len(boot)==64 and
              all(c in "0123456789abcdef" for c in boot), "expected load camera boot identity")
    # The capture timestamp is start of exposure. The supplied bound includes
    # rolling readout when applicable. No extrapolation outside an optical fit.
    extra = stamp(trace["readout_ns"])
    if trace["sync"]["mode"] == "optical":
        check(0 <= trace["sync"]["onboard_readout_bound_ms"] < 100,
              "invalid light readout bound")
        check(all(math.isfinite(f["level"]) and 0<=f["level"]<=255 for f in frames),
              "missing witness light samples")
    light = [dict(f,exposure_us=positive(f["exposure_us"])+extra/1000) for f in frames]
    clock = ClockMap(header, dict(trace, light=light), streams["light"], trace["sync"])
    samples = []
    last_start = -1
    for i, f in enumerate(frames):
        start = stamp(f["sensor_ns"])
        count = f["count"]
        check(stamp(f["frame"]) == i and start > last_start, "load frame order")
        check(count is None or (type(count) is int and 0 <= count <= n), "invalid load count")
        last_start = start
        finish = start + math.ceil(positive(f["exposure_us"])*1000) + extra
        if clock.bounds and (start < clock.bounds[0] or finish > clock.bounds[1]):
            continue
        a, da = clock.map(start)
        b, db = clock.map(finish)
        samples.append((a-da, b+db, count, i, start, finish))
    padding = math.ceil(ref.max_error_ms*1e6)
    begin = event - math.ceil(cfg["pre_duration_s"]*1e9) - padding
    settled = ref.end - round(cfg["rest_duration_s"]*1e9) + padding
    check(begin < event < settled, "invalid load window")

    def inspect(start, end):
        first = max((i for i,s in enumerate(samples) if s[1] <= start), default=None)
        final = next((i for i,s in enumerate(samples) if s[0] >= end), None)
        span = samples[first:None if final is None else final+1]
        # Retain all observed losses even when the window is not fully covered.
        counts = [s[2] for s in span if s[2] is not None]
        deficit = [s for s in span if s[2] is not None and s[2] < n]
        # Adjacent exposures share the affine clock offset. Only the rate affects their gap.
        rate = float(clock.vertices[:,0].max())
        gap = math.ceil(max((b[5]-a[4] for a,b in zip(span,span[1:])), default=0)*rate)
        covered = (first is not None and final is not None and len(counts) == len(span)
                   and gap <= cfg["max_frame_gap_ms"]*1e6)
        return dict(window_ns=[start,end], known_samples=len(counts),
                    min_count=min(counts,default=None), max_gap_bound_ms=gap/1e6,
                    first_short_frame=deficit[0][3] if deficit else None,
                    first_short_ns=list(deficit[0][:2]) if deficit else None,
                    covered=covered, full=covered and not deficit)

    speed = inspect(begin,event)
    brake = inspect(event,settled)
    return dict(status="annotated", approach_full=speed["full"], braking_full=brake["full"],
                clock=clock.report, approach=speed, braking=brake)


def analyze(base, row):
    check(all(row[k] and row[k].strip() for k in FIELDS if k not in ("advanced200","witness","load_trace")),
          "missing trial fields")
    n = int(row["pieces"])
    face, mode = row["face"], row["profile"]
    check((face, mode, n) in CELLS and row["wheel"] in WHEELS, "unknown test cell")
    check(row["fixed_checked"] == "yes" and row["contact_checked"] == ("yes" if n else "empty"),
          "confirm fixed plate and load observation")
    advanced = int(row["advanced200"]) if n else None
    check((n and 0 <= advanced <= n) or (not n and not row["advanced200"].strip()), "invalid count")
    paths = {k: base / row[k] for k in PATHS}
    header, streams = load(paths["body"])
    check("stationary" not in header, "stationary hand trial cannot verify vehicle motion")
    settings = read(paths["settings"])
    check(header["run_id"] == row["run_id"] and settings["mode"] ==
          ("fixed_push" if n else "open_brake"), "run or load mismatch")
    check(isinstance(settings["setup_id"],str) and settings["setup_id"].strip(), "setup identity required")
    top = read(paths["log"])
    check(not any("6" in f["corners"] for f in top["events"]), "dummy not allowed")
    lens = read(paths["lens"])
    trace = None
    if (row.get("load_trace") or "").strip():
        paths["load_trace"] = base / row["load_trace"]
        trace = read(paths["load_trace"])
    video = base / row["witness"] if (row.get("witness") or "").strip() else None
    y8 = video is not None and video.suffix.lower() == ".y8"
    raw_marked = (top.get("kind") == "stop_luma" or "meta_sha256" in top or
                  "raw_sha256" in top or any("saved_ns" in f for f in top["events"]) or
                  (trace is not None and "meta_sha256" in trace))
    check(not raw_marked or y8, "Y8 archive requires original raw.y8 even on unloaded trials")
    proof = None
    if header["source"] == "pi":
        check(not header["run_id"].upper().startswith("SYN-") and
              top["profile"]["id"] not in ("SIM","") and top["profile"]["optics"] != "SIM",
              "synthetic markers on pi input")
        for obj in (header, top):
            boot = obj["boot"]
            check(isinstance(boot, str) and len(boot) == 64 and
                  all(c in "0123456789abcdef" for c in boot), "expected Pi boot identity")
        if n and not y8:
            check(video is not None, "loaded Pi trial needs video")
            check(video.suffix.lower() in {".mp4",".mov",".avi",".mkv",".h264",".m4v",".webm"},
                  "expected per-trial witness video")
            proof = evidence(video)
    if y8:
        from hardware_v3.stop.witness import verify
        proof = verify(video,top,lens,settings,n,trace)
    level = ("synthetic_only" if header["source"] == "synthetic" else
             "same_exposure_y8" if y8 else
             "independent_video_manual" if proof else "legacy_corners_only")
    raw = extract(top, lens, settings)
    # Reference's open_brake means a single tracked vehicle without ID6. Keep the load
    # designation in the archived config and in the result, never overload the legacy API.
    ref = Reference(header, streams, raw, dict(settings, mode="open_brake"))
    scale, error = positive(row["encoder_scale"]), positive(row["encoder_error_mm_s"])
    m = metrics(ref, streams, face, mode, scale, error)
    m["advanced200"] = advanced
    review = audit_load(trace, proof, header, streams, ref, m["event_sent_ns"], n)
    return dict(source=header["source"], run_id=row["run_id"], pair=row["pair"],
                wheel=row["wheel"], face=face, profile=mode, pieces=n,
                setup=settings["setup_id"], mass_g=positive(row["mass_g"]),
                conditions={k: row[k] for k in CONDITIONS}, scale=scale, encoder_error=error,
                reference=ref.report, metrics=m, video_sha256=proof, load_review=review,
                witness_level=level,
                arena_gap=model_gap(mode,n,m),
                segment=[header["boot"],ref.start,ref.end],
                sha256={k:evidence(p) for k,p in paths.items()})

DELTA = ("approach_ground_mm_s", "approach_encoder_mm_s", "encoder_minus_ground_mm_s", "slip_proxy",
         "drift_range_mm", "yaw_peak_deg", "stop_final_mm", "stop_peak_mm", "edge_peak_mm",
         "lag_ms", "signed_mm_150", "signed_mm_300", "cross_mm_300", "advanced200")


def compare(runs, max_dv, max_dm, max_speed_diff):
    for bound in (max_dv, max_dm, max_speed_diff):
        positive(bound)
    check(runs and len({r["source"] for r in runs}) == 1, "mixed or empty sources")
    check(len({r["run_id"] for r in runs}) == len(runs), "duplicate run")
    for key in ("body", "log"):
        check(len({r["sha256"][key] for r in runs}) == len(runs), "duplicate "+key)
    videos = [r["video_sha256"] for r in runs if r["video_sha256"]]
    check(len(videos) == len(set(videos)), "duplicate witness recording")
    if runs[0]["source"] == "pi":
        windows = sorted(r["segment"] for r in runs)
        check(all(a[0] != b[0] or a[2] <= b[1] for a,b in zip(windows,windows[1:])),
              "same Pi boot and overlapping trial segments")
    pairs = defaultdict(dict)
    for r in runs:
        group = pairs[r["pair"]]
        check(r["wheel"] not in group, "duplicate wheel in pair")
        group[r["wheel"]] = r
    valid = defaultdict(list)
    details = []
    for pair, group in pairs.items():
        check(set(group) == set(WHEELS), "missing paired wheel")
        a,b = (group[k] for k in WHEELS)
        check(all(a[k] == b[k] for k in ("conditions", "profile", "face", "pieces")) and
              a["sha256"]["lens"] == b["sha256"]["lens"], "different trial conditions")
        x,y = a["metrics"], b["metrics"]
        check(x["commands_mm_s"] == y["commands_mm_s"], "different command profiles")
        reasons = []
        if abs(x["battery_v"]-y["battery_v"]) > max_dv:
            reasons.append("voltage")
        if abs(a["mass_g"]-b["mass_g"]) > max_dm:
            reasons.append("mass")
        if None in (x["approach_ground_mm_s"], y["approach_ground_mm_s"]):
            reasons.append("unstable_approach")
        delta = {k: y[k]-x[k] for k in DELTA if x.get(k) is not None and y.get(k) is not None}
        same_duration = abs(x["approach_duration_s"]-y["approach_duration_s"]) < .001
        if not same_duration:
            delta.pop("advanced200",None)
        moving = approach_resolved(x) and approach_resolved(y)
        matched = (moving and "approach_ground_mm_s" in delta and
                   abs(delta["approach_ground_mm_s"]) <= max_speed_diff)
        # Keep speed and push comparisons at equal command. Compare braking and reversal
        # only when the incoming ground speeds are also close.
        approach_full = all(r["load_review"]["approach_full"] for r in (a,b))
        braking_full = approach_full and all(r["load_review"]["braking_full"] for r in (a,b))
        if not approach_full:
            # Never turn an initially 15-piece run into a 15-piece traction measurement
            # if either vehicle lost pieces or visibility during the speed fit.
            delta = {k:v for k,v in delta.items() if k == "advanced200"}
        elif not braking_full:
            # These cover the whole motion, including the unverified braking interval.
            delta.pop("drift_range_mm",None)
            delta.pop("yaw_peak_deg",None)
        if not matched or not braking_full:
            for k in ("stop_final_mm","stop_peak_mm","edge_peak_mm","lag_ms",
                      "signed_mm_150","signed_mm_300","cross_mm_300"):
                delta.pop(k,None)
        outcomes = {r["wheel"]:dict(advanced200=r["metrics"]["advanced200"],
                    approach_status=r["metrics"].get("approach_status","unverified"),
                    witness_level=r.get("witness_level","unverified"),
                    load_review=r["load_review"]) for r in (a,b)}
        item = dict(pair=pair, face=a["face"], profile=a["profile"], pieces=a["pieces"],
                    load_matched_approach=approach_full, load_matched_braking=braking_full,
                    outcomes=outcomes, approach_resolved_both=moving,
                    excluded=reasons, incoming_speeds_matched=matched, duration_within_1ms=same_duration,
                    silicone_minus_stock=delta if not reasons else {})
        details.append(item)
        if not reasons:
            key = (a["face"],a["profile"],a["pieces"],tuple(x["commands_mm_s"]),
                   tuple(a["conditions"][k] for k in CONDITIONS),a["setup"],b["setup"],a["sha256"]["lens"])
            valid[key].append(item)
    summaries = []
    for key, group in valid.items():
        stats = {}
        for metric in DELTA:
            obs = [e["silicone_minus_stock"][metric] for e in group if metric in e["silicone_minus_stock"]]
            if obs:
                stats[metric] = dict(n=len(obs), median=statistics.median(obs), min=min(obs), max=max(obs))
        summaries.append(dict(face=key[0],profile=key[1],pieces=key[2],commands_mm_s=key[3],
                              conditions=dict(zip(CONDITIONS,key[4])),setups=list(key[5:7]),
                              pairs=[e["pair"] for e in group], silicone_minus_stock=stats))
    cells = [key[:3] for key, group in valid.items()
             if any(item["load_matched_braking"] and item["incoming_speeds_matched"] for item in group)]
    source = runs[0]["source"]
    return dict(source=source, motion_authorized=False, fan_authorized=False,
                evidence="pi_logs_manual_review_required" if source=="pi" else "synthetic_only",
                bounds=dict(voltage_v=max_dv,mass_g=max_dm,incoming_mm_s=max_speed_diff),
                missing_cells=[cell for cell in CELLS if cell not in cells],
                groups=summaries, comparisons=details, runs=runs)


def batch(sheet, *thresholds):
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        data = csv.DictReader(f)
        check(tuple(data.fieldnames or ()) in (FIELDS,FIELDS[:-1]), "use generated sheet")
        runs = []
        for row in data:
            try:
                runs.append(analyze(sheet.parent, row))
            except (KeyError, TypeError, ValueError, OSError) as e:
                raise ValueError(f"row {data.line_num}: {e}") from e
    return compare(runs, *thresholds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    init = tasks.add_parser("init")
    init.add_argument("sheet", type=Path)
    init.add_argument("--repeats", type=int, default=1)
    audit = tasks.add_parser("audit")
    audit.add_argument("sheet", type=Path)
    audit.add_argument("--out", type=Path, required=True)
    for flag in ("voltage-v","mass-g","speed-mm-s"):
        audit.add_argument("--max-"+flag, type=float, required=True)
    args = parser.parse_args()
    if args.task == "init":
        template(args.sheet, args.repeats)
    else:
        result = batch(args.sheet, args.max_voltage_v, args.max_mass_g, args.max_speed_mm_s)
        write(args.out, result)
        print(result["evidence"], len(result["groups"]), "groups", len(result["missing_cells"]), "uncovered cells")


if __name__ == "__main__":
    main()
