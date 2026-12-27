"""Evaluate recorded opponent fixes offline. No policy, detector or device access."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from hardware_v3.stop.log import check, stamp
from .policy_use import receipt, usage

NS = 10**9
MS = 10**6
TRACK_NS = 450 * MS
HEADER = "clock,source,run_id,boot,sample_ns,uncertainty_ns,x_mm,y_mm,yaw_cw_deg,role".split(",")


def xy(values, field=False):
    check(isinstance(values, (list, tuple)) and len(values) == 2 and
          all(type(v) in (float, int) and math.isfinite(v) for v in values), "bad coordinates")
    if field:
        check(0 <= values[0] <= 3000 and 0 <= values[1] <= 2000, "outside field")
    return np.asarray(values, dtype=float)


def reference(report, file, *, gap_ms=100, uncertainty_ms=5):
    """Only accept an independent reference from this boot and this recording."""
    check(report["source"] == "pi" and report["clock"] == "CLOCK_BOOTTIME", "need Pi report")
    check(all(type(report.get(k)) is str and report[k].strip() for k in ("boot","run_id")),
          "missing boot/run_id")
    check(0 < gap_ms <= 100 and 0 <= uncertainty_ms <= 50, "reference limits")
    times, positions, errors = [], [], []
    with file.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        check(reader.fieldnames == HEADER, "use heading_io/reference.template.csv")
        for row in reader:
            check(None not in row and all(report[k] == row[k] for k in HEADER[:4]),
                  "boot, run, source or clock mismatch")
            check(row["role"] == "reference_only", "must be independent reference")
            t = stamp(int(row["sample_ns"]))
            check(not times or t > times[-1], "unordered reference")
            uncertainty = stamp(int(row["uncertainty_ns"]))
            check(uncertainty <= uncertainty_ms * MS, "clock uncertainty")
            check(math.isfinite(float(row["yaw_cw_deg"])), "invalid reference yaw")
            times.append(t)
            errors.append(uncertainty)
            positions.append(xy([float(row["x_mm"]),float(row["y_mm"])], True))
    check(len(times) >= 2, "missing reference")

    def point(t):
        i = bisect_left(times, t)
        if i < len(times) and times[i] == t:
            return positions[i]
        if not 0 < i < len(times) or times[i] - times[i-1] > gap_ms * MS:
            return None
        fraction = (t - times[i-1]) / (times[i] - times[i-1])
        return positions[i-1] + fraction * (positions[i] - positions[i-1])

    def lookup(t):
        pos = point(t)
        # Symmetric 100 ms secant. Never differentiate the tracker's own outputs.
        a, b = t - 50*MS, t + 50*MS
        before, after = point(a), point(b)
        if pos is None or before is None or after is None:
            return pos, None
        i, j = bisect_left(times, a), bisect_left(times, b)
        if times[i] != a:
            i -= 1
        if any(times[k+1] - times[k] > gap_ms * MS for k in range(i,j)):
            return pos, None
        return pos, (after - before) * 10.

    meta = dict(kind="independent_csv", rows=len(times), max_gap_ms=gap_ms,
                max_uncertainty_ns=max(errors), sha256=sha256(file.read_bytes()).hexdigest())
    return lookup, meta


def probe_reference(report):
    """Only the red fixture from live_probe, with positions defined before inference."""
    check(report["source"] == "synthetic" and report["clock"] == "synthetic_ns"
          and report["team"] == "red", "only synthetic live_probe")
    start = stamp(report["start_ns"])
    for row in report["rows"]:
        obs = row["observation"]
        if obs is not None:
            front, rear = (obs["exposure_ns"][k] for k in ("front","rear"))
            j, rem = divmod(front - start - 50*MS, 150*MS)
            check(front == rear and not rem and 0 <= j < 18 and j not in range(6,10),
                  "unexpected live_probe exposure")

    def lookup(t):
        j = (t-start-50*MS)/(150*MS)
        if not 0 <= j <= 17:
            return None,None
        return np.array([450.+116.+710.-6.*j, 1000.-130.+10.*j]), np.array([-6.,10.])/.15
    return lookup, dict(kind="synthetic_live_probe_analytic")


def stats(values):
    if not values:
        return None
    p50, p95 = np.percentile(values, [50,95]).tolist()
    return dict(n=len(values), p50=p50, p95=p95, maximum=max(values),
                rmse=float(np.sqrt(np.mean(np.square(values)))))


def check_usage(report):
    """Replay the delivery identities, without inferring use from the presence of an image."""
    rows = report["rows"]
    if "policy_trace_version" not in report:
        check(not any("policy_use" in r for r in rows), "missing policy trace version")
        return dict(status="unavailable_legacy", calls=None, cameras=None, fixes=None)
    check(type(report["policy_trace_version"]) is int and report["policy_trace_version"] == 1,
          "unknown policy trace version")
    camera = fix = fix_first = None
    for row in rows:
        tick, obs = row["tick_ns"], row["observation"]
        if obs is not None:
            camera, rival = receipt(obs["exposure_ns"], obs["ready_ns"], tick, obs["fix"])
            if report["golden"] or rival is not None:
                fix, fix_first = rival, min(obs["exposure_ns"].values())
        check("policy_use" in row, "missing policy trace")
        use = row["policy_use"]
        check((use is None) == (row.get("ages_s") is None), "incorrect policy call status")
        if row["done_ns"]-tick >= 150*MS:
            check(row["action"] == "stop" and row["reason"] == "late_policy",
                  "late policy result released")
        if use is None:
            check(row["action"] == "stop", "unexecuted policy produced an action")
            continue
        check(isinstance(use, dict) and use == dict(camera=camera,fix=fix),
              "policy input not delivered, changed or reused")
        if camera is not None:
            stamps = camera["exposure_ns"]
            check(tick-min(stamps.values()) < 300*MS and
                  abs(row["ages_s"]["camera"]-(tick-max(stamps.values()))/NS) <= .000006,
                  "expired or mistimed camera use")
        if fix is not None:
            check(tick-fix_first < 300*MS, "expired opponent use")
            if not report["golden"]:
                check(abs(row["ages_s"]["radar"]-(tick-fix["exposure_ns"])/NS) <= .000006,
                      "mistimed opponent use")
        if report.get("timed_gold"):
            used_s = row["gold_clock"]["used_s"]
            check((fix is None and used_s is None) or (fix is not None and used_s is not None
                  and abs(round(used_s*NS) - (fix["exposure_ns"]-report["start_ns"])) <= 1),
                  "gold clock and policy input differ")
        camera = fix = None
    result = usage(rows, stats)
    if "policy_usage" in report:
        check(all(result[k] == report["policy_usage"][k] for k in result if k!="stages_ms"),
              "policy use summary differs")
    return result


def evaluate(report, lookup, meta):
    check(report["shadow_only"] is True and report["sent_frames"] == 0, "not shadow run")
    timed = report.get("timed_gold", False)
    check(type(timed) is bool and (not timed or report["golden"] is True), "bad timed_gold flag")
    start, deadline = stamp(report["start_ns"]), stamp(report["deadline_ns"])
    rows = report["rows"]
    check(rows and rows[-1]["action"] == "stop" and rows[-1]["reason"] == "end", "incomplete run")
    check(type(report["golden"]) is bool and deadline-start == (60 if report["golden"] else 120)*NS,
          "round length")
    end = min(deadline, stamp(rows[-1]["tick_ns"]))
    check(end > start, "empty run")
    events, gaps, reasons = [], [], Counter()
    previous_done, last_exposure, last_fix, fresh = start, {}, -1, 0
    timing = {k:[] for k in ("capture_to_start","process","capture_to_ready","ready_to_tick",
                             "fresh_policy","capture_to_done","all_policy")}
    expiry = None
    for row in rows:
        tick, done = stamp(row["tick_ns"]), stamp(row["done_ns"])
        check(previous_done <= tick <= done, "decision order")
        previous_done = done
        if row is rows[-1]:
            check(row["observation"] is None, "new measurement after close")
            continue
        check(done <= end, "decision after run")
        timing["all_policy"].append((done-tick)/MS)
        if row["action"] == "stop":
            reasons[row.get("reason") or "unspecified"] += 1
        obs = row["observation"]
        if obs is None:
            continue
        fresh += 1
        stamps = obs["exposure_ns"]
        check(set(stamps) == {"front","rear"}, "missing view")
        for camera, value in stamps.items():
            check(stamp(value) > last_exposure.get(camera, start-1), "repeated exposure")
        last_exposure = stamps
        first, last = min(stamps.values()), max(stamps.values())
        check(last-first <= 35*MS and last <= stamp(obs["ready_ns"]) <= tick
              and tick-first < 300*MS, "incorrect camera clock")
        ready = obs["ready_ns"]
        if "begin_ns" in obs:
            begin = stamp(obs["begin_ns"])
            check(last <= begin <= ready, "incorrect processing start")
            timing["capture_to_start"].append((begin-first)/MS)
            timing["process"].append((ready-begin)/MS)
        timing["capture_to_ready"].append((ready-first)/MS)
        timing["ready_to_tick"].append((tick-ready)/MS)
        timing["fresh_policy"].append((done-tick)/MS)
        timing["capture_to_done"].append((done-first)/MS)
        fix = obs["fix"]
        if fix is None:
            continue
        views = fix["cameras"]
        check(views and len(views) == len(set(views)) and set(views) <= set(stamps), "fix cameras")
        t = max(stamps[k] for k in views)
        check(t > last_fix and (not report["golden"] or timed or t == last), "fix order or golden skew")
        check(type(fix["time_s"]) in (float,int) and math.isfinite(fix["time_s"]) and
              abs(round(fix["time_s"]*NS) - (t-start)) <= 1, "fix timestamp differs from exposure")
        last_fix = t
        pos, velocity = xy(fix["xy"], True), xy(fix["velocity"])
        target, speed = lookup(t)
        event = dict(exposure_ns=t, decision_ns=tick, age_ms=(tick-t)/MS, cameras=views,
                     position_mm=pos.tolist(), velocity_mm_s=velocity.tolist(),
                     position_error_mm=None, velocity_error_mm_s=None)
        if target is not None:
            event.update(reference_mm=target.tolist(), position_error_mm=float(np.linalg.norm(pos-target)))
        if speed is not None:
            event.update(reference_mm_s=speed.tolist(), velocity_error_mm_s=float(np.linalg.norm(velocity-speed)))
        # Same state transition as hardware_v3.rival.tracker.RivalTracker._predict.
        # Score at delivery. The policy may only consume this input on a later tick.
        current,_ = lookup(tick)
        if current is not None:
            prediction = pos + velocity*((tick-t)/NS)
            event.update(at_tick_hold_mm=float(np.linalg.norm(pos-current)),
                         at_tick_cv_mm=float(np.linalg.norm(prediction-current)))
        events.append(event)
        # Tracker availability starts at delivery, independent of policy consumption.
        if expiry is not None and tick >= expiry:
            gaps.append(dict(lost_ns=expiry, recovered_ns=tick, duration_ms=(tick-expiry)/MS))
        expiry = t + TRACK_NS
    check(report["fresh"] == fresh and report["fixes"] == len(events), "report counts")
    if expiry is not None and expiry < end:
        gaps.append(dict(lost_ns=expiry, recovered_ns=None, duration_ms=(end-expiry)/MS))
    initial = (events[0]["decision_ns"]-start)/MS if events else None
    pos = [e["position_error_mm"] for e in events if e["position_error_mm"] is not None]
    vel = [e["velocity_error_mm_s"] for e in events if e["velocity_error_mm_s"] is not None]
    hold = [e["at_tick_hold_mm"] for e in events if "at_tick_hold_mm" in e]
    motion = [e["at_tick_cv_mm"] for e in events if "at_tick_cv_mm" in e]
    recovered = [g["duration_ms"] for g in gaps if g["recovered_ns"] is not None]
    duration = (end-start)/MS
    available = duration-initial-sum(g["duration_ms"] for g in gaps) if events else 0.
    return dict(source=report["source"], run_id=report.get("run_id"), golden=report["golden"],
                timed_gold=timed, policy_usage=check_usage(report),
                stages_ms={k:stats(v) for k,v in timing.items()},
                ready_wait_ge150=sum(x>=150 for x in timing["ready_to_tick"]),
                policy_ge150=sum(x>=150 for x in timing["all_policy"]),
                age_ge150=sum(x>=150 for x in timing["capture_to_done"]),
                reference=meta, duration_ms=duration, decisions=len(rows)-1, observations=fresh,
                fixes=len(events), position_mm=stats(pos), velocity_mm_s=stats(vel),
                at_decision=dict(hold_mm=stats(hold),constant_velocity_mm=stats(motion),
                                 improved=sum(y<x for x,y in zip(hold,motion)),
                                 worsened=sum(y>x for x,y in zip(hold,motion)),
                                 unavailable=len(events)-len(hold)),
                unmatched_position=len(events)-len(pos), unmatched_velocity=len(events)-len(vel),
                within75=sum(x <= 75 for x in pos), within150=sum(x <= 150 for x in pos),
                delivery_age_ms=stats([e["age_ms"] for e in events]),
                first_fix_ms=initial, fresh_time_fraction=available/duration,
                losses=len(gaps), reacquired=len(recovered), reacquisition_ms=stats(recovered),
                stops=dict(reasons), outages=gaps, events=events)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("shadow", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", type=Path)
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--timing-only", action="store_true",help="no position reference, audit clocks only")
    p.add_argument("--out", type=Path, required=True)
    opt = p.parse_args()
    data = json.loads(opt.shadow.read_text(encoding="utf-8-sig"))
    reports = data if isinstance(data,list) else [data]
    check(reports and (opt.probe or opt.timing_only or len(reports)==1), "one reference per real round")
    results = []
    for report in reports:
        if opt.timing_only:
            result = evaluate(report,lambda t:(None,None),dict(kind="none"))
            # Missing ground truth cannot imply zero errors or zero recall.
            results.append({k:result[k] for k in ("source","run_id","golden","timed_gold","reference",
                            "duration_ms","decisions","observations","fixes","first_fix_ms",
                            "stages_ms","ready_wait_ge150","policy_ge150","age_ge150","stops","policy_usage")})
        else:
            source = probe_reference(report) if opt.probe else reference(report, opt.reference)
            results.append(evaluate(report, *source))
    with opt.out.open("x", encoding="utf8") as f:
        json.dump(results, f, allow_nan=False, indent=2)
    for result in results:
        print({k:v for k,v in result.items() if k not in ("events","outages")})


if __name__ == "__main__":
    main()
