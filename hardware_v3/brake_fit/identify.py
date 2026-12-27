"""Offline, no-contact, one-axis Mini identification. No vehicle or Arena writes."""
from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from hardware_v3.stop.geometry import Reference
from hardware_v3.stop.log import check, load
from hardware_v3.stop.overhead import extract
from . import grip
from .fit import plateau, read, write

DT, TAU, NOMINAL = .005, .035, 1800.
OPPOSITE = dict(F="B", B="F", L="R", R="L")


@dataclass(frozen=True)
class Trace:
    run: str
    face: str                  # stop: incoming direction, reverse: requested direction
    profile: str
    speed: float               # positive approach magnitude, mm/s
    speed_range: tuple
    target: float              # zero or positive after the step, mm/s
    times: np.ndarray
    x: np.ndarray              # measured displacement along the acceleration direction
    error: float               # absolute positional + timing error, mm
    wire_before: int | None = None
    decision: dict | None = None

    @property
    def force(self):
        return OPPOSITE[self.face] if self.profile == "stop" else self.face


def _transition(r, base, row):
    """Reconstruct physical exposure times. Never fit differentiated pose samples."""
    paths = {k:base / row[k] for k in grip.PATHS}
    header, streams = load(paths["body"])
    settings = read(paths["settings"])
    top = read(paths["log"])
    raw = extract(top, read(paths["lens"]), settings)
    ref = Reference(header, streams, raw, settings)
    check(all(grip.evidence(p) == r["sha256"][k] for k,p in paths.items()),
          "raw files changed during audit")
    m = r["metrics"]
    event = ref.seconds(m["event_sent_ns"])
    reverse = r["profile"] == "reverse"
    end = ref.length
    if reverse:
        end = next(ref.seconds(v["sent_ns"]) for v in streams["tx"]
                   if v["brake"] and ref.start <= v["sent_ns"] <= ref.end)
    t,xy,_ = grip.track(ref, r["face"])
    err,dt = ref.quality["reference_error_mm"], ref.max_error_ms * .001
    before = (t >= event-ref.quality["pre_duration_s"]) & (t < event-dt)
    t = t - event
    sign = -1 if reverse else 1
    line,q = plateau(t[before],sign*xy[before,0],err,dt)
    check(q is not None and line["linear_fit_within_bounds"] and
          abs(line["slope_mm_s"] - m["approach_ground_mm_s"]) < 1.e-6,
          "cannot reproduce approach")
    # The fitted intercept is the position at the actual tx, not the nearest exposure.
    origin = line["intercept_mm"]
    use = (t > dt) & (t <= end - event - dt)
    check(use.sum() >= 2, "transient not observed")
    target = m["commands_mm_s"][1]
    lo,hi = line["speed_interval_mm_s"]
    error = float(err + np.max(abs(q[:,1] - origin)) + max(hi,target)*dt)
    # The plant model starts at first host write return. Keep the pre-write
    # interval separate. No serial age or area-equivalent stop lag is added twice.
    when = m["event_sent_ns"]
    tx = next(w for w in streams["tx"] if w["sent_ns"]==when)
    decision_ns = tx["decision_ns"]
    delay = (when-decision_ns)*1.e-9
    reuse = any(w["sent_ns"]<when and w["decision_ns"]==decision_ns for w in streams["tx"])
    decision = None
    if (not reuse and delay<=ref.quality["pre_duration_s"] and decision_ns>=ref.start
            and t[0]<=-delay):
        samples = {}
        for ms in (150,300):
            qtime = ms/1000.-delay
            if t[0]<=qtime<=min(t[-1],end-event-dt):
                samples[str(ms)]=float(sign*(np.interp(-delay,t,xy[:,0])-np.interp(qtime,t,xy[:,0])))
        decision=dict(age_ns=when-decision_ns,along_accel_mm=samples)
    trace = Trace(r["run_id"],r["face"],r["profile"],line["slope_mm_s"],
                  (lo,hi),target,t[use],origin - sign*xy[use,0],error,m["commands_mm_s"][0],decision)
    window = (top["boot"],top["events"][0]["sensor_ns"],top["events"][-1]["sensor_ns"])
    return trace,window,settings["own"]


def _path(t, speed, target, brake, drive):
    # Local increasing axis. After a reversal crosses zero the capacity changes.
    v, x = -speed, 0.
    grid = np.arange(math.ceil(float(t[-1])/DT)+1)*DT
    path = np.zeros_like(grid)
    for j in range(1,len(grid)):
        v += DT*min((target-v)/TAU, brake if v < 0 else drive)
        x += DT*v
        path[j] = x
    return np.interp(t,grid,path)


def _envelope(r, brake, drive):
    """Outer support, not a statistical confidence interval.

    For a fixed phase the velocity update is increasing in v and in the cap.
    An interval spanning zero needs both one-sided limits at the phase change.
    Propagating position and velocity independently only widens the range.
    """
    def step(v,cap):
        return v + DT*min((r.target-v)/TAU,cap)

    grid = np.arange(math.ceil(float(r.times[-1])/DT)+1)*DT
    low,high = np.zeros_like(grid), np.zeros_like(grid)
    a,b = -r.speed_range[1], -r.speed_range[0]
    for j in range(1,len(grid)):
        if b < 0:
            a,b = step(a,brake[0]), step(b,brake[1])
        elif a >= 0:
            a,b = step(a,drive[0]), step(b,drive[1])
        else:
            a,b = min(step(a,brake[0]),step(0.,drive[0])), max(step(0.,brake[1]),step(b,drive[1]))
        low[j],high[j] = low[j-1]+DT*a,high[j-1]+DT*b
    return np.interp(r.times,grid,low)-r.error, np.interp(r.times,grid,high)+r.error


def _gaps(r,cap,braking):
    # During a stop the drive parameter is never used.
    br = (cap,cap) if braking is None else braking
    low,high = _envelope(r,br,(cap,cap))
    return float(np.max(r.x-high)),float(np.max(low-r.x))


def _excited(r,bounds,braking):
    return _gaps(r,bounds[0],braking)[0] > 1.e-7 and _gaps(r,bounds[1],braking)[1] > 1.e-7


def _fit_cell(rows, bounds, braking=None):
    """Resolve braking from zero commands first. Then profile the drive cap."""
    repeats = Counter((r.wire_before,r.target) for r in rows)
    if not repeats or min(repeats.values()) < 2:
        return None,"insufficient_repeats"
    br_interval = None if braking is None else braking[1]
    # At least two independent runs must each distinguish both search limits.
    lo,hi = bounds
    resolved = Counter((r.wire_before,r.target) for r in rows if _excited(r,bounds,br_interval))
    if not resolved or max(resolved.values()) < 2:
        return None,"bounds_not_resolved"
    def extreme(cap,i):
        return max(_gaps(r,cap,br_interval)[i] for r in rows)
    if extreme(hi,0) >= 0 or extreme(lo,1) >= 0:
        return None,"inconsistent_transients"
    lower = brentq(extreme,lo,hi,args=(0,))
    upper = brentq(extreme,lo,hi,args=(1,))
    if lower >= upper:
        return None,"no_common_support"

    def loss(cap):
        br = cap if braking is None else braking[0]
        return sum(float(np.mean((_path(r.times,r.speed,r.target,br,cap)-r.x)**2))
                   for r in rows)
    fit = minimize_scalar(loss,bounds=(lower,upper),method="bounded")
    if not fit.success or not math.isfinite(fit.fun):
        return None,"optimization_failed"
    return (float(fit.x),(lower,upper)),"resolved"


def decision_check(r,brake,drive):
    """Replay only the recorded approach and horizons, never extrapolate a missing label."""
    if r.decision is None:
        return None
    delay = r.decision["age_ns"]*1.e-9
    out = dict(write_age_ms=r.decision["age_ns"]/1e6,along_accel_mm={})
    for key,measured in r.decision["along_accel_mm"].items():
        dt = int(key)*.001
        wait = min(dt,delay)
        post = np.array([dt-wait])
        ideal = _path(np.array([dt]),r.speed,r.target,NOMINAL,NOMINAL)[0]
        nominal = -r.speed*wait + _path(post,r.speed,r.target,NOMINAL,NOMINAL)[0]
        fit = -r.speed*wait + _path(post,r.speed,r.target,brake,drive)[0]
        out["along_accel_mm"][key]=dict(measured=measured,nominal_now=float(ideal),
            nominal_after_write=float(nominal),fitted_after_write=float(fit),
            fitted_residual=float(fit-measured))
    return out


def _evaluate(r,brake,drive):
    def residual(b,d):
        x = _path(r.times,r.speed,r.target,b,d)-r.x
        return dict(rmse_mm=float(np.sqrt(np.mean(x*x))),peak_abs_mm=float(np.max(abs(x))),
                    last_signed_error_mm=float(x[-1]))
    low,high = _envelope(r,(brake,brake),(drive,drive))
    outside = float(max(0.,max(r.x-high),max(low-r.x)))
    return dict(run_id=r.run,face=r.face,profile=r.profile,force_face=r.force,
                approach_mm_s=r.speed,approach_interval_mm_s=r.speed_range,
                target_mm_s=r.target,frames=len(r.times),last_s=float(r.times[-1]),
                position_allowance_mm=r.error,outside_envelope_mm=outside,
                decision_check=decision_check(r,brake,drive),
                nominal=residual(NOMINAL,NOMINAL),fitted=residual(brake,drive))


def _estimate(train,holdout,bounds):
    check(0 < bounds[0] < bounds[1] and math.isfinite(bounds[1]),"acceleration bounds")
    runs = [r.run for r in train+holdout]
    check(len(set(runs)) == len(runs),"trial leakage")
    out = dict(status="unidentified",candidate=None,cells={})
    candidate = dict(brake_mm_s2={},drive_mm_s2={})
    for force in OPPOSITE:
        braking = None
        for profile,field in (("stop","brake_mm_s2"),("reverse","drive_mm_s2")):
            key = force+"_"+profile
            rows = [r for r in train if r.force == force and r.profile == profile]
            held = [r for r in holdout if r.force == force and r.profile == profile]
            reasons = dict(train=[r.run for r in rows],holdout=[r.run for r in held])
            out["cells"][key] = reasons
            if not held:
                reasons["status"] = "missing_holdout"
                continue
            if profile == "reverse" and braking is None:
                reasons["status"] = "unresolved_brake"
                continue
            fit,status = _fit_cell(rows,bounds,braking)
            reasons["status"] = status
            if fit is not None:
                if profile == "stop":
                    braking = fit
                candidate[field][force] = fit[0]
    if any(c["status"] != "resolved" for c in out["cells"].values()):
        return out
    for name,rows in (("train",train),("holdout",holdout)):
        out[name] = [_evaluate(r,candidate["brake_mm_s2"][r.force],
                               candidate["drive_mm_s2"][r.force]) for r in rows]
        if any(s["outside_envelope_mm"] > 1.e-7 for s in out[name]):
            out["status"] = name+"_mismatch"
            return out
    # A perfectly predicted low-speed run need not exercise a single limit.
    # Check only after the training estimates and holdout errors are frozen.
    covered = set()
    for r in holdout:
        b = candidate["brake_mm_s2"][r.force]
        if _excited(r,bounds,None if r.profile=="stop" else (b,b)):
            covered.add(r.force+"_"+r.profile)
    for key in set(out["cells"])-covered:
        out["cells"][key]["status"] = "holdout_not_excited"
        out["status"] = "holdout_not_excited"
    if len(covered) != len(out["cells"]):
        return out
    out.update(status="holdout_supported",candidate=candidate)
    return out


def _validate(runs,limits):
    check(runs,"no complete trials")
    pairs = grip.compare(runs,*limits)["comparisons"]
    check(all(not p["excluded"] and p["incoming_speeds_matched"] and
              p["load_matched_braking"] for p in pairs),"unmatched pairs")
    first = runs[0]
    check(all(r["conditions"] == first["conditions"] and
              r["sha256"]["lens"] == first["sha256"]["lens"] for r in runs),
          "mixed condition or lens")
    check(all(first["conditions"][k]=="empty" for k in ("layout","piece_set")),
          "empty layout and piece_set required")
    for wheel in grip.WHEELS:
        group = [r for r in runs if r["wheel"] == wheel]
        check(np.ptp([r["mass_g"] for r in group]) <= limits[1] and
              np.ptp([r["metrics"]["battery_v"] for r in group]) <= limits[0],
              "mass or supply changed across runs")
        for face in OPPOSITE:
            check(len({(r["setup"],r["scale"],r["encoder_error"]) for r in group
                       if r["face"] == face}) <= 1,"mixed setup within wheel and face")


def _eligible(run):
    m = run["metrics"]
    check(run["source"]=="pi" and not run["pieces"] and run["load_review"]["status"]=="empty",
          "only empty Pi trials")
    check(grip.approach_resolved(m) and m["slip_proxy"] is not None and
          m["encoder_above_ground_band"] is False,"stall or encoder slip")
    lo,hi = m["approach"]["speed_interval_mm_s"]
    check(lo <= abs(m["commands_mm_s"][0]) <= hi and
          m["approach_encoder_mm_s"] + run["encoder_error"] >= lo and
          max(map(abs,m["commands_mm_s"])) <= 650,"not a tracked command plateau")


def identify(train,holdout,wheel,bounds,limits):
    """Read only original paired CSVs and source trials, never an editable metrics JSON."""
    check(wheel in grip.WHEELS,"wheel")
    sources,records,folds = {},[],{}
    for fold,sheet in (("train",Path(train)),("holdout",Path(holdout))):
        sources[fold] = grip.evidence(sheet)
        with sheet.open(encoding="utf-8-sig",newline="") as f:
            data = csv.DictReader(f)
            check(tuple(data.fieldnames or ()) in (grip.FIELDS,grip.FIELDS[:-1]),"grip CSV required")
            for row in data:
                check(row["pieces"] == "0","only empty rows allowed")
                check(folds.setdefault(row["pair"],fold) == fold,"pair split between folds")
                r = grip.analyze(sheet.parent,row)
                check(r["source"]=="pi","Pi source required")
                if r["wheel"] == wheel:
                    _eligible(r)
                records.append((r,sheet.parent,row))
        check(sources[fold] == grip.evidence(sheet),"sheet changed during audit")
    runs = [r for r,_,_ in records]
    _validate(runs,limits)
    data = dict(train=[],holdout=[])
    windows,own = [],None
    for r,base,row in records:
        if r["wheel"] == wheel:
            trace,window,body = _transition(r,base,row)
            check(own is None or body==own,"body or marker changed")
            own = body
            windows.append(window)
            data[folds[r["pair"]]].append(trace)
    windows.sort()
    check(all(a[0]!=b[0] or a[2]<b[1] for a,b in zip(windows,windows[1:])),
          "overlapping overhead recordings")
    result = _estimate(data["train"],data["holdout"],bounds)
    provenance = [dict(fold=folds[r["pair"]],**{k:r[k] for k in (
        "run_id","pair","wheel","face","profile","setup","segment","sha256",
        "video_sha256","witness_level","mass_g","scale","encoder_error")},
        battery_v=r["metrics"]["battery_v"],commands_mm_s=r["metrics"]["commands_mm_s"])
        for r in runs]
    return dict(schema=1,kind="mini_axial_offline",source="pi",wheel=wheel,
                dt_s=DT,tau_s=TAU,motion_authorized=False,fan_authorized=False,
                sheet_sha256=sources,conditions=runs[0]["conditions"],body=own,
                search_mm_s2=bounds,bounds=dict(voltage_v=limits[0],mass_g=limits[1],
                incoming_mm_s=limits[2]),provenance=provenance,**result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path)
    p.add_argument("holdout",type=Path)
    p.add_argument("--wheel",required=True,choices=grip.WHEELS)
    p.add_argument("--out",required=True,type=Path)
    for field in ("min-accel-mm-s2","max-accel-mm-s2","max-voltage-v","max-mass-g","max-speed-mm-s"):
        p.add_argument("--"+field,type=float,required=True)
    args = p.parse_args()
    result = identify(args.train,args.holdout,args.wheel,
                      (args.min_accel_mm_s2,args.max_accel_mm_s2),
                      (args.max_voltage_v,args.max_mass_g,args.max_speed_mm_s))
    write(args.out,result)
    print(result["status"])


if __name__ == "__main__":
    main()
