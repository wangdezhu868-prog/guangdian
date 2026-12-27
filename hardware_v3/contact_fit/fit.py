"""Estimate a kinetic sliding coefficient from independent, speed-matched trials."""
import argparse,hashlib,math
from pathlib import Path
from collections import Counter
import numpy as np
from hardware_v3.force import analysis,motion
from hardware_v3.field.session import read,write

G=9.80665
require=analysis.require


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def blocks(report,blank):
    """Only use disjoint 350 ms exposure/force windows, each moving steadily."""
    rows=report["frames"]
    gate="no_load" if blank else "pushing"
    selected=[];reasons=Counter()
    last=-1
    for i,row in enumerate(rows):
        t=row["time_ns"]
        if t-last<=analysis.WINDOW: continue
        if row["state"]!=gate:
            reasons[row["state"]]+=1
            continue
        # Reapply motion tests for the moving unloaded control. The force
        # reporter deliberately has no motion criterion on a no_load frame.
        seg=[]
        for j in range(i,-1,-1):
            if t-rows[j]["time_ns"]>analysis.WINDOW: break
            seg.append(rows[j])
        seg.reverse()
        if len(seg)<6 or any(e["xy_mm"] is None for e in seg):
            reasons["missing_marker"]+=1
            continue
        s=np.array([(e["time_ns"]-seg[0]["time_ns"])*1.e-9 for e in seg])
        x,y=np.asarray([e["xy_mm"] for e in seg]).T
        if (s[-1]<.289999 or np.max(np.diff(s))>.085001 or x[-1]-x[0]<8
            or np.min(np.diff(x))< -1 or np.ptp(y)>3.):
            reasons["not_straight"]+=1
            continue
        a,b=np.polyfit(s,x,1)
        q=np.polyfit(s,x,2)
        accel=2*q[0]*.001
        # Reject clear ramps. mm/s is converted to m/s before use.
        if (not 20<=a<=220 or np.max(abs(a*s+b-x))>1.25 or
            abs(accel)*s[-1]>.30*a*.001):
            reasons["not_steady"]+=1
            continue
        width=row["force_p90_n"]-row["force_p10_n"]
        if width>max(report["force_floor_n"],.25*abs(row["force_n"])):
            reasons["force_transition"]+=1
            continue
        selected.append(dict(end_ns=t,speed_m_s=a*.001,accel_m_s2=float(accel),
                            force_n=float(row["force_n"]),width_n=width))
        last=t
    require(len(selected)>=2,f"need two separate steady windows in run, got {len(selected)}: {dict(reasons)}")
    return selected,dict(reasons)


def trial(folder,cal,cal_hash,lens,lag,blank,used):
    p=folder/"run.json"
    run=read(p)
    require(run["mode"]=="hand_sled" and run["camera_sha256"],"need hand_sled with external motion")
    if run["source"]=="pi" or "cal_sha256" in run:
        require(run.get("cal_sha256")==cal_hash,"wrong acquisition calibration file")
    raw_hash=digest(p)
    timestamps=(run["boot"],run["rows"][0][1],run["rows"][-1][1])
    require(not any(boot==timestamps[0] and start<=timestamps[2] and timestamps[1]<=end
                    for boot,start,end in used),"repeated or overlapping run")
    used.append(timestamps)
    frames=motion.observations(folder/"camera",run,lens)
    report=analysis.evaluate(run,cal,frames,lag)
    accepted,reasons=blocks(report,blank)
    def median(key):return float(np.median([s[key] for s in accepted]))
    # Scatter and drift are diagnostics, not certified one-sigma quantities.
    uncertainty=max(abs(report["zero_drift_n"]),.5*median("width_n"),
                    float(np.max(np.abs([s["force_n"]-median("force_n") for s in accepted]))))
    return dict(run_sha256=raw_hash,camera_sha256=run["camera_sha256"],steady=accepted,
                skipped=reasons,speed_m_s=median("speed_m_s"),force_n=median("force_n"),
                accel_bound_m_s2=max(abs(s["accel_m_s2"]) for s in accepted),
                force_floor_n=report["force_floor_n"],scatter_n=uncertainty)


def run_manifest(manifest,*,synthetic=False):
    path=Path(manifest)
    cfg=read(path)
    root=path.parent
    source="synthetic" if synthetic else "pi"
    require(all(type(cfg.get(k)) in (int,float) for k in ("piece_mass_g","mass_error_g","adc_lag_ms")),
            "supply measured mass, scale error and ADC delay, use 0 for no delay correction")
    mass=float(cfg["piece_mass_g"])*.001
    dm=float(cfg["mass_error_g"])*.001
    require(0<dm<mass and math.isfinite(mass),"weigh marked piece and include positive scale error")
    require(cfg.get("single_piece") is True and cfg.get("level_surface") is True and
            cfg.get("blank_marker_on_rigid_base") is True,"confirm single piece, level and moving unloaded controls")
    require(bool(cfg["surface_id"].strip()) and bool(cfg["piece_id"].strip()),"surface and piece IDs required")
    lag=float(cfg["adc_lag_ms"])
    cal_path=root/cfg["calibration"]
    cal=read(cal_path);cal_hash=digest(cal_path)
    lens_path=root/cfg["lens_model"];lens=read(lens_path)
    require(cal["profile"]["source"]==lens["source"]==source,"real and synthetic data cannot be combined")
    require(cal["profile"]["mode"]=="hand_sled","fixed_stop cannot identify sliding friction")
    require(len(cfg["pairs"])>=3,"repeat with at least three independent loaded/blank pairs")
    if "stages" in cfg:
        stage_path=root/cfg["stages"]
        require(cal.get("source_sha256")==digest(stage_path),"calibration source changed")
        audit=analysis.fit(read(stage_path))
        require(all(cal[k]==val if isinstance(val,dict) else np.allclose(cal[k],val,atol=1e-9,rtol=1e-9)
                    for k,val in audit.items()),"calibration no longer matches stage data")
    elif not synthetic:
        raise ValueError("supply raw stages.json for the measured calibration")
    cal_error=max(cal["heldout_max_abs_n"],max(map(abs,cal["errors_n"])),max(cal["spread_90_n"]))
    paired=[];used=[]
    for i,item in enumerate(cfg["pairs"]):
        trials={}
        for name in ("blank","loaded"):
            try:
                trials[name]=trial(root/item[name],cal,cal_hash,lens,lag,name=="blank",used)
            except ValueError as e:
                raise ValueError(f"pair {i+1} {name}: {e}") from e
        empty=trials["blank"];loaded=trials["loaded"]
        speed=loaded["speed_m_s"]
        require(abs(speed-empty["speed_m_s"])<=.20*speed,f"unmatched speeds at pair {i+1}")
        force=loaded["force_n"]-empty["force_n"]
        require(force>max(t["force_floor_n"] for t in trials.values()),"below force resolution")
        # Paired blank is only the face sensor's residual. No whole-sled
        # ground resistance is subtracted from this series load cell.
        err=2*cal_error+sum(t["scatter_n"] for t in trials.values())+(mass+dm)*loaded["accel_bound_m_s2"]
        paired.append(dict(**trials,net_n=force,allowance_n=err,speed_m_s=speed,mu_k=force/(mass*G)))
    f=np.array([x["net_n"] for x in paired]);u=np.array([x["allowance_n"] for x in paired])
    v=np.array([x["speed_m_s"] for x in paired])
    require(v.max()/v.min()<=1.4,"separate unlike speed regimes")
    nominal=float(np.median(f))
    low=float(min(f-u));high=float(max(f+u))
    require(low>0,"uncertainty includes zero, cannot identify friction")
    # Conservative observed-trial envelope. No independence assumption for
    # repeated camera frames and no claim of a statistical confidence level.
    estimate=dict(mass_kg=mass,mass_error_kg=dm,gravity_m_s2=G,
        speeds_m_s=[float(v.min()),float(v.max())],net_n=nominal,
        net_envelope_n=[low,high],mu_k=nominal/(G*mass),
        mu_envelope=[low/((mass+dm)*G),high/((mass-dm)*G)])
    report=dict(schema=1,source=source,surface_id=cfg["surface_id"],piece_id=cfg["piece_id"],
                manifest_sha256=digest(path),cal_sha256=cal_hash,lens_sha256=digest(lens_path),
                fixture=cal["profile"]["fixture"],profile=cal["profile"]["adc"],lag_ms=lag,
                pairs=paired,independent_pairs=len(paired),calibration_error_n=cal_error)
    if synthetic:
        report.update(synthetic_check_only=estimate,warning="Synthetic test only. No deployment parameters.")
    else:
        report.update(measured=estimate)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--synthetic",action="store_true",help="isolated test report, no simulator export")
    args=parser.parse_args()
    result=run_manifest(args.manifest,synthetic=args.synthetic)
    write(args.out,result)
    print(result["source"],result["independent_pairs"],"pairs")
