"""Offline force calibration and time-aligned contact evidence, never a drive command."""
from __future__ import annotations
import argparse
from pathlib import Path
from collections import Counter
from hashlib import sha256
import numpy as np

from .capture import CAL_STEPS,power_gate
from hardware_v3.field.session import CLOCK,read,write,quant

WINDOW=350_000_000
MAX_POLL=5_000_000
MAX_GAP=26_000_000
MAX_FRAME_GAP=85_000_000


def require(ok,why):
    if not ok: raise ValueError(why)


def profile(raw):
    keys=("schema","source","clock","mode","fixture","span_n","adc")
    p={k:raw[k] for k in keys}
    require(raw["schema"]==1 and raw["clock"]==CLOCK and raw["source"] in ("synthetic","pi"),
            "clock or provenance")
    require(raw["mode"] in ("fixed_stop","hand_sled") and raw["fixture"],"unknown fixture")
    power_gate(raw["excitation_v"])
    require(.2<=raw["span_n"]<=4.,"test span")
    a=raw["adc"]
    require((a["sps"],a["gain"],a["channel"],a["address"],a["ldo_target_v"])==(80,128,1,42,3.3),
            "ADC profile")
    return p


def unpack(rows):
    require(len(rows)>=2,"not enough samples")
    times=[]; codes=[]; window=[]; latency=[]
    last=-1
    for low,high,ready,value in rows:
        require(all(type(v) is int for v in (high,ready,value)) and
                (low is None or (type(low) is int and last<=low<=high)) and
                0<=high<=ready and last<high,"nonmonotonic sample or mixed clock")
        require(-(1<<23)<value<(1<<23)-1,"signed 24 bit range or saturation")
        last=ready
        times.append(high)
        codes.append(value)
        window.append(float("inf") if low is None else high-low)
        latency.append(ready-high)
    t=np.array(times,np.int64)
    w=np.array(window)
    lat=np.array(latency)
    gaps=np.diff(t)
    audit=dict(samples=len(t),observed_sps=round((len(t)-1)*1.e9/(t[-1]-t[0]),3),
               interval_ms=quant(gaps/1e6),read_ms=quant(lat/1e6),
               ready_bracket_ms=quant(w[np.isfinite(w)]/1e6),
               unbracketed=int((~np.isfinite(w)).sum()),
               estimated_missing_periods=int(np.maximum(np.floor(gaps/12_500_000+.5)-1,0).sum()))
    return t,np.asarray(codes,float),(w<=MAX_POLL)&(lat<=MAX_POLL),audit


def stable(rows):
    t,values,usable,audit=unpack(rows)
    require(len(t)>=65 and t[-1]-t[0]>=1e9 and usable.mean()>=.9 and
            65<=audit["observed_sps"]<=95,"unstable calibration timing")
    q=np.percentile(values,[5,50,95])
    return float(q[1]),float(q[2]-q[0])


def fit(stages):
    p=profile(stages)
    samples=stages["stages"]
    span=p["span_n"]
    require(len(samples)==len(CAL_STEPS),"missing calibration stages")
    x=[]; y=[]; scatter=[]
    for stage,(usage,ratio) in zip(samples,CAL_STEPS):
        require(stage["usage"]==usage and abs(stage["force_n"]-ratio*span)<1e-6,"load sequence mismatch")
        median,width=stable(stage["rows"])
        x.append(float(stage["force_n"]))
        y.append(median)
        scatter.append(width)
    x=np.asarray(x)
    y=np.asarray(y)
    slope,zero=np.polyfit(x[:5],y[:5],deg=1)
    require(abs(slope)*span>100 and (np.diff(y[:5])*slope>0).all(),"no monotone force response")
    residual=(y-zero)/slope-x
    scatter=np.asarray(scatter)/abs(slope)
    require(scatter.max()<=.015*span,"calibration motion or noise")
    require(abs(residual[:5]).max()<=.02*span,"fit nonlinearity")
    require(abs(residual[5:]).max()<=.025*span,"descending hysteresis or zero shift")
    return dict(profile=p,excitation_v=stages["excitation_v"],counts_per_n=float(slope),
                tray_intercept_counts=float(zero),reference_n=x.tolist(),median_counts=y.tolist(),
                spread_90_n=scatter.tolist(),errors_n=residual.tolist(),
                heldout_max_abs_n=float(abs(residual[5:]).max()))


def evaluate(run,cal,frames=None,lag_ms=0.):
    p=profile(run)
    require(p==cal["profile"] and abs(cal["excitation_v"]-run["excitation_v"])<=.05,
            "calibration, ADC or excitation mismatch")
    require(run["stop_clear"] is True,"possible hard stop bypass")
    require(0<=lag_ms<=150,"ADC delay compensation must be independently measured")
    span=p["span_n"]
    slope=float(cal["counts_per_n"])
    require(np.isfinite(slope) and abs(slope)*span>100,"invalid calibration")
    empty,w0=stable(run["empty"])
    final,w1=stable(run["final"])
    drift=(final-empty)/slope
    require(max(w0,w1)/abs(slope)<.015*span and abs(drift)<.02*span,"unloaded zero drift")
    require(run["empty"][-1][2]<run["rows"][0][1] and
            run["rows"][-1][2]<run["final"][0][1],"tare timestamps")
    t,raw,valid,timing=unpack(run["rows"])
    f=(raw-empty)/slope
    require(np.max(np.abs(f))<=span,"outside calibrated range")
    require(np.min(f)>=-.03*span,"negative loading or force polarity")
    t=t-round(lag_ms*1e6)
    # Operational detection floor, not a metrology uncertainty.
    floor=max(.03,2*abs(drift),2*max(w0,w1)/abs(slope),
              2*cal["heldout_max_abs_n"],max(cal["spread_90_n"]))
    require(floor<span/5,"insufficient usable dynamic range")
    if frames is None:
        require(p["mode"]=="fixed_stop","motion evidence required for sled")
        frames=[(int(ts),None) for ts in t[::4]]
    else:
        require(len(frames)>0 and all(a[0]<b[0] for a,b in zip(frames,frames[1:])),"bad camera times")
        require(t[0]<=frames[-1][0] and t[-1]>=frames[0][0],"no temporal overlap")
    stream=[]; history=[]; skew=[]
    for frame_time,xy in frames:
        if xy is not None:
            require(np.shape(xy)==(2,) and np.isfinite(xy).all(),"motion coordinates")
        history.append((frame_time,xy))
        history=[v for v in history if frame_time-v[0]<=WINDOW]
        last=int(np.searchsorted(t,frame_time,side="right"))-1
        first=int(np.searchsorted(t,frame_time-WINDOW))
        sample=dict(time_ns=int(frame_time),state="unknown",reason="timing",xy_mm=xy)
        stream.append(sample)
        if last<=first or frame_time-t[last]>MAX_GAP or t[last]-t[first]<300_000_000: continue
        use=slice(first,last+1)
        if not valid[use].all() or np.max(np.diff(t[use]))>MAX_GAP: continue
        skew.append((frame_time-t[last])/1e6)
        low,median,high=np.percentile(f[use],[10,50,90])
        sample.update(force_n=float(median),force_p10_n=float(low),force_p90_n=float(high),
                      last_sample_age_ms=float(skew[-1]),reason="transition")
        if np.max(np.abs(f[use]))<=floor:
            sample.update(state="no_load",reason="below_detection_floor")
            continue
        if low<=floor*1.5: continue
        sample.update(state="contact_only",reason="fixed_stop" if p["mode"]=="fixed_stop" else "no_motion_proof")
        if p["mode"]=="fixed_stop": continue
        if (len(history)<6 or frame_time-history[0][0]<290_000_000 or
                any(v is None for _,v in history) or
                max(np.diff([s for s,_ in history]))>MAX_FRAME_GAP):
            continue
        x,y=np.asarray([v for _,v in history]).T
        dx=float(x[-1]-x[0])
        sample["advance_mm"]=dx
        if dx>=8. and np.min(np.diff(x))>=-2. and np.ptp(y)<=10.:
            sample.update(state="pushing",reason="sustained_load_and_forward_motion")
        elif np.ptp(x)<=2.5 and np.ptp(y)<=2.5:
            sample.update(state="blocked_candidate",reason="sustained_load_without_progress")
    return dict(source=p["source"],mode=p["mode"],fixture=p["fixture"],timing=timing,
           zero_drift_n=drift,zero_counts=empty,force_floor_n=floor,peak_sample_n=float(f.max()),
           assumed_adc_lag_ms=lag_ms,match_age_ms=quant(skew),windows=dict(Counter(v["state"] for v in stream)),
           frames=stream)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["fit","score"])
    cli.add_argument("folder",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--cal",type=Path)
    cli.add_argument("--lens-model",type=Path)
    cli.add_argument("--lag-ms",type=float,default=0.)
    args=cli.parse_args()
    if args.action=="fit":
        src=args.folder/"stages.json"
        result=fit(read(src))
        print("descending max abs N",result["heldout_max_abs_n"])
    else:
        if args.cal is None: cli.error("--cal required")
        src=args.folder/"run.json"
        run=read(src)
        if run["source"]=="pi" and run.get("cal_sha256")!=sha256(args.cal.read_bytes()).hexdigest():
            raise ValueError("use the exact calibration file from acquisition")
        frames=None
        if run["camera_sha256"] is not None:
            if not args.lens_model: cli.error("--lens-model required for camera runs")
            from .motion import observations
            frames=observations(args.folder/"camera",run,read(args.lens_model))
        result=evaluate(run,read(args.cal),frames,args.lag_ms)
        result["cal_sha256"]=sha256(args.cal.read_bytes()).hexdigest()
        if args.lens_model: result["lens_sha256"]=sha256(args.lens_model.read_bytes()).hexdigest()
        print("window counts",result["windows"])
    result["source_sha256"]=sha256(src.read_bytes()).hexdigest()
    write(args.out,result)


if __name__=="__main__":
    main()
