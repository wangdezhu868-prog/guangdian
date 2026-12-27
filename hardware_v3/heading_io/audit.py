"""Validation on unseen capture runs. Causal estimates first, reference comparison second."""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_trapezoid
from hardware_v3.stop.log import check
from . import ingest
from .fit import zero,bounds,wrap,calibrate
from .fuse import Heading
from .geometry import radial


def interpolate(times,values,x,max_gap):
    """Use only adjacent reference pairs inside a covered interval."""
    index=np.searchsorted(times,x)
    j=index.clip(1,len(times)-1)
    valid=(x>=times[0])&(x<=times[-1])&((times[j]-times[j-1]<=max_gap)|
                (x==times[j])|(x==times[j-1]))
    output=np.interp(x-times[0],times-times[0],values)
    output[~valid]=np.nan
    return output


def quality(values):
    values=np.asarray(values,float)
    v=values[np.isfinite(values)]
    if not len(v):return dict(n=0)
    return dict(n=len(v),median=float(np.median(v)),abs_p95=float(np.percentile(abs(v),95)),
                abs_max=float(np.max(abs(v))),rms=float(np.sqrt(np.mean(v*v))),last=float(v[-1]))


def estimate(data,model):
    check(data.config["role"]=="validation" and data.meta["run_id"]!=model["run_id"],"separate validation run")
    check(model["schema"]==1 and model["profile"]==data.profile and model["orientation"]=="yaw_cw_deg",
          "calibrated setup mismatch")
    check(0<=model["effective_lag_ms"]<150 and .8<=model["scale"]<=1.2,"invalid scale or delay")
    q=zero(data)
    timing=bounds(data)
    delay=int(round(model["effective_lag_ms"]*1.e6))
    check(data.ready[0]>=delay,"time underflow")
    sample=data.ready-delay
    # No reference labels participate in this estimator. The first heading is a measured setup input.
    start=q["end_index"]
    v=(data.rate-q["bias_cw_dps"])*model["scale"]
    epoch=sample[start]
    t=(sample-epoch)*1.e-9
    seed=float(data.config["seed_yaw_cw_deg"])
    kf=Heading(t[start],v[start],seed,q["mad_dps"])
    estimate_g=seed
    rows=[]
    ix=0
    stopped=None
    # Convert clocks relative to the start to maintain precision even on a long boot.
    for i in range(start,len(t)):
        now=(data.ready[i]-epoch)*1.e-9
        if i!=start:
            dt=t[i]-t[i-1]
            if dt*1.e3>timing["max_allowed_gap_ms"]:
                stopped=int(data.ready[i])
                break
            kf.step(t[i],v[i])
            estimate_g+=dt*(v[i]+v[i-1])*.5
        while ix<len(data.fixes) and data.fixes[ix][1]<=data.ready[i]:
            f,ready,yaw,sigma=data.fixes[ix]
            if f>sample[i]:break
            kf.correct((f-epoch)*1.e-9,(ready-epoch)*1.e-9,yaw,sigma,now)
            ix+=1
        rows.append(dict(sample_est_ns=int(sample[i]),ready_ns=int(data.ready[i]),
                    gyro_cw_dps=float(v[i]),gyro_yaw_cw_deg=float(wrap(estimate_g)),
                    fused_yaw_cw_deg=float(wrap(kf.yaw)),bias_est_cw_dps=float(kf.states[-1][1,0]),
                    unanchored_ms=float((now-max(kf.last_fix,0.))*1000.),
                    posterior_sigma_deg=float(np.sqrt(max(kf.cov[-1][0,0],0.))),
                    accepted_fixes=int(kf.counts["accepted"])))
    check(len(rows)>=20,"too few usable samples after quiet interval")
    return rows,dict(zero=q,timing=timing,latency_model_ms=delay/1e6,fix_events=dict(kf.counts),
        pending_fixes=len(data.fixes)-ix,invalid_from_ready_ns=stopped,unused_after_gap=len(t)-start-len(rows))


def evaluate(data,model):
    rows,diagnostic=estimate(data,model)
    t=np.array([v["sample_est_ns"] for v in rows],np.int64)
    ready=np.array([v["ready_ns"] for v in rows],np.int64)
    g=np.array([v["gyro_yaw_cw_deg"] for v in rows])
    f=np.array([v["fused_yaw_cw_deg"] for v in rows])
    r_block=85_000_000
    ts=interpolate(data.truth_t,data.truth,t,r_block)
    tr=interpolate(data.truth_t,data.truth,ready,r_block)
    seed=data.config["seed_yaw_cw_deg"]
    e_gyro=wrap(g-ts)
    e=wrap(f-ts)
    e_now=wrap(f-tr)
    good=np.isfinite(e)
    check(int(good.sum())>=20,"insufficient independent reference")
    # No assumption that a missing final reference means no drift.
    elapsed=(t-t[0])/1e9
    qerr=quality(e)
    ratio=float(np.mean(good))
    reject=[]
    if ratio<.95 or not (good[0] and good[-1]):reject.append("reference_coverage")
    if diagnostic["invalid_from_ready_ns"] is not None:reject.append("broken_gyro_continuity")
    if abs(wrap(seed-ts[0]))>data.config["reference_yaw_error_deg"]+.2:reject.append("initial_heading")
    ref_rate=np.diff(data.truth)/np.diff(data.truth_t)*1.e9
    max_rate=float(np.max(abs(ref_rate)))
    # This margin is an audit aid. Observed peak speed does not bound unobserved motion.
    ref_hint=data.config["reference_yaw_error_deg"]+max_rate*data.uncertainty_ms*.001
    delta=wrap(ts-seed)
    max_unanchored=max(x["unanchored_ms"] for x in rows)
    report=dict(schema=1,source=data.meta["source"],run_id=data.meta["run_id"],setup=data.profile,
        face=data.config["face"],independent_run=model["run_id"],sample_count=len(t),span_s=float(elapsed[-1]),
        diagnostics=diagnostic,source_diagnostics=data.diagnostic,reference_coverage=ratio,
        truth_clock_bound_ms=data.uncertainty_ms,configured_reference_error_deg=data.config["reference_yaw_error_deg"],
        observed_rate_timing_plus_reference_hint_deg=ref_hint,
        longest_since_anchor_ms=max_unanchored,absolute_updates_accepted=rows[-1]["accepted_fixes"],
        physical_departure_from_seed_deg=quality(delta),frozen_seed_error_deg=quality(-delta),
        zero_corrected_gyro_error_deg=quality(e_gyro),fused_error_at_estimated_sample_deg=qerr,
        fused_error_when_read_deg=quality(e_now),change_during_lag_deg=quality(wrap(tr-ts)),
        displacement_at_1m_mm=quality(radial(1000.,e)),
        projected_endpoint_error_mm=quality(radial(147.*math.sqrt(2.),e)),
        path_cross_if_constant_heading_420mm=quality(420.*np.sin(np.deg2rad(delta))),
        data_quality_reject=reject,auto_drive=False)
    if good[0] and good[-1]:
        report["net_error_drift_deg"]=float(wrap(e[-1]-e[0]))
    if len(data.wheel_t)>1:
        w=data.wheel
        wt=data.wheel_t
        gaps=np.diff(wt)
        wr=interpolate(wt,w,ready,110_000_000)
        rate=np.array([v["gyro_cw_dps"] for v in rows])
        discrepancy=quality(wr-rate)
        rep=dict(angular_rate_difference_at_receive_dps=discrepancy,
                 note="wheel clock is receive time; disagreement can include latency, slip and wheel lift")
        if np.max(gaps)<=110_000_000 and wt[0]<=ready[0]<=wt[-1]:
            integ=cumulative_trapezoid(w,(wt-wt[0])*1.e-9,initial=0.)
            y=interpolate(wt,integ,ready,110_000_000)
            rep["wheel_only_error_deg"]=quality(wrap(seed+y-y[0]-tr))
        else:rep["wheel_only_invalid"]="gap_or_unbracketed"
        report["wheel_diagnostic"]=rep
    for i,row in enumerate(rows):
        for key,x in (("ref_sample_cw_deg",ts),("ref_ready_cw_deg",tr),("sample_error_deg",e),
                      ("ready_error_deg",e_now)):
            row[key]=float(wrap(x[i])) if np.isfinite(x[i]) else ""
    return report,rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("operation",choices=("fit","check"))
    ap.add_argument("config",type=Path)
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--out",type=Path)
    a=ap.parse_args()
    data=ingest.load(a.config)
    if a.operation=="fit":
        model=calibrate(data)
        ingest.write(a.model,model)
        print("scale",model["scale"],"lag_ms",model["effective_lag_ms"])
    else:
        if a.out is None:ap.error("check needs a new --out folder")
        model=ingest.read(a.model)
        result,rows=evaluate(data,model)
        a.out.mkdir(exist_ok=False,parents=True)
        ingest.write(a.out/"report.json",result)
        ingest.table(a.out/"trace.csv",rows)
        print("gyro",result["zero_corrected_gyro_error_deg"],"fused",result["fused_error_at_estimated_sample_deg"])
        if result["data_quality_reject"]:raise SystemExit(2)


if __name__=="__main__":main()
