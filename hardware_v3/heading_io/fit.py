"""Fit effective host-read lag and gyro scale on a dedicated rotating calibration run."""
from __future__ import annotations
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
from hardware_v3.stop.log import check
from .ingest import SENSOR


def wrap(a):return (a+180.)%360.-180.


def bounds(data):
    period=1000/(104 if data.profile["imu"]==SENSOR else 20)
    gaps=np.diff(data.ready)/1e6
    med=float(np.median(gaps))
    check(period*.7<med<period*1.35,"IMU rate inconsistent with configured device")
    return dict(median_ms=med,max_ms=float(gaps.max()),p95_ms=float(np.percentile(gaps,95)),
                above_1p5_period=int((gaps>period*1.5).sum()),
                max_allowed_gap_ms=period*2.6,nominal_period_ms=period)


def zero(data):
    t=(data.ready-data.ready[0])/1e9
    mask=t<=data.config["quiet_s"]
    g=data.rate[mask]
    check(len(g)>=25 and t[mask][-1]>=data.config["quiet_s"]-.08,"short static prefix")
    z=float(np.median(g))
    mad=float(np.median(abs(g-z))*1.4826)
    # Median is only a fresh per-run static estimate, not the protected test trajectory.
    check(abs(z)<8 and np.max(abs(g-z))<1. and mad<.3 and np.ptp(g)<1.5,"unsafe zero reference")
    check(np.max(np.diff(t[mask]))<=bounds(data)["max_allowed_gap_ms"]*.001,"gap in zeroing")
    return dict(bias_cw_dps=z,mad_dps=mad,n=len(g),end_index=len(g)-1)


def calibrate(data):
    check(data.config["role"]=="calibration","fit requires a calibration run")
    diag=bounds(data)
    check(diag["max_ms"]<=diag["max_allowed_gap_ms"],"gap during calibration")
    quiet=zero(data)
    t=(data.ready-data.ready[0])*1.e-9
    ref_t=(data.truth_t-data.ready[0])*1.e-9
    check(np.diff(ref_t).max()<=.085,"reference hole in calibration")
    yaw=data.truth
    start=data.config["quiet_s"]
    stationary=(ref_t>=0.)&(ref_t<=start-.2)
    check(stationary.sum()>=12 and np.ptp(yaw[stationary])<=max(.4,3*data.config["reference_yaw_error_deg"]),
          "reference moved during zeroing")
    r=data.rate-quiet["bias_cw_dps"]
    check(max(r)>8 and min(r)<-8 and np.ptp(yaw)>8,"rotate in both directions for time calibration")
    # Evaluate integrated yaw differences over rolling windows, avoiding derivative noise.
    integrated=cumulative_trapezoid(r,t,initial=0.)
    a=np.arange(max(start+.1,ref_t[0]),min(t[-1]-.16,ref_t[-1])-.3,.04)
    check(len(a)>=160,"need at least 7 seconds of overlapping motion")
    target=np.interp(a+.30,ref_t,yaw)-np.interp(a,ref_t,yaw)
    def solve(indices):
        x=a[indices]
        y=target[indices]
        check(np.ptp(y)>3 and np.std(y)>1,"insufficient angular excitation in either half")
        def residual(par):
            d=par[1]*.001
            return par[0]*(np.interp(x+.30+d,t,integrated)-np.interp(x+d,t,integrated))-y
        opt=least_squares(residual,[1.,18.],bounds=([.8,0.],[1.2,150.]),loss="soft_l1",
                           x_scale=[.02,15.],f_scale=.10)
        check(opt.success and .805<opt.x[0]<1.195 and opt.x[1]<149.5,"sensor sign, scale or timing")
        scale,lag=map(float,opt.x)
        check(np.linalg.norm(opt.jac[:,1])/np.sqrt(len(x))>.004,"lag unidentifiable")
        return dict(scale=scale,lag_ms=lag,p95_delta_deg=float(np.percentile(abs(opt.fun),95)),
                    windows=len(x))
    both=solve(slice(None))
    i=len(a)//2
    split=[solve(slice(None,i)),solve(slice(i,None))]
    spread=max(abs(u["lag_ms"]-both["lag_ms"]) for u in split)
    check(spread<=14 and max(abs(u["scale"]-both["scale"]) for u in split)<.04,
          "inconsistent fit halves")
    check(both["p95_delta_deg"]<max(.4,2*data.config["reference_yaw_error_deg"]),
          "calibration residual too high")
    return dict(schema=1,run_id=data.meta["run_id"],profile=data.profile,quiet=quiet,period=diag,
                effective_lag_ms=both["lag_ms"],scale=both["scale"],halves=split,orientation="yaw_cw_deg",
                reference_sync_bound_ms=data.uncertainty_ms,half_difference_max_ms=spread,
                residual_p95_deg=both["p95_delta_deg"],windows=len(a),observed=data.diagnostic)
