"""Read the measured, held orientation from the heading_jig faces.csv. Never feed the filter."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from hardware_v3.stop.log import check,CLOCK,stamp
from . import ingest
from .audit import estimate
from .fit import wrap


def compare(data,model,faces,manual_ns=None):
    rows,diag=estimate(data,model)
    check(diag["invalid_from_ready_ns"] is None,"broken IMU trace")
    same=[r for r in faces if r["run_id"]==data.meta["run_id"]]
    check(len(same)==1,"one independent run ID for each static reading")
    face=same[0]
    source="measured" if data.meta["source"]=="pi" else "synthetic"
    check(face["source"]==source and face["face"]==data.config["face"] and
          face["case_id"].startswith(face["face"]+"-"),"jig source or face mismatch")
    target=ingest.finite(face["base_yaw_cw_deg"])-ingest.finite(face["yaw_ccw_deg"])
    check(abs(wrap(target-ingest.finite(face["yaw_cw_deg"])))<1.e-5,"wrong jig yaw sign")
    bound=ingest.finite(face["uncertainty_deg"])
    check(0<=bound<=5,"bad measurement bound")
    if face["clock"]=="manual":
        check(manual_ns is not None and face["sample_ns"]==face["ready_ns"]=="",
              "manual gauge needs an explicitly matched static sample, no fabricated clock")
        moment=stamp(manual_ns)
    else:
        check(face["clock"]==CLOCK and manual_ns is None,"clock mismatch")
        moment=stamp(int(face["sample_ns"]))
        check(moment<=stamp(int(face["ready_ns"])),"gauge timestamp order")
    keep=[r for r in rows if moment-800000000<=r["ready_ns"]<=moment]
    check(keep and moment-keep[0]["ready_ns"]>=700000000 and moment-keep[-1]["ready_ns"]<75000000,
          "insufficient hold before gauge sample")
    rate=np.array([r["gyro_cw_dps"] for r in keep])
    check(max(abs(rate))<.55 and abs(np.mean(rate))<.25,"not a stationary hold")
    e=wrap(np.array([r["fused_yaw_cw_deg"] for r in keep])-target)
    check(np.ptp(e)<.4,"unstable pose")
    return dict(run_id=data.meta["run_id"],source=source,case_id=face["case_id"],clock=face["clock"],
                target_yaw_cw_deg=target,jig_uncertainty_deg=bound,samples=len(keep),
                median_residual_deg=float(np.median(e)),max_abs_residual_deg=float(max(abs(e))),
                worst_with_jig_deg=float(max(abs(e)))+bound,filter_diagnostics=diag)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("config","model","faces","out"):p.add_argument(name,type=Path)
    p.add_argument("--manual-ns",type=int)
    a=p.parse_args()
    result=compare(ingest.load(a.config,jig_only=True),ingest.read(a.model),ingest.load_rows(a.faces),a.manual_ns)
    ingest.write(a.out,result)
    print(result["case_id"],result["median_residual_deg"],result["worst_with_jig_deg"])
