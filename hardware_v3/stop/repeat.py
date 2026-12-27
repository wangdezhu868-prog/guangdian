"""Offline repeat summary by one physical setup, speed and heading cell."""
from __future__ import annotations
import argparse
from pathlib import Path
import math
from hardware_v3.field.session import read,write
from .analysis import describe
from .log import check


def aggregate(reports,*,speed_band,axis_deg,half_angle_deg):
    check(len(reports)>=2,"need at least two complete runs in one setup")
    lo,hi=speed_band
    check(0<lo<hi and math.isfinite(hi) and math.isfinite(axis_deg)
          and 0<half_angle_deg<90.,"supply a speed and direction group")
    first=reports[0]
    check(len({r["run_id"] for r in reports})==len(reports) and
          len({r["sha256"]["body"] for r in reports})==len(reports) and
          len({r["sha256"]["log"] for r in reports})==len(reports),"duplicate trial")
    for r in reports:
        check(r["schema"]==1 and r["motion_authorized"] is False and
            all(r[k]==first[k] for k in ("source","setup_id","profile","mode")) and
            r["sha256"]["lens"]==first["sha256"]["lens"],"incomparable setup")
        b=r["braking"]
        check(b is not None,"only braking trials")
        x,y=b["pre_world_mm_s"]
        a=math.degrees(math.atan2(y,x))
        check(lo<=b["pre_speed_mm_s"]<hi and abs(math.remainder(a-axis_deg,360.))<=half_angle_deg,
             "outside requested speed or direction group")
    clear=[r["clearance"] for r in reports if r["clearance"] is not None]
    stats={}
    for key in ("from_tx","from_decision","from_sensor"):
        results=[r["braking"][key] for r in reports if r["braking"][key] is not None]
        stats[key]={field:describe([r[field] for r in results]) for field in
             ("max_advance_mm","max_abs_lateral_mm","until_settled_s")}
    return dict(schema=1,source=first["source"],setup_id=first["setup_id"],mode=first["mode"],
          motion_authorized=False,observed_only=True,trial_ids=[r["run_id"] for r in reports],
          heading_deg=axis_deg,half_angle_deg=half_angle_deg,speed_band_mm_s=[lo,hi],
          approach_speed_mm_s=describe([r["braking"]["pre_speed_mm_s"] for r in reports]),
          max_clock_error_ms=max(r["reference"]["uncertainty_ms"] for r in reports),
          min_sample_mm=min((c["min_sample_mm"] for c in clear),default=None),
          conditional_margin_min_mm=min(c["conditional_margin_mm"] for c in clear) if
             clear and all(c["conditional_margin_mm"] is not None for c in clear) else None,
          sensor_unavailable_or_stale=sum(r["braking"]["linked_sensor_stale"] is not False for r in reports),
          measured=stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("files",type=Path,nargs="+")
    p.add_argument("--speed-band",type=float,nargs=2,required=True)
    p.add_argument("--axis-deg",type=float,required=True)
    p.add_argument("--half-angle-deg",type=float,required=True)
    p.add_argument("--out",type=Path,required=True)
    opts=vars(p.parse_args())
    files=opts.pop("files")
    out=opts.pop("out")
    write(out,aggregate([read(x) for x in files],**opts))
