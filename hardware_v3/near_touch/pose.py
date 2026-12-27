"""Recover the slide centre from an independent ID6 logger. Offline labels only."""
from pathlib import Path
import sys,math,json,csv,argparse
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parents[1]))
import cv2
cv2.setNumThreads(1)
from hardware_v3.stop.overhead import extract
from hardware_v3.stop.log import stamp,check
from hardware_v3.stop.sync import ClockMap
from hardware_v3.field.session import read,write

COLUMNS=("sample_ns","ready_ns","x_mm","y_mm","yaw_cw_deg","uncertainty_ms","run_id","source")

def convert(session,log,lens,settings):
    check(session["fixture"]=="sliding" and session["schema"]==1 and session["complete"] is True,
          "complete hand slide session required")
    check(session["source"] in ("synthetic","pi") and session["source"]==settings["source"],"source mismatch")
    check(session["run_id"] and session["run_id"]==settings["run_id"] and
          session["setup"]==settings["setup"] and bool(session["setup"]),"run or setup mismatch")
    start,end=stamp(session["start_ns"]),stamp(session["end_ns"])
    check(start<end,"empty trial")
    check(session["frames"] and any(start<=stamp(e["sensor_ns"])<=end for e in session["frames"]),
          "no D54 exposure in trial")
    check(settings.get("optics",{}).get("max_exposure_us") is not None,
          "fill measured overhead exposure bound")
    tag=settings["id6"]
    xf,yr=tag["offset_forward_right_mm"]
    check(-6<xf<14 and -173<yr<-149 and 3<tag["height_mm"]<10 and 48<=tag["black_mm"]<=52 and
          abs(tag["yaw_offset_deg"])<10,"measure ID6 at (4,161,6), 50 mm, +X forward")
    check(not any("4" in e["corners"] for e in log["events"]),"remove other vehicle marker ID4")
    ref=extract(log,lens,dict(optics=settings["optics"],own=tag,dummy=tag))
    sync=settings["sync"]
    if sync["mode"]=="optical":
        for name in ("overhead_levels","onboard_levels"):
            pair=sync[name]
            check(len(pair)==2 and all(type(v) in (int,float) and math.isfinite(v) for v in pair)
                  and 0<=pair[0]<pair[1]<=255,"fill measured dark and bright levels")
        for name in ("onboard_readout_bound_ms","rate_error_ppm"):
            check(type(sync[name]) in (float,int) and math.isfinite(sync[name]) and sync[name]>0,
                  "missing measured clock calibration: "+name)
        check(session["camera"]["light_roi"] and all(e.get("level") is not None for e in session["frames"])
              and len(ref["light"])==len(log["events"]),"both light regions required")
        check(float(session["camera"]["readout_bound_ms"])==float(sync["onboard_readout_bound_ms"]),
              "D54 row readout bound mismatch")
    mapper=ClockMap(session,ref,session["frames"],sync)
    if mapper.bounds:
        low,high=(mapper.map(t) for t in mapper.bounds)
        check(low[0]+low[1]<=start and high[0]-high[1]>=end,"active interval outside synchronization")
    rows=[]
    usable=0
    last=-1
    for item,event in zip(ref["events"],log["events"]):
        first=stamp(item["sensor_ns"])
        duration=round(item["exposure_us"]*1000)
        check(first>last and first+duration<=stamp(event["processed_ns"]),"overhead timestamp order")
        last=first
        mid=first+duration//2
        ready=event["processed_ns"]
        if mapper.bounds and not mapper.bounds[0]<=mid<=ready<=mapper.bounds[1]:continue
        t,unc=mapper.map(mid)
        if not start<=t<=end:continue
        usable+=1
        if item["dummy"] is None:continue
        x,y,a=item["dummy"]
        rt,ru=mapper.map(ready)
        check(rt+ru>=t and all(math.isfinite(v) for v in (x,y,a)),"invalid pose")
        rows.append(dict(sample_ns=t,ready_ns=rt+ru,x_mm=x,y_mm=y,yaw_cw_deg=a,
                         uncertainty_ms=(unc+(duration+1)//2)/1e6,
                         run_id=session["run_id"],source=session["source"]))
    check(len(rows)>=2,"missing ID6 or insufficient anchor visibility")
    gaps=[rows[0]["sample_ns"]-start,end-rows[-1]["sample_ns"]]
    gaps.extend(b["sample_ns"]-a["sample_ns"] for a,b in zip(rows,rows[1:]))
    info=dict(offline_only=True,run_id=session["run_id"],setup=session["setup"],source=session["source"],
         id6=tag,clock=mapper.report,reference=ref["summary"],poses=len(rows),
         unavailable_frames=usable-len(rows),max_gap_including_endpoints_ms=max(gaps)/1e6,
         max_uncertainty_ms=max(p["uncertainty_ms"] for p in rows),
         x_range_mm=[fn(p["x_mm"] for p in rows) for fn in (min,max)],
         y_range_mm=[fn(p["y_mm"] for p in rows) for fn in (min,max)],
         readiness="Upper bound on raw corner availability, not offline processing time. Never controller input.")
    return rows,info

def save(path,rows,meta):
    side=path.with_suffix(".meta.json")
    check(path.suffix.lower()==".csv" and not side.exists() and not path.exists(),"new CSV path required")
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=COLUMNS)
        w.writeheader();w.writerows(rows)
    write(side,meta)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("session","overhead","lens","settings","out"):p.add_argument("--"+name,required=True,type=Path)
    args=p.parse_args()
    rows,report=convert(*(read(path) for path in (args.session,args.overhead,args.lens,args.settings)))
    save(args.out,rows,report)
    print(json.dumps(report,indent=2))
