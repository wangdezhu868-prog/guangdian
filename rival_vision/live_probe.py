"""Pace the synthetic dual-camera fixture on a local monotonic clock. No devices."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns,sleep

import cv2

from hardware_v3.field import session
from .closed_loop import synthetic,models
from .live_shadow import LiveShadow


def run(folder,root,alternate,phase_ms,*,timed_gold=False,trace_policy=False,trace_route=False,
        trace_plan=False):
    motion,*rig=synthetic(folder)
    cfg=session.load(folder)
    jobs=[(p["ready_ns"],"pose",p["sample_ns"],*p["pose"]) for p in motion["poses"]]
    for e in cfg["events"]:
        profile=cfg["profiles"][e["camera"]]
        img=session.load_image(folder/e["image"],profile["size"])
        jobs.append((e["copied_ns"],"image",e,profile,img))
    jobs.sort(key=lambda x:x[0])
    reports=[]
    for golden in (False,True):
        shadow=LiveShadow(*rig,root,team="red",golden=golden,alternate=alternate,
                          phase_ms=phase_ms,synthetic_clock=perf_counter_ns,timed_gold=timed_gold,
                          trace_policy=trace_policy,trace_route=trace_route,trace_plan=trace_plan)
        with shadow.workers():
            shadow.begin()
            offset=shadow.start-motion["start_ns"]
            for when,kind,*data in jobs:
                while (wait:=when+offset-perf_counter_ns())>0:
                    sleep(wait/1e9)
                if kind=="pose":
                    shadow.pose(data[0]+offset,*data[1:])
                else:
                    e,profile,img=data
                    shift={k:e[k]+offset for k in ("sensor_ns","received_ns","copied_ns")}
                    shadow.image(dict(e,**shift),profile,img)
        report=shadow.finish()
        assert report["rows"][-1]["action"]=="stop" and report["sent_frames"]==0
        for row in report["rows"]:
            if row["observation"]:
                meta=row["observation"]
                assert max(meta["exposure_ns"].values())<=meta["ready_ns"]<=row["tick_ns"]<=row["done_ns"]
        reports.append(report)
    return reports


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--phase-ms",type=float,default=0.)
    p.add_argument("--alternate-chess",action="store_true")
    p.add_argument("--timed-gold",action="store_true")
    p.add_argument("--trace-policy",action="store_true")
    p.add_argument("--trace-route",action="store_true")
    p.add_argument("--trace-plan",action="store_true")
    args=p.parse_args()
    if args.out.exists():
        p.error("choose a new file")
    cv2.setNumThreads(1)
    with TemporaryDirectory() as tmp,models() as root:
        report=run(Path(tmp),root,args.alternate_chess,args.phase_ms,timed_gold=args.timed_gold,
                   trace_policy=args.trace_policy,trace_route=args.trace_route,trace_plan=args.trace_plan)
    session.write(args.out,report)
    for r in report:
        print({k:r[k] for k in ("golden","counters","fresh","fixes","first_use_ms","sent_frames")})
