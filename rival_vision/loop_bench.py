"""Rotate execution order on the same recorded-format synthetic input. No device I/O."""
import argparse
import json
import platform
from pathlib import Path
import statistics

import cv2
import onnxruntime
from .closed_loop import demo, models, ZERO

MODES = (("both",False,0),("alternate",True,0),("shift",True,30))


def measure(phase_sweep=False):
    cv2.setNumThreads(1)
    runs=[]
    variants = (MODES[1], MODES[2], ("shift50",True,50)) if phase_sweep else MODES
    with models() as root:
        for k in range(3):
            for name,alternate,phase in variants[k:]+variants[:k]:
                for r in demo(root,None,alternate=alternate,phase_ms=phase):
                    if (r["source"]!="synthetic" or r["sent_frames"] or
                            r["rows"][-1]["preview_frame_hex"]!=ZERO.hex()):
                        raise ValueError("expected isolated preview and terminal stop")
                    for job in r["jobs"]:
                        if job["published_ns"] is not None and job["published_ns"]<job["ready_ns"]:
                            raise AssertionError("future information")
                    fresh=sum(row["camera_ns"] is not None for row in r["rows"][:-1])
                    runs.append(dict(trial=k,mode=name,phase="gold" if r["golden"] else "regular",
                        saved=r["pairs"],processed=r["processed"],fresh=fresh,fixes=r["fixes"],
                        exposure_p95_ms=r["fresh_exposure_to_preview_ms"]["p95"],
                        image_p95_ms=r["local_image_through_tracker_ms"]["p95"],
                        preview_ok=r["preview_gates"].get("ok",0),stops=r["policy_stops"],
                        source_hash=r["session_sha256"]))
                print(k,name,flush=True)
    if len({r["source_hash"] for r in runs})!=1:
        raise ValueError("different input logs")
    stats=[]
    for mode,_,_ in variants:
        for phase in ("regular","gold"):
            sample=[r for r in runs if r["mode"]==mode and r["phase"]==phase]
            row=dict(mode=mode,phase=phase)
            for key in ("image_p95_ms","exposure_p95_ms","fresh","preview_ok","fixes"):
                v=[r[key] for r in sample]
                row[key]=[min(v),statistics.median(v),max(v)]
            stats.append(row)
    return dict(cpu=platform.processor(),ort=onnxruntime.__version__,opencv=cv2.__version__,
                scope="synthetic 14 pairs, measured host delay, no actuation",
                order=["min","median","max"],stats=stats,runs=runs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--phase-sweep",action="store_true")
    args=p.parse_args()
    if args.out.exists():
        p.error("choose a new path")
    data=measure(args.phase_sweep)
    with args.out.open("x",encoding="utf8") as fp:
        json.dump(data,fp,indent=2,allow_nan=False)
        fp.write("\n")
    for r in data["stats"]:
        print(r)
