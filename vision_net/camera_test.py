"""Test the complete calibrated camera interface on the independent perspective renderer."""
from pathlib import Path
import argparse
from time import perf_counter
from collections import Counter
from math import hypot
import json
import sys

import cv2
import numpy as np

from infer import load_detector, Calibration, VALUES, apply_match_rules
from data import ROOT, make_bank
sys.path.insert(0,str(ROOT.parent/"vision"))
from demo import camera_geometry, make_scene


def compare(pieces,truth):
    candidates=sorted((hypot(p["x"]-q["x"],p["y"]-q["y"]),i,j)
                      for i,p in enumerate(pieces) for j,q in enumerate(truth))
    used=set(); matched=set(); errors=[]
    stats=Counter(truth=len(truth),detections=len(pieces),true_kings=sum(p["kind"]=="king" for p in truth))
    for d,i,j in candidates:
        if d>20: break
        if i in used or j in matched: continue
        p,q=pieces[i],truth[j]; errors.append(d)
        used.add(i); matched.add(j)
        team=p["team"]==q["team"]
        exact=team and p["kind"]==q["kind"]
        stats.update(matched=1,correct_team=int(team),correct_kind=int(exact),
                     correct_value_and_team=int(team and VALUES.get(p["kind"])==VALUES[q["kind"]]),
                     abstained=int(p["kind"]=="unknown"),wrong_kind=int(not exact and p["kind"]!="unknown"),
                     correct_kings=int(exact and q["kind"]=="king"),
                     wrongly_called_king=int(not exact and p["kind"]=="king"),
                     inventory_abstained=int(p["reject_reason"]=="inventory_limit"))
    stats["wrongly_called_king"]+=sum(p["kind"]=="king" for i,p in enumerate(pieces) if i not in used)
    stats["extra_centers"]=len(pieces)-len(used)
    stats["missed_centers"]=len(truth)-len(matched)
    stats["missed_or_unconfirmed_kings"]=stats["true_kings"]-stats["correct_kings"]
    return stats,errors


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device",choices=("auto","cpu","cuda"),default="cpu")
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    cv2.setNumThreads(1)
    det=load_detector(device=args.device)
    bank=make_bank(["C:/Windows/Fonts/simfang.ttf"])
    def face(team,kind,rng):
        choices=bank[f"{team}_{kind}"]
        return choices[rng.integers(len(choices))]
    settings={"raw":(False,False),"physical_only":(False,True),"inventory_only":(True,False),"deployed":(True,True)}
    totals={n:Counter() for n in settings}; errs=[]; times=[]
    calibration=Calibration(camera_geometry())
    for seed in range(77000,77012):
        img,truth=make_scene(seed,face)
        start=perf_counter()
        packet=det.detect(img,calibration,inventory=False,physical_nms=False)
        deployed=apply_match_rules(packet)
        times.append((perf_counter()-start)*1000)
        for name,(inventory,physical) in settings.items():
            filtered=deployed if name=="deployed" else apply_match_rules(packet,inventory=inventory,physical_nms=physical)
            counts,errors=compare(filtered["pieces"],truth)
            totals[name].update(counts)
            if name=="deployed": errs.extend(errors)
    result=dict(frames=12,seed_start=77000,device=det.device,runtime=det.runtime,counts=totals,p95_error_mm=round(float(np.percentile(errs,95)),2),
                p50_full_frame_ms=round(float(np.median(times)),2))
    output=args.output or ROOT/("camera_cuda.json" if det.device.startswith("cuda") else "camera_report.json")
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)
