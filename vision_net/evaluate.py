"""Independent layouts and withheld typeface, plus batch-one latency by piece count."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import argparse
import json
import os
import platform

import cv2
import numpy as np
import onnxruntime as ort

from infer import YoloDetector, read_image
from data import CLASSES, ROOT, SIZE, make_bank, make_scene


def measure(detector, images_dir, labels_dir):
    totals=Counter()
    errors=[]
    thresholds={t:Counter() for t in sorted({detector.identity,.85})}
    values=(10,5,3,3,2,2,1)
    for path in sorted(images_dir.glob("*.jpg")):
        img=read_image(path)
        boxes=detector.boxes(img)
        truth=np.loadtxt(labels_dir/(path.stem+".txt"),ndmin=2)
        truth[:,1:]*=SIZE
        king_count=int(np.count_nonzero(truth[:,0].astype(int)%7==0))
        for counts in thresholds.values():
            counts["true_kings"]+=king_count
        proposals=[]
        for i,((x0,y0,x1,y1),cls,score) in enumerate(boxes):
            for j,(_,x,y,w,h) in enumerate(truth):
                iw=max(0,min(x1,x+w/2)-max(x0,x-w/2))
                ih=max(0,min(y1,y+h/2)-max(y0,y-h/2))
                iou=iw*ih/((x1-x0)*(y1-y0)+w*h-iw*ih)
                if iou>=.5:
                    proposals.append((iou,i,j))
        used,selected=set(),set()
        totals.update(frames=1,truth=len(truth),predictions=len(boxes))
        for _,i,j in sorted(proposals,reverse=True):
            if i in used or j in selected: continue
            used.add(i); selected.add(j)
            (x0,y0,x1,y1),cls,score=boxes[i]
            label,x,y,_,_=truth[j]
            totals.update(localized=1,correct_team=int(cls//7==int(label)//7),
                          accepted=int(score>=detector.identity),
                          correct_kind_accepted=int(score>=detector.identity and cls==label),
                          raw_correct_kind=int(cls==label))
            label=int(label)
            for threshold,counts in thresholds.items():
                if score<threshold: continue
                counts["accepted_matched"]+=1
                counts["correct_kind_and_team"]+=int(cls==label)
                counts["correct_value_and_team"]+=int(cls//7==label//7 and values[cls%7]==values[label%7])
                counts["correct_kings"]+=int(cls==label and label%7==0)
                counts["wrongly_called_king"]+=int(cls%7==0 and cls!=label)
            errors.append(np.hypot((x0+x1)/2-x,(y0+y1)/2-y))
        for i,(_,cls,score) in enumerate(boxes):
            if i in used: continue
            for threshold,counts in thresholds.items():
                if score>=threshold:
                    counts["accepted_spurious"]+=1
                    counts["wrongly_called_king"]+=int(cls%7==0)
    if not totals["truth"]:
        raise ValueError(f"No evaluation labels in {labels_dir}")
    output=dict(totals)
    output["missed"]=totals["truth"]-totals["localized"]
    output["false_positives"]=totals["predictions"]-totals["localized"]
    output["centroid_error_px_p95"]=round(float(np.percentile(errors,95)),2) if errors else None
    for counts in thresholds.values():
        counts["missed_or_unconfirmed_kings"]=counts["true_kings"]-counts["correct_kings"]
    output["thresholds"]={str(k):dict(v) for k,v in thresholds.items()}
    return output


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",type=Path,default=ROOT/"xiangqi11n.onnx")
    ap.add_argument("--dataset",type=Path,default=ROOT/"work"/"dataset")
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--repeats",type=int,default=48)
    ap.add_argument("--output",type=Path,default=ROOT/"fp32_report.json")
    ap.add_argument("--holdout-font",default="C:/Windows/Fonts/simfang.ttf")
    args=ap.parse_args()
    cv2.setNumThreads(1)
    det=YoloDetector(args.model,threads=args.threads)
    bank=make_bank([args.holdout_font])
    report=dict(model=args.model.name,bytes=args.model.stat().st_size,device="CPUExecutionProvider",
                cpu=os.environ.get("PROCESSOR_IDENTIFIER",platform.processor()),threads=args.threads,
                onnxruntime=ort.__version__,input=[1,3,det.size,det.size],detection=det.detection,
                identity=det.identity,latency_ms={},splits={})
    scenes={n:[make_scene(650000+i,bank,n)[0] for i in range(8)] for n in (1,8,32)}
    times={n:[] for n in scenes}
    for n in scenes:
        for img in scenes[n]: det.boxes(img)
    # Interleave count conditions to reduce temperature and contention bias.
    for repeat in range(args.repeats):
        for n in np.random.default_rng(repeat).permutation(list(scenes)):
            start=perf_counter()
            det.boxes(scenes[n][repeat%8])
            times[n].append((perf_counter()-start)*1000)
    for n,v in times.items():
        report["latency_ms"][str(n)]=dict(n=len(v),median=round(float(np.median(v)),2),
                                         p95=round(float(np.percentile(v,95)),2))
    for split in ("val","test"):
        report["splits"][split]=measure(det,args.dataset/"images"/split,args.dataset/"labels"/split)
    args.output.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
