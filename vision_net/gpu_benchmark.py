"""Ultralytics' fused CUDA FP16 predictor, batch one, preprocess through NMS."""
from pathlib import Path
import argparse
import json
import os
from time import perf_counter

import cv2
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR",str(ROOT/".config"))
os.environ.setdefault("YOLO_OFFLINE","true")
from ultralytics import YOLO
from data import make_bank, make_scene

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--holdout-font",default="C:/Windows/Fonts/simfang.ttf")
    ap.add_argument("--repeats",type=int,default=48)
    args=ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("A CUDA device is required")
    cv2.setNumThreads(1)
    net=YOLO(str(ROOT/"xiangqi11n.pt"))
    bank=make_bank([args.holdout_font])
    imgs={n:[make_scene(650000+i,bank,n)[0] for i in range(8)] for n in (1,8,32)}
    opts=dict(imgsz=512,conf=.12,iou=.5,agnostic_nms=True,device=0,quantize=16,verbose=False)
    def predict(img):
        boxes=net.predict(img,**opts)[0].boxes.data.cpu().numpy()
        torch.cuda.synchronize()
        return boxes
    for n in imgs:
        for img in imgs[n]: predict(img)
    times={n:[] for n in imgs}
    for i in range(args.repeats):
        for n in np.random.default_rng(i).permutation(list(imgs)):
            start=perf_counter(); predict(imgs[n][i%8])
            times[n].append((perf_counter()-start)*1000)
    result={"model":"xiangqi11n.pt","device":torch.cuda.get_device_name(),"torch":torch.__version__,
            "dtype":"FP16","latency_ms":{str(n):{"n":len(v),"median":round(float(np.median(v)),2),
            "p95":round(float(np.percentile(v,95)),2)} for n,v in times.items()}}
    (ROOT/"gpu_report.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)

