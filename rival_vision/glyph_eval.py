"""Paired patch evaluation. Never condition a prediction on labels or future frames."""
from time import perf_counter
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from .near_eval import cv2,render,score,make_bank,aggregate,example,Calibration,POSE,YoloDetector
from .glyph import GlyphBatch,ROOT
from strategy_v2.mind_camera import combine

SETS={"check":("simfang.ttf",252000,96),"fresh":("SIMYOU.TTF",299000,120),"hold":("simfang.ttf",320000,120)}
def measure(tag):
    cv2.setNumThreads(1)
    font,start,n=SETS[tag]
    bank=make_bank(["C:/Windows/Fonts/"+font])
    yolo=YoloDetector(threads=2)
    model=GlyphBatch(ROOT/"glyph.onnx")
    maps={name:Calibration(example(name)) for name in ("front","near")}
    rows=[]
    times=[]
    for seed in range(start,start+n):
        truth,imgs=render(seed,bank)
        out={k:yolo.detect(imgs[k],maps[k],POSE) for k in maps}
        tic=perf_counter()
        out["glyph"]=model.refine(imgs["near"],maps["near"],out["near"])
        elapsed=(perf_counter()-tic)*1e3
        if seed>=start+4 and truth:times.append((len(truth),elapsed))
        for key,source in (("dual","near"),("plus","glyph")):
            out[key]=combine({"near":(0.,out[source]),"front":(0.,out["front"])})
        row={"seed":seed}
        for k,p in out.items():
            a,extras=score(p,truth)
            row[k]=dict(rows=a,extra=extras)
        rows.append(row)
    info=dict(font=font,seed=start,frames=n,threshold=model.threshold,
              source=sha256(Path(__file__).read_bytes()).hexdigest(),patch=sha256((ROOT/"glyph.onnx").read_bytes()).hexdigest())
    for k in ("near","glyph","dual","plus"):
        info[k]=aggregate(rows,k)
        hits=[p for r in rows for p in r[k]["rows"] if p["pred"]]
        info[k]["false_king"]=sum(p["pred"].endswith("king") and p["pred"]!=p["label"] for p in hits)
        info[k]["miss_king"]=sum(p["label"].endswith("king") and p["pred"]!=p["label"] for p in hits)
    info["times_ms"]={str(m):np.percentile([v for c,v in times if c==m],[50,95]).tolist() for m in (5,10,14)}
    (ROOT/(tag+".json")).write_text(json.dumps(info,indent=2,allow_nan=False),"utf8")
    (ROOT/(tag+"_rows.json")).write_text(json.dumps(rows,allow_nan=False),"utf8")
    for k in ("near","glyph","dual","plus"):
        a=info[k]
        print(tag,k,a["all"]["n"],a["all"]["correct"],a["all"]["wrong"],a["contact"]["correct"],a["contact"]["wrong"],a["false_king"],a["miss_king"],flush=True)
if __name__=="__main__":
    import sys
    for tag in sys.argv[1:]:measure(tag)
