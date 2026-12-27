"""Compare frozen v1/v2 weights and thresholds on untouched mixed and CAD rows."""
from hashlib import sha256
import json
import argparse
from .evaluate import evaluate,stats,save
from .scenes import ROOT,OUT
from .infer import GroundDetector
import cv2
import numpy as np


def compare(split):
    cv2.setNumThreads(1)
    source=ROOT/"cache"/(split+".npz")
    output=dict(source=sha256(source.read_bytes()).hexdigest(),split=split,arms={})
    good=[]
    for name in ("v1","v2"):
        detector=GroundDetector(OUT/name,threshold=.01)
        threshold=json.loads((OUT/name/"threshold.json").read_text("utf8"))["score"]
        rows,timing=evaluate(split,detector)
        np.save(OUT/name/(split+"_errors.npy"),rows,allow_pickle=False)
        val=stats(rows,threshold)
        eligible=rows[:,0]==1
        called=rows[:,2]>=threshold
        good.append((called&(rows[:,3]<=150.))[eligible].astype(float))
        val.update(under75=int((called&eligible&(rows[:,3]<=75)).sum()),
                   score=threshold,latency_ms=timing,
                   weights=sha256((OUT/name/"foot.onnx").read_bytes()).hexdigest())
        output["arms"][name]=val
    dif=good[1]-good[0]
    output["paired"]=dict(full=len(dif),gained=int((dif>0).sum()),lost=int((dif<0).sum()),
                          change_pp=float(100*dif.mean()))
    # CAD uses the same vehicle mesh and fixed calibration; no population CI.
    if split=="mixhold":
        sim=np.random.default_rng(5101).choice(dif,size=(8192,len(dif)),replace=True).mean(1)*100
        output["paired"]["ci_synthetic_image_bootstrap"]=np.percentile(sim,[2.5,97.5]).tolist()
    save(OUT/("paired_"+split+".json"),output)
    print(split,output["paired"],[(k,v["precision"],v["recall"]) for k,v in output["arms"].items()])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name",choices=["mixhold","cad"])
    compare(p.parse_args().name)
