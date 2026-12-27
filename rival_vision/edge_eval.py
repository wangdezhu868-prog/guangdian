"""Frozen near and edge detectors on the same frames and exact car-erased twins."""
import json
from time import perf_counter_ns

import cv2
import numpy as np

from . import edge_data as data, edge_view as view
from .edge_train import batches,digest
from .infer import GroundDetector
from .cross_probe_run import resources


def compare():
    cv2.setNumThreads(1)
    file = data.ROOT/"frames.json"
    if file.exists():
        raise FileExistsError(file)
    model_dir = data.ROOT.parent/"quality"/"model"
    near = GroundDetector(model_dir,threads=1)
    edge = view.VisibleBox()
    times = {"center":[],"edge":[]}
    samples = []
    origin = []
    erased = []
    for b,(ims,labels) in enumerate(batches("hold")):
        resources()
        for im,tag in zip(ims,labels,strict=True):
            seed = int(tag[14])
            other,mirror = data.sample(seed,erase=True)
            if not np.array_equal(mirror,tag) or (tag[8]==0 and not np.array_equal(im,other)):
                raise ValueError("counterfactual image drift")
            if not samples:
                for _ in range(4):
                    near.detect(im,"front",.05)
                    edge.detect(im)
            hit = {}
            for arm in (("edge","center") if seed%2 else ("center","edge")):
                start = perf_counter_ns()
                if arm=="edge":
                    hit[arm] = edge.propose(im)
                else:
                    rows = near.detect(im,"front",.05)
                    hit[arm] = (dict(score=rows[0]["confidence"],box=rows[0]["bbox_xyxy"]) if rows else None)
                times[arm].append((perf_counter_ns()-start)*1e-6)
            samples.append((tag,hit["edge"]))
            origin.append((tag,hit["center"]))
            erased.append(edge.detect(other))
    n = len(samples)
    if n!=data.SPLITS["hold"][1]:
        raise ValueError("missing rows")
    matched = sum(bool(t[7]==3 and h and h["score"]>=edge.cut and view.iou(h["box"],t[3:7])>=.5 and not a)
                  for (t,h),a in zip(samples,erased,strict=True))
    result = dict(source="synthetic, held out",models=dict(center=digest(model_dir/"foot.onnx"),edge=edge.digest),
                  data=digest(data.CACHE/"hold.npz"),samples=n,center=view.metrics(origin,near.threshold),
                  edge=view.metrics(samples,edge.cut),latency_ms={k:np.percentile(v,[50,95]).round(3).tolist()
                  for k,v in times.items()},erased_calls=sum(x is not None for x in erased),
                  matched_and_silent_partial=matched)
    with file.open("x",encoding="utf8",newline="\n") as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write("\n")
    print(result)


if __name__=="__main__":
    compare()
