"""Two ONNX pipelines on the same inputs in alternate order. No camera or motor."""
import json
import platform
import os
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import onnxruntime as ort
from hardware_v3.rival.rig import ideal_calibrations
from .pipeline import CameraStack
from .scenes import scene

def bench(n=40):
    cv2.setNumThreads(1)
    cal=ideal_calibrations(plane_z_mm=17.,max_depth_mm=1100.)
    for v in cal.values():v["pixels_per_mm"]=.5
    camera=CameraStack({k:cal[k] for k in ("front","rear")})
    pose_at=lambda t:(450.,1000.,0.)
    elapsed={"sequential":[],"concurrent":[]}
    with ThreadPoolExecutor(max_workers=2) as parallel:
        for j in range(n+6):
            t=j*.15
            d=j%18
            x=710.-6.*d
            y=-130.+10.*d
            inputs={"front":(t,scene(726161,target=True,pose=(x,y,.13))[0]),
                    "rear":(t,scene(726166,target=False,pose=(310.,0.,0.))[0])}
            outputs=[]
            for k in list(elapsed)[::1 if j%2 else -1]:
                start=perf_counter()
                out=camera.infer(inputs,pose_at,pool=parallel if k=="concurrent" else None)
                ms=(perf_counter()-start)*1000.
                outputs.append(out)
                if j>=6:elapsed[k].append(ms)
            if outputs[0]!=outputs[1] or outputs[0] is None:
                raise AssertionError("per-view inference differs")
    def stats(a):
        return dict(p50=float(np.median(a)),p95=float(np.percentile(a,95)),
                    peak=max(a),over150=sum(x>150 for x in a))
    return dict(description="Two 320x192 synthetic exposures, CPU ONNX. Excludes capture, tracking, control and transport.",
                pairs=n,warmup=6,cpu=platform.processor(),threads=os.cpu_count(),ort=ort.__version__,
                ms={k:stats(v) for k,v in elapsed.items()},exact_output_match=True,raw=elapsed)

if __name__=="__main__":
    print(json.dumps(bench(),indent=2))
