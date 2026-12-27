"""Portable, one-opponent decoder for rectified BGR camera frames."""
import math
from pathlib import Path
import json
from hashlib import sha256
import cv2
import numpy as np
import onnxruntime as ort

W,H=320,192
DEFAULT=Path(__file__).resolve().parent/"results"/"paired_cut"


def decode(field, camera, t, width, height, threshold):
    """Return full-image coordinates and, after resizing, their measurement grid.

    The detector's historical 4 px allowance is a proposal filter. Projection
    uses its own 3 px gate on this same grid, including at native resolution.
    """
    if field.shape!=(1,7,24,40) or not np.isfinite(field).all():
        return []
    row=field[0]
    j,i=np.unravel_index(row[0].argmax(),row[0].shape)
    score=float(1./(1.+np.exp(-np.clip(float(row[0,j,i]),-50.,50.))))
    if score<threshold:
        return []
    center=(np.array([i,j])+row[1:3,j,i])*8
    box=row[3:,j,i]*8+np.tile(center,2)
    l,top,r,b=box
    # Centre estimates from a clipped or inconsistent silhouette are unsafe.
    if min(l,top,W-r,H-b)<2. or r-l<8 or b-top<8:
        return []
    if not (l<center[0]<r and top<center[1]<=b+4 and center[1]<H-2):
        return []
    scale=np.array([width/W,height/H])
    detection=dict(camera=camera,time_s=float(t),confidence=score,
                   image_size_px=[width,height],bbox_xyxy=(box*np.tile(scale,2)).tolist(),
                   contact_uv=(center*scale).tolist(),contact_type="center",contact_z_mm=0.,
                   contact_confidence=score,truncated=False)
    # Keep native rows unchanged for existing consumers. Calibration and pose
    # remain in the original image, but the noise floor is in network pixels.
    if (width,height)!=(W,H):
        detection["detector_size_px"]=[W,H]
    return [detection]


class GroundDetector:
    def __init__(self,folder=DEFAULT,threshold=None,threads=2):
        folder=Path(folder)
        stats=json.loads((folder/"fit.json").read_text("utf8"))
        file=folder/"foot.onnx"
        key=sha256(file.read_bytes()).hexdigest()
        if key!=stats["hashes"]["foot.onnx"]:
            raise ValueError("incorrect model digest")
        if threshold is None:
            conf=json.loads((folder/"threshold.json").read_text("utf8"))
            if key!=conf["model"]: raise ValueError("thresholds not validated for these weights")
            threshold=conf["score"]
        self.threshold=float(threshold)
        if not .01<=self.threshold<=1.:raise ValueError("threshold")
        cfg=ort.SessionOptions()
        cfg.intra_op_num_threads=threads
        cfg.inter_op_num_threads=1
        self.net=ort.InferenceSession(str(file),cfg,providers=["CPUExecutionProvider"])

    def detect(self,image,camera,time_s):
        if camera not in ("front","rear","left","right"): raise ValueError("unknown camera")
        if not math.isfinite(time_s) or time_s<0: raise ValueError("exposure time")
        if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<32:
            raise ValueError("provide rectified uint8 BGR image")
        h,w=image.shape[:2]
        frame=cv2.resize(image,(W,H),interpolation=cv2.INTER_LINEAR)
        x=np.ascontiguousarray(frame[:,:,::-1].transpose(2,0,1)[None])
        out=self.net.run(None,{"rgb":x})[0]
        return decode(out,camera,time_s,w,h,self.threshold)
