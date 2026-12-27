"""Single-view visible silhouette, never a field measurement."""
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .edge_data import ROOT,W,H

SIZE = (W//2,H//2)


def tensor(im):
    if im.dtype!=np.uint8 or im.ndim!=3 or im.shape[2]!=3 or min(im.shape[:2])<32:
        raise ValueError("expected rectified BGR image")
    small = cv2.resize(im,SIZE,interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(small[:,:,::-1].transpose(2,0,1)[None])


def decode(field):
    """Return a proposal in normalized 320x192 image coordinates, or None."""
    if field.shape!=(7,H//16,W//16) or not np.isfinite(field).all():
        return None
    y,x = np.unravel_index(field[0].argmax(),field[0].shape)
    confidence = float(1./(1.+np.exp(-np.clip(float(field[0,y,x]),-50.,50.))))
    center = (np.array([x,y])+field[1:3,y,x])*16
    corners = np.clip(field[3:,y,x]*16+np.tile(center,2),0,[W,H,W,H])
    a,b,c,d = corners
    if not (a<center[0]<c and b<center[1]<d and c-a>=8. and d-b>=8.):
        return None
    return dict(score=confidence,box=corners.tolist())


def iou(a,b):
    x,y,r,s = a
    u,v,w,h = b
    inter = max(0.,min(r,w)-max(x,u))*max(0.,min(s,h)-max(y,v))
    union = (r-x)*(s-y)+(w-u)*(h-v)-inter
    return float(inter/union) if union>0 else 0.


def metrics(rows,cut):
    # Negative backgrounds include a completely off-camera car. Tiny slivers
    # are tallied separately. IoU is always against the visible mask rectangle.
    kinds = np.array([int(tag[7]) for tag,_ in rows])
    calls = np.array([bool(hit and hit["score"]>=cut) for _,hit in rows])
    ok = calls & (kinds>=3) & np.array([bool(hit and iou(hit["box"],tag[3:7])>=.5)
                                       for tag,hit in rows])
    def count(mask):
        return [int(mask.sum()),int((mask&calls).sum()),int((mask&ok).sum())]
    out = {name:count(kinds==i) for i,name in enumerate(("empty","out","tiny","partial","full"))}
    out.update(calls=int(calls.sum()),good=int(ok.sum()),
               precision=round(float(ok.sum()/max(1,calls.sum())),5),
               absent_fp=int((calls&(kinds<2)).sum()),threshold=float(cut))
    return out


def choose(rows):
    curve = [metrics(rows,i/100.) for i in range(20,91,5)]
    # Penalize empty/out-of-frame hallucinations. Maximize partial hits subject
    # to a validation precision gate, using the stricter score to break ties.
    candidates = [s for s in curve if s["precision"]>=.9 and not s["absent_fp"]]
    if not candidates:
        raise ValueError("no validation operating point at >=90% precision and zero absent calls")
    best = max(candidates,key=lambda s:(s["partial"][2],s["good"],s["threshold"]))
    return best,curve


class VisibleBox:
    def __init__(self,folder=ROOT/"model"):
        folder = Path(folder)
        fit = json.loads((folder/"fit.json").read_bytes())
        data = (folder/"edge.onnx").read_bytes()
        self.digest = sha256(data).hexdigest()
        self.cut = fit["selected"]["threshold"]
        if self.digest!=fit["onnx"] or fit["size"]!=list(SIZE) or not .2<=self.cut<=.9:
            raise ValueError("edge weights, size or threshold")
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(data,opts,providers=["CPUExecutionProvider"])

    def propose(self,im):
        return decode(self.session.run(None,{"rgb":tensor(im)})[0][0])

    def detect(self,im):
        out = self.propose(im)
        return out if out and out["score"]>=self.cut else None
