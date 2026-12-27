"""One dynamic ONNX batch per rectified near view, no tracker or motor access."""
from hashlib import sha256
import json
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from vision.detect import VALUES
from vision_net.infer import CLASSES,apply_match_rules

ROOT=Path(__file__).resolve().parent/"results"/"glyph"
PATCH=48
WIDTH_MM=83.

class GlyphBatch:
    def __init__(self,model=ROOT.parent/"glyph2"/"glyph.onnx",*,threshold=.8):
        if not .5<=threshold<=1:raise ValueError("glyph threshold")
        self.threshold=threshold
        path=Path(model)
        info=json.loads(path.with_name("fit.json").read_text("utf8"))
        if info["onnx"]!=sha256(path.read_bytes()).hexdigest() or info["classes"]!=CLASSES:
            raise ValueError("incompatible patch classifier")
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        self.net=ort.InferenceSession(str(path),sess_options=opt,providers=["CPUExecutionProvider"])

    @staticmethod
    def crops(image,cal,packet):
        if image.shape[:2][::-1]!=tuple(cal.source_size):raise ValueError("image calibration mismatch")
        if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:raise ValueError("expected BGR uint8")
        pieces=packet["pieces"]
        centers=np.array([p["image_xy"] for p in pieces],np.float32)
        if not len(centers):return np.empty((0,PATCH,PATCH,3),np.uint8)
        if centers.shape!=(len(pieces),2) or not np.isfinite(centers).all():raise ValueError("invalid centers")
        xy=cv2.perspectiveTransform(centers[None],cal.transform)[0]
        s=PATCH/WIDTH_MM/cal.scale
        k=(PATCH-1)*.5
        return np.stack([cv2.warpPerspective(image,np.array([[s,0,k-x*s],[0,s,k-y*s],[0,0,1.]])@cal.transform,
                 (PATCH,PATCH),borderValue=(140,140,140)) for x,y in xy])

    def refine(self,image,cal,packet):
        if not packet["pieces"]:return packet
        if len(packet["pieces"])>32:
            return dict(packet,glyph_abstention="too_many_centers")
        x=self.crops(image,cal,packet)
        z=self.net.run(["logits"],{"bgr":x})[0]
        if z.shape!=(len(x),14) or not np.isfinite(z).all():return dict(packet,glyph_abstention="invalid_output")
        e=np.exp(z-z.max(1,keepdims=True))
        scores=e/e.sum(1,keepdims=True)
        pieces=[]
        for p,q in zip(packet["pieces"],scores):
            r=dict(p)
            team,kind=CLASSES[int(q.argmax())].split("_")
            s=float(q.max())
            r.update(before_glyph=p["kind"],glyph_kind=kind,glyph_score=s,glyph_team=team)
            # Never override a disagreeing team or change the detector's xy.
            if s>=self.threshold and team==p["team"] and p["team_confidence"]>=.5:
                r.update(kind=kind,value=VALUES[kind],kind_confidence=s,confidence=min(p["team_confidence"],s),
                         reject_reason=None)
            pieces.append(r)
        return apply_match_rules(dict(packet,pieces=pieces),physical_nms=False)
