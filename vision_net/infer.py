"""Single-pass 14-class YOLO11n detection on CPU (ONNX) or CUDA (Ultralytics)."""
import argparse
import ast
from collections import Counter
from importlib.util import find_spec
from math import dist
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from vision.detect import Calibration, VALUES, annotate, read_image, read_json, save_image, write_json

CLASSES=[f"{team}_{kind}" for team in ("red","white") for kind in VALUES]
LIMITS=dict(king=1,rook=2,horse=2,cannon=2,elephant=2,advisor=2,pawn=5)


def apply_match_rules(packet, *, inventory=True, physical_nms=True, center_error_mm=5.0):
    """Greedy center-distance suppression and per-team stock caps on a single exposure."""
    if not np.isfinite(center_error_mm) or not 0 <= center_error_mm <= 33.5:
        raise ValueError("Center error allowance must be between 0 and 33.5 mm")
    counts=Counter()
    kept=[]
    discarded=[]
    for raw in sorted(packet["pieces"],key=lambda p:-p["detector_score"]):
        p=raw.copy()
        center=p["x"],p["y"]
        duplicate=next((q for q in kept if dist(center,(q["x"],q["y"]))<67-2*center_error_mm),None) if physical_nms else None
        if duplicate is not None:
            discarded.append(dict(p,suppressed_by=duplicate["id"],reason="physical_overlap"))
            continue
        key=p["team"],p["kind"]
        if inventory and p["kind"] in LIMITS:
            if counts[key] >= LIMITS[p["kind"]]:
                p.update(kind="unknown",value=None,kind_confidence=0.,confidence=0.,reject_reason="inventory_limit")
            else:
                counts[key]+=1
        kept.append(p)
    return dict(packet,pieces=kept,suppressed_overlaps=discarded)


class YoloDetector:
    def __init__(self, model=ROOT/"xiangqi11n.onnx", *, threads=4, detection=.12, identity=.55):
        import onnxruntime as ort
        if not 0 <= detection <= identity <= 1 or threads<1:
            raise ValueError("Use 0 <= detection <= identity <= 1, threads >= 1")
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=threads
        opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(model),sess_options=opts,providers=["CPUExecutionProvider"])
        inp=self.session.get_inputs()[0]
        self.input_name=inp.name
        self.size=inp.shape[2]
        if inp.shape != [1,3,self.size,self.size] or not isinstance(self.size,int):
            raise ValueError("Expected a fixed-square NCHW ONNX export")
        meta=self.session.get_modelmeta().custom_metadata_map
        names=ast.literal_eval(meta.get("names","{}"))
        if [names.get(i) for i in range(len(CLASSES))] != CLASSES:
            raise ValueError("Expected an Ultralytics ONNX export in the fourteen match classes")
        self.detection,self.identity=detection,identity
        self.model_path=Path(model)
        self.runtime=self.session.get_providers()
        self.device="cpu"

    def boxes(self,img):
        height,width=img.shape[:2]
        scale=self.size/max(height,width)
        rw,rh=max(1,round(width*scale)),max(1,round(height*scale))
        left,top=(self.size-rw)//2,(self.size-rh)//2
        canvas=np.full((self.size,self.size,3),114,np.uint8)
        canvas[top:top+rh,left:left+rw]=cv2.resize(img,(rw,rh),interpolation=cv2.INTER_LINEAR)
        blob=cv2.dnn.blobFromImage(canvas,1/255,swapRB=True)
        raw=self.session.run(None,{self.input_name:blob})[0][0].T
        cls=raw[:,4:].argmax(axis=1)
        scores=raw[np.arange(len(raw)),cls+4]
        keep=scores>=self.detection
        xywh=raw[keep,:4].copy()
        xywh[:,:2]-=xywh[:,2:]/2
        cls,scores=cls[keep],scores[keep]
        keep=cv2.dnn.NMSBoxes(xywh.tolist(),scores.tolist(),self.detection,.5)
        boxes=[]
        for i in np.asarray(keep,dtype=int).ravel():
            x,y,w,h=xywh[i]
            bounds=np.clip([(x-left)/scale,(y-top)/scale,(x+w-left)/scale,(y+h-top)/scale],
                           [0,0,0,0],[width,height,width,height]).tolist()
            if bounds[2]>bounds[0] and bounds[3]>bounds[1]:
                boxes.append((bounds,int(cls[i]),float(scores[i])))
        return boxes

    def detect(self, image, calibration, pose=None, *, inventory=True, physical_nms=True, center_error_mm=5.0):
        cal=calibration if isinstance(calibration,Calibration) else Calibration(calibration)
        if cal.frame=="robot" and (pose is None or len(pose)!=3 or not np.isfinite(pose).all()):
            raise ValueError("Supply --pose X Y clockwise_yaw_deg for robot calibration")
        rect=cal.rectify(image)
        pieces=[]
        for (x0,y0,x1,y1),cls,score in self.boxes(rect):
            x,y=(x0+x1)/2,(y0+y1)/2
            if cv2.pointPolygonTest(cal.target_polygon,(x,y),True)<0:
                continue
            fx,fy=cal.to_field((x,y),pose)
            if not(0<=fx<=3000 and 0<=fy<=2000):
                continue
            team,raw_kind=CLASSES[cls].split("_")
            kind=raw_kind
            if score<self.identity:
                kind="unknown"
            u,v=cv2.perspectiveTransform(np.float32([[[x,y]]]),cal.inverse)[0,0]
            pieces.append(dict(id=len(pieces)+1,x=round(float(fx),1),y=round(float(fy),1),
                               team=team,kind=kind,value=VALUES.get(kind),team_confidence=round(score,4),
                               kind_confidence=round(score,4) if kind!="unknown" else 0.,
                               confidence=round(score,4) if kind!="unknown" else 0.,
                               detector_score=round(score,4),raw_kind=raw_kind,
                               reject_reason="low_score" if kind=="unknown" else None,
                               image_xy=[round(float(u),1),round(float(v),1)]))
        polygon=[cal.to_field(p,pose).tolist() for p in cal.target_polygon]
        return apply_match_rules(dict(units="mm",frame="field",pieces=pieces,visible_polygon_mm=polygon),
                                 inventory=inventory,physical_nms=physical_nms,center_error_mm=center_error_mm)


class CudaDetector(YoloDetector):
    """Use the upstream CUDA predictor and the same field-coordinate/stock filters."""

    def __init__(self, model, *, detection=.12, identity=.55):
        import torch
        from ultralytics import YOLO
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment")
        if not 0 <= detection <= identity <= 1:
            raise ValueError("Use 0 <= detection <= identity <= 1")
        self.model_path=Path(model)
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        self.network=YOLO(str(self.model_path))
        self.precision={"quantize":16} if "quantize" in DEFAULT_CFG_DICT else {"half":True}
        if [self.network.names.get(i) for i in range(len(CLASSES))] != CLASSES:
            raise ValueError("Expected a YOLO checkpoint with the fourteen match classes")
        self.detection,self.identity=detection,identity
        self.device="cuda:0"
        self.runtime=[f"PyTorch {torch.__version__}",torch.cuda.get_device_name(0)]
        self.dtype=None

    def boxes(self,img):
        result=self.network.predict(img,device=0,imgsz=512,rect=False,conf=self.detection,
                                    iou=.5,agnostic_nms=True,verbose=False,**self.precision)[0]
        param=next(self.network.model.parameters())
        if param.device.type!="cuda" or not result.boxes.data.is_cuda:
            raise RuntimeError("The predictor or output is not on the requested CUDA device")
        self.dtype=str(param.dtype)
        # The blocking copy completes GPU inference before latency is recorded.
        rows=result.boxes.data.float().cpu().numpy()
        return [(r[:4].tolist(),int(r[5]),float(r[4])) for r in rows if r[2]>r[0] and r[3]>r[1]]


def load_detector(model=None, *, device="auto", threads=4, detection=.12, identity=.55):
    if device not in ("cpu","cuda","auto"):
        raise ValueError("Choose cpu, cuda or auto")
    if device=="auto":
        if model is not None:
            device="cuda" if Path(model).suffix.lower()==".pt" else "cpu"
        else:
            try:
                import torch
                device="cuda" if torch.cuda.is_available() and find_spec("ultralytics") else "cpu"
            except ImportError:
                device="cpu"
    suffix=".pt" if device=="cuda" else ".onnx"
    weights=Path(model) if model is not None else ROOT/("xiangqi11n"+suffix)
    if weights.suffix.lower()!=suffix:
        raise ValueError(f"The {device} detector requires {suffix} weights")
    if device=="cuda":
        return CudaDetector(weights,detection=detection,identity=identity)
    return YoloDetector(weights,threads=threads,detection=detection,identity=identity)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--calibration",required=True)
    parser.add_argument("--pose",nargs=3,type=float)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--output",type=Path,default=ROOT/"sample_plan_input.json")
    parser.add_argument("--overlay",type=Path)
    parser.add_argument("--identity",type=float,default=.55)
    parser.add_argument("--detection",type=float,default=.12)
    parser.add_argument("--no-inventory",action="store_true",help="Disable match stock caps for arbitrary practice sets")
    parser.add_argument("--no-physical-nms",action="store_true",help="Disable the flat, non-overlapping disk assumption")
    parser.add_argument("--center-error-mm",type=float,default=5.)
    args=parser.parse_args()
    image=read_image(args.image)
    packet=load_detector(args.model,device=args.device,identity=args.identity,detection=args.detection).detect(
        image,read_json(args.calibration),args.pose,inventory=not args.no_inventory,
        physical_nms=not args.no_physical_nms,center_error_mm=args.center_error_mm)
    write_json(args.output,packet)
    if args.overlay: save_image(args.overlay,annotate(image,packet))
    print(f"{len(packet['pieces'])} localized -> {args.output}")


if __name__=="__main__":
    main()
