"""Compare three fixed readouts of a measured, undistorted one-camera bench frame."""
from pathlib import Path
import json,csv,argparse
import numpy as np
import cv2
from .native import YoloDetector,native,boxes
from .second import TemplateBank,reconsider
def compare(rows,img,det,templates):
    if not rows or any(r["source"]!="measured" for r in rows):raise ValueError("real bench calibration required")
    info,patch=native(img,rows)
    pred=boxes(patch,det)
    alt,agreement=reconsider(pred,patch,templates)
    return dict(diagnostic_only=True,calibration=info,axes="x forward, y left, mm from optical foot, z=17",
                detector=pred,template=alt,agreement=agreement)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("points","image","out"):p.add_argument("--"+k,type=Path,required=True)
    opts=p.parse_args()
    with opts.points.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    img=cv2.imdecode(np.fromfile(opts.image,np.uint8),cv2.IMREAD_COLOR)
    if img is None:raise ValueError("invalid image")
    out=compare(rows,img,YoloDetector(),TemplateBank())
    with opts.out.open("x",encoding="utf8") as f:json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(opts.out,[len(out[k]) for k in ("detector","template","agreement")])
