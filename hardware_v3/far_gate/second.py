"""Second opinion for bench data only. Reuse the existing vision.detect rotated templates unchanged."""
import json
from pathlib import Path
import cv2
import numpy as np
from .native import TO_VIEW,xy,native,boxes,YoloDetector
from vision.detect import TemplateBank,PATCH,face_masks,norm_glyph,VALUES

def reconsider(rows,patch,bank):
    refined=[];consent=[]
    for v in rows:
        center=xy([[v["x_mm"],v["y_left_mm"]]],TO_VIEW)[0]
        x,y=map(float,center)
        if min(x,y,511-x,511-y)<26:continue
        top=cv2.getRectSubPix(patch,(52,51),(x,y))
        masks=face_masks(cv2.resize(top,(PATCH,PATCH)))
        counts={k:cv2.countNonZero(u) for k,u in masks.items()}
        team=max(counts,key=counts.get)
        n=counts[team]
        if n<36 or n/max(1,sum(counts.values()))<.65:continue
        glyph=norm_glyph(masks[team])
        if glyph is None:continue
        kind,conf,sim,margin=bank.classify(team,glyph)
        if kind=="unknown":continue
        out=dict(v,team=team,kind=kind,confidence=conf,value=VALUES[kind],match_similarity=sim,margin=margin)
        refined.append(out)
        if (team,kind)==(v["team"],v["kind"]):consent.append(out)
    return refined,consent
def run():
    from .optical_test import make_bank,sample,FONT,rows,score,HERE
    from hashlib import sha256
    cv2.setNumThreads(2);bank=TemplateBank();det=YoloDetector(threads=2)
    fonts=make_bank([FONT])
    cfg=rows("HQ16")
    data={k:[] for k in ("detector","template","agreement")}
    for seed in range(28):
        img,truth=sample("HQ16",seed,fonts,True)
        _,patch=native(img,cfg)
        pred=boxes(patch,det)
        alt,agree=reconsider(pred,patch,bank)
        for k,v in zip(data,(pred,alt,agree)):data[k].append(score(v,truth))
    s={k:{a:sum(item[a] for item in v) for a in ("located","truth","labeled","right","wrong")} for k,v in data.items()}
    ref=json.loads((HERE/"synthetic_vision.json").read_text("utf8"))["set"]["HQ16"]["summary"]["wall"]
    assert all(v==ref[k] for k,v in s["detector"].items())
    print(s)
    path=HERE/"second_opinion.json"
    result=dict(summary=s,details=data,source=sha256(Path(__file__).read_bytes()).hexdigest())
    if path.exists():assert json.loads(path.read_text("utf8"))==result
    else:path.write_text(json.dumps(result,indent=1,allow_nan=False),"utf8")
if __name__=="__main__":run()
