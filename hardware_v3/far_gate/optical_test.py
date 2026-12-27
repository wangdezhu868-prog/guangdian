"""Synthetic optical stress test for the fixed pre-trained 14-class detector. Does not train.
Each view uses the same seven glyphs on z=17mm. Case order, classification thresholds and metrics fixed.
Optical occlusion by pieces is approximated with opaque cylinders. No camera pixels are claimed as measured.
"""
from pathlib import Path
import json,time
from hashlib import sha256
import numpy as np
import cv2
from .bench import plan
from .optics import CAMERAS,project,extents
from .native import native,TO_VIEW,boxes,mapping,xy,YoloDetector,CLASSES
from vision_net.data import make_bank
HERE=Path(__file__).resolve().parent
FONT=Path("C:/Windows/Fonts/simfang.ttf")
def rows(name):
    data=plan()
    for r in data:
        x,y=r["x_mm"],r["y_left_mm"]
        u,v=project(name,x,y)
        span=project(name,x-33.5,y)[1]-project(name,x+33.5,y)[1]
        r.update(source="synthetic",profile=name,image="not_a_photo",run="geometry",u=u,v=v,top_span_px=span)
    return data
def sample(name,seed,bank,wall):
    w,h=CAMERAS[name][:2]
    rg=np.random.default_rng(46200+seed)
    image=np.full((h,w,3),166,np.uint8)
    gold=[]
    # One 14-class sweep per two scenes, seven positions, two distinct depths.
    order=rg.permutation(7)
    ring=np.linspace(0,2*np.pi,64,endpoint=False)
    for j in range(7):
        x=2580-320*(j%2)+rg.uniform(-25,25)
        y=240-80*j+rg.uniform(-3,3)
        tag=CLASSES[int((2*order[j]+seed)%14)]
        pool=bank[tag]
        glyph=pool[rg.integers(len(pool))]
        angle=rg.uniform(-np.pi,np.pi)
        # Project an individual top from the source glyph via its exact four corners.
        dx=np.array([1,1,-1,-1])*33.5;dy=np.array([1,-1,-1,1])*33.5
        u,v=project(name,x+np.cos(angle)*dx-np.sin(angle)*dy,y+np.sin(angle)*dx+np.cos(angle)*dy)
        edges=np.column_stack(project(name,x+33.5*np.cos(ring),y+33.5*np.sin(ring)))
        rim=np.column_stack(project(name,x+33.5*np.cos(ring),y+33.5*np.sin(ring),0))
        if wall:
            hull=cv2.convexHull(np.rint(np.concatenate((edges,rim))).astype("int32"))
            cv2.fillConvexPoly(image,hull,(20,20,24),lineType=cv2.LINE_AA)
        l,t=np.floor(edges.min(0)).astype(int)-2
        r,b=np.ceil(edges.max(0)).astype(int)+3
        assert l>=0 and t>=0 and r<w and b<h
        s=len(glyph)-1
        mat=cv2.getPerspectiveTransform(np.float32([[0,0],[s,0],[s,s],[0,s]]),np.column_stack((u-l,v-t)).astype("f"))
        patch=cv2.warpPerspective(glyph,mat,(r-l,b-t),borderValue=(20,20,24))
        mask=np.zeros((b-t,r-l),np.uint8)
        cv2.fillConvexPoly(mask,np.rint(edges-[l,t]).astype("int32"),255)
        image[t:b,l:r][mask>0]=patch[mask>0]
        gold.append((tag,x,y))
    return cv2.GaussianBlur(image,(5,5),.85),gold
def score(pred,gold):
    matched=set();right=0;claimed=0;incorrect=0;errors=[]
    for obj in sorted(pred,key=lambda o:-o["confidence"]):
        dist=[np.hypot(x-obj["x_mm"],y-obj["y_left_mm"]) if i not in matched else np.inf for i,(_,x,y) in enumerate(gold)]
        k=int(np.argmin(dist))
        hit=dist[k]<=33.5
        if hit:
            matched.add(k)
            errors.append(float(dist[k]))
        if obj["kind"]!="unknown":
            claimed+=1
            if hit and obj["team"]+"_"+obj["kind"]==gold[k][0]:right+=1
            else:incorrect+=1
    return dict(truth=len(gold),boxes=len(pred),located=len(matched),labeled=claimed,right=right,wrong=incorrect,
        error_mm=errors)
def run():
    cv2.setNumThreads(2)
    det=YoloDetector(threads=2)
    bank=make_bank([FONT]);results={}
    for profile in ("W31_HD","W31_full","HQ16"):
        points=rows(profile)
        info,h=mapping(points)
        assert info["max_error_mm"]<.05
        records={k:[] for k in ("top_only","wall","shrink_first","unrectified")}
        for i in range(28):
            for wall in (False,True):
                im,truth=sample(profile,i,bank,wall)
                _,patch=native(im,points)
                records["wall" if wall else "top_only"].append(score(boxes(patch,det),truth))
                if wall:
                    records["unrectified"].append(score(boxes(im,det,np.linalg.inv(TO_VIEW)@h),truth))
                    small=cv2.resize(im,(512,round(im.shape[0]*512/im.shape[1])),interpolation=cv2.INTER_AREA)
                    sx=im.shape[1]/512;sy=im.shape[0]/small.shape[0]
                    back=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])
                    reduced=cv2.warpPerspective(small,h@back,(512,512))
                    records["shrink_first"].append(score(boxes(reduced,det),truth))
        a={}
        for key,cases in records.items():
            x={k:sum(row[k] for row in cases) for k in ("truth","boxes","located","labeled","right","wrong")}
            err=[e for row in cases for e in row["error_mm"]]
            x["median_mm"]=float(np.median(err)) if err else None
            a[key]=x
        results[profile]=dict(summary=a,detail=records)
        print(profile,json.dumps(a),flush=True)
    digest=lambda p:sha256(Path(p).read_bytes()).hexdigest()
    dst=HERE/"synthetic_vision.json"
    if dst.exists():raise FileExistsError(dst)
    dst.write_text(json.dumps(dict(model=digest(det.model_path),source=digest(__file__),font=digest(FONT),
        core=digest(HERE/"native.py"),set=results),indent=1,allow_nan=False),"utf8")
if __name__=="__main__":run()
