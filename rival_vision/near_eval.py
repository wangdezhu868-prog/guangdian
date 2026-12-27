"""Render a shared, labeled chess strip into the M31, N45 and D54 pinholes.
This verifies pixel projection and ONNX on synthetic tops, NOT camera performance.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import argparse,json
import cv2
import numpy as np
from hardware_v3.rival.rig import plane_to_pixel,from_homography
from vision.detect import Calibration
from vision_net.infer import YoloDetector,CLASSES
from vision_net.data import make_bank
from strategy_v2.mind_camera import combine

OUT=Path(__file__).resolve().parent/"results"/"near"
# In robot frame forward/right. CAD +left is negated here.
CENTERS={"front":(116.,0.,240.),"n45":(124.,0.,240.),"near":(137.,47.,240.)}
ANGLES={"front":31.,"n45":45.,"near":54.}
WINDOWS={"front":[(235.,-180.),(235.,180.),(930.,425.),(930.,-425.)],
         "n45":[(175.,-100.),(175.,100.),(935.,445.),(935.,-445.)],
         "near":[(165.,-155.),(165.,155.),(615.,440.),(615.,-360.)]}
POSE=(800.,1000.,0.)
SIZE=(640,360)

def H(k):
    return plane_to_pixel("front",*SIZE,centers={"front":CENTERS[k]},pitch_deg=ANGLES[k],plane_z_mm=17.)

def example(k):
    uv=cv2.perspectiveTransform(np.float64([WINDOWS[k]]),H(k))[0]
    cfg=from_homography(H(k),SIZE,uv,plane_z_mm=17.)
    cfg["pixels_per_mm"]=1.
    return cfg

def render(seed,bank):
    # Five identical x-positions at the leading edge, then optional second
    # and third rows. Exactly 14 classes for the fully populated scene.
    rng=np.random.default_rng(seed)
    scale=2.
    xy0=np.array([80.,-600.])
    canvas=np.full((2400,2000,3),rng.integers(145,215),np.uint8)
    canvas[:,:,0]-=12
    count=(5,10,14)[seed%3]
    if seed%8==0:count=0
    gap=[0.,14.,43.,110.][(seed//3)%4]
    labels=rng.permutation(CLASSES)
    entries=[]
    for j in range(count):
        row,col=divmod(j,5)
        x=180.5+gap+row*71.
        y=(col-(1.5 if row==2 else 2.))*70.
        label=labels[j]
        images=bank[label]
        face=images[rng.integers(len(images))]
        face=cv2.resize(face,(135,135),interpolation=cv2.INTER_CUBIC)
        M=cv2.getRotationMatrix2D((67.,67.),float(rng.uniform(0,360)),1.)
        face=cv2.warpAffine(face,M,(135,135),borderValue=(20,20,20))
        u,v=np.rint((np.array([x,y])-xy0)*scale).astype(int)
        patch=canvas[v-67:v+68,u-67:u+68]
        mask=(np.arange(-67,68)[:,None]**2+np.arange(-67,68)**2)<=67**2
        patch[mask]=face[mask]
        entries.append(dict(x=x,y=y,label=str(label),front=row==0,gap=gap))
    back=np.array([[1/scale,0,xy0[0]],[0,1/scale,xy0[1]],[0,0,1.]])
    imgs={}
    for k in WINDOWS:
        im=cv2.warpPerspective(canvas,H(k)@back,SIZE,borderValue=(174,179,183))
        im=cv2.GaussianBlur(im,(3,3),rng.uniform(.3,.85))
        imgs[k]=np.clip(im.astype(float)*rng.uniform(.8,1.15)+rng.normal(0,2.,im.shape),0,255).astype(np.uint8)
    return entries,imgs


def score(packet,truth):
    found=packet["pieces"]
    order=sorted((np.hypot(p["x"]-POSE[0]-a["x"],p["y"]-POSE[1]-a["y"]),i,j)
                 for i,p in enumerate(found) for j,a in enumerate(truth))
    taken=set()
    matches={}
    for dist,i,j in order:
        if dist>25.:break
        if i not in taken and j not in matches:
            taken.add(i)
            matches[j]=(i,float(dist))
    rows=[]
    for j,a in enumerate(truth):
        p=found[matches[j][0]] if j in matches else None
        pred=p["team"]+"_"+p["kind"] if p is not None else None
        rows.append(dict(**a,pred=pred,error=matches[j][1] if p is not None else None))
    return rows,len(found)-len(taken)


def aggregate(records,k):
    a=[v for r in records for v in r[k]["rows"]]
    def metrics(items):
        t=[v for v in items if v["pred"] is not None]
        known=[v for v in t if "unknown" not in v["pred"]]
        correct=sum(v["pred"]==v["label"] for v in known)
        return dict(n=len(items),centers=len(t),correct=correct,wrong=len(known)-correct,
                    unknown=len(t)-len(known),p95_mm=float(np.percentile([v["error"] for v in t],95)) if t else None)
    return dict(all=metrics(a),contact=metrics([v for v in a if v["front"] and v["gap"]==0]),
                gaps={str(gap):metrics([v for v in a if v["front"] and v["gap"]==gap]) for gap in [0,14,43,110]},
                extra=sum(r[k]["extra"] for r in records),empty_extra=sum(r[k]["extra"] for r in records if not r[k]["rows"]))


def main(n):
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    bank=make_bank(["C:/Windows/Fonts/simfang.ttf"])
    yolo=YoloDetector(threads=2)
    maps={name:Calibration(example(name)) for name in WINDOWS}
    rows=[]
    for seed in range(252000,252000+n):
        truth,imgs=render(seed,bank)
        results={k:yolo.detect(im,maps[k],POSE) for k,im in imgs.items()}
        results["dual"]=combine({k:(0.,results[k]) for k in ("front","near")})
        row={"seed":seed}
        for k,packet in results.items():
            scored,extra=score(packet,truth)
            row[k]=dict(rows=scored,extra=extra)
        rows.append(row)
        if seed==252002:
            for k,im in imgs.items():
                cv2.imencode(".png",im)[1].tofile(OUT/(k+".png"))
    report=dict(n=n,seed=252000,scope="Known homographies, synthetic tops only. No CAD obstruction or real camera.",
                hash=sha256(Path(__file__).read_bytes()).hexdigest(),weights=sha256(yolo.model_path.read_bytes()).hexdigest(),
                frame_wh=SIZE,windows=WINDOWS,arms={k:aggregate(rows,k) for k in (*WINDOWS,"dual")})
    dest="demo" if n<96 else "study"
    (OUT/(dest+".json")).write_text(json.dumps(report,indent=2,allow_nan=False),"utf8")
    (OUT/(dest+"_rows.json")).write_text(json.dumps(rows,allow_nan=False),"utf8")
    print(n,{k:(v["contact"],v["all"]) for k,v in report["arms"].items()})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--n",type=int,default=96)
    main(p.parse_args().n)
