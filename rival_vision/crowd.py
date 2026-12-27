"""32 non-overlapping team-correct glyph tops on the physical contact strip.
Stress the full CPU D54 perception path on two calibrated 640x360 pinholes.
Not a legal initial layout or a measurement of a real disordered pile.
"""
import json,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import cv2
from .near_eval import example,H,POSE,score,make_bank,SIZE
from .near import NearStack
from .glyph import GlyphBatch
from vision_net.infer import LIMITS

DST=Path(__file__).resolve().parent/"results"/"glyph2"

def scene(seed,bank):
    rng=np.random.default_rng(seed)
    labels=rng.permutation([team+"_"+k for team in ("red","white") for k,v in LIMITS.items() for _ in range(v)])
    assert len(labels)==32
    canvas=np.full((1400,2000,3),rng.integers(130,199),np.uint8)
    mask=np.hypot(*np.ogrid[-67:68,-67:68])<=67
    truth=[]
    for i,label in enumerate(labels):
        r,c=divmod(i,5)
        x=180.5+70.*r
        y=(c-(.5 if r==6 else 2.))*70.
        src=bank[label]
        f=cv2.resize(src[rng.integers(len(src))],(135,135),interpolation=cv2.INTER_CUBIC)
        M=cv2.getRotationMatrix2D((67.,67.),float(rng.uniform(0,360)),1.)
        f=cv2.warpAffine(f,M,(135,135),borderValue=(20,20,20))
        u,v=int(2*x),int(2*y)+700
        canvas[v-67:v+68,u-67:u+68][mask]=f[mask]
        truth.append(dict(label=str(label),x=x,y=y,row=r))
    views={}
    for k in ("front","near"):
        warp=H(k)@np.array([[.5,0,0],[0,.5,-350],[0,0,1.]])
        im=cv2.warpPerspective(canvas,warp,SIZE,borderValue=(158,158,158))
        im=cv2.GaussianBlur(im,(3,3),.62)
        views[k]=np.clip(im.astype(float)*rng.uniform(.82,1.13)+rng.normal(0.,2.,im.shape),0,255).astype(np.uint8)
    return truth,views

def run(n=36):
    cv2.setNumThreads(1)
    fonts=["simfang.ttf","SIMYOU.TTF","STXIHEI.TTF"]
    banks=[make_bank(["C:/Windows/Fonts/"+k]) for k in fonts]
    cfg={k:example(k) for k in ("front","near")}
    stack=NearStack(cfg,glyph=GlyphBatch(DST/"glyph.onnx"))
    def pose_at(t):return POSE
    timings={"serial":[],"parallel":[]}
    records=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for j in range(n+4):
            seed=450000+j
            truth,frames=scene(seed,banks[j%3])
            group={name:(.15*j,im) for name,im in frames.items()}
            output=[]
            for label in list(timings)[::1 if j%2 else -1]:
                start=perf_counter()
                b=stack.infer_golden(group,pose_at,pool=pool if label=="parallel" else None)
                cost=(perf_counter()-start)*1000
                if j>=4:timings[label].append(cost)
                output.append(b)
            assert b is not None and output[0]==output[1]
            if j<4:continue
            scores,extra=score(b[1],truth)
            if j==4:
                for k,im in frames.items():cv2.imencode(".png",im)[1].tofile(DST/("crowd_"+k+".png"))
            records.append(dict(seed=seed,font=fonts[j%3],rows=scores,extra=extra,opponent_dets=len(b[2])))
    def summarize(rows):
        hits=[p for p in rows if p["pred"]]
        known=[p for p in hits if "unknown" not in p["pred"]]
        ok=sum(p["label"]==p["pred"] for p in known)
        kings=[p for p in rows if p["label"].endswith("king")]
        return dict(n=len(rows),centers=len(hits),unknown=len(hits)-len(known),correct=ok,wrong=len(known)-ok,
                    kings=len(kings),correct_kings=sum(p["pred"]==p["label"] for p in kings),
                    false_kings=sum(p["label"]!=p["pred"] and p["pred"].endswith("king") for p in known))
    all_rows=[v for r in records for v in r["rows"]]
    stats=dict(frame_wh=SIZE,frames=n,warmup=4,scope="Paired CPU NearStack.infer_golden. Excludes capture, lens correction, tracking, policy and communication.",
             parity=True,all=summarize(all_rows),contact=summarize([v for v in all_rows if v["row"]==0]),
             extra=sum(r["extra"] for r in records),false_opponent=sum(r["opponent_dets"] for r in records),
             timing={k:dict(ms=np.percentile(v,[50,95,100]).tolist(),over150=sum(z>150 for z in v)) for k,v in timings.items()},
             script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (DST/"crowd.json").write_text(json.dumps(stats,indent=2,allow_nan=False),"utf8")
    (DST/"crowd_rows.json").write_text(json.dumps(dict(times=timings,rows=records),allow_nan=False),"utf8")
    print(stats)

if __name__=="__main__":run()
