"""Test additional front glyph inference without changing any disagreement thresholds."""
import json,hashlib
from pathlib import Path
from time import perf_counter
import numpy as np
import cv2
from vision.detect import VALUES
from .near_eval import render,score,POSE,make_bank,example
from .crowd import scene
from .two_views import TwoViewGlyph
from .glyph import GlyphBatch
from .glyph_audit import classify
from .near import NearStack
from strategy_v2.mind_camera import combine

ROOT=Path(__file__).resolve().parent/"results"/"glyph2"
FONTS=["simfang.ttf","SIMYOU.TTF","STXIHEI.TTF"]
COLS=("n","right","wrong","unknown","miss","king_false","king_miss","signed_value_correct","point_abs","net_abs","extra")
def signed(s):
    if not s or "unknown" in s:return 0
    team,kind=s.split("_")
    return VALUES[kind]*(1 if team=="red" else -1)
def grade(packet,truth):
    rows,extra=score(packet,truth)
    delta=np.array([signed(p["pred"])-signed(p["label"]) for p in rows],int)
    true=sum(signed(p["label"]) for p in rows)
    pred=sum(signed(p["team"]+"_"+p["kind"]) for p in packet["pieces"])
    return [*np.array([classify(r) for r in rows],int).reshape(-1,7).sum(0),
            int((delta==0).sum()),abs(delta).sum(),abs(pred-true),extra]

def report(x,rng):
    a=x.sum((0,1))
    df=x[:,:,1]-x[:,:,0]
    res=sum(g[rng.integers(len(g),size=(8192,len(g)))].sum(1) for g in df)
    ci=dict()
    for k in ("right","wrong","signed_value_correct","net_abs"):
        if k=="net_abs":v=res[:,COLS.index(k)]/np.prod(x.shape[:2])
        else:v=100*res[:,COLS.index(k)]/a[0,0]
        ci[k]=np.percentile(v,[2.5,97.5]).tolist()
    return dict(near_only=dict(zip(COLS,a[0].tolist())),both=dict(zip(COLS,a[1].tolist())),
                frames=int(np.prod(x.shape[:2])),paired_ci=ci,by_font=dict(zip(FONTS,x.sum(1).tolist())))

def main():
    cv2.setNumThreads(1)
    config={k:example(k) for k in ("front","near")}
    g=GlyphBatch()
    stack=TwoViewGlyph(config,glyph=g)
    rng=np.random.default_rng(55001)
    banks=[make_bank(["C:/Windows/Fonts/"+font]) for font in FONTS]
    results=dict(seed=470000,sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
             (Path(__file__),Path(__file__).with_name("two_views.py"),ROOT/"glyph.onnx")},
             scope="Frozen two-view stack, apply same glyph on near only or on both. Signed totals for all visible pieces. Unknown scores zero for this diagnostic only. Synthetic images.")
    for label,renderer,n in (("strips",render,72),("crowd",scene,24)):
        stats=[]
        timing=[]
        for f,bank in enumerate(banks):
            rows=[]
            for j in range(n):
                seed=470000+f*2400+j+(12000 if label=="crowd" else 0)
                truth,imgs=renderer(seed,bank)
                name,ts,front,rivals=NearStack._view(stack,"front",1.,imgs["front"],POSE)
                _,_,near,_=stack._view("near",1.,imgs["near"],POSE)
                begin=perf_counter()
                refined=g.refine(imgs["front"],stack.maps["front"],front)
                if j>=3:timing.append(1000*(perf_counter()-begin))
                pair=[combine({"front":(ts,p),"near":(ts,near)}) for p in (front,refined)]
                if j==3:
                    actual=stack.infer_golden({k:(ts,imgs[k]) for k in ("front","near")},lambda t:POSE)
                    assert actual[1]==pair[1] and actual[2]==rivals
                rows.append([grade(packet,truth) for packet in pair])
            stats.append(rows)
        x=np.array(stats,dtype=np.int64)
        report_one=report(x,rng)
        report_one.update(extra_front_ms=np.percentile(timing,[50,95,100]).tolist())
        print(label,report_one["near_only"],report_one["both"],flush=True)
        results[label]=report_one
        (ROOT/("two_"+label+".json")).write_text(json.dumps(x.tolist()),"utf8")
    (ROOT/"two.json").write_text(json.dumps(results,indent=2,allow_nan=False),"utf8")
if __name__=="__main__":main()
