"""Paired static full-face lane choice, not a physics result or an actuator."""
from pathlib import Path
from hashlib import sha256
import json,cv2
import numpy as np
from strategy import value_arrays,VALUES
from vision_net.infer import LIMITS
from strategy_v2.mind_camera import combine
from .near_eval import SIZE,H,POSE,example,make_bank
from .near import NearStack
from .glyph import GlyphBatch
from .two_eval import FONTS,ROOT

CENTERS=(-170.,170.)
TAGS=("no_patch","near","both")
SEED=501000
N=144
def render(seed,bank):
    rng=np.random.default_rng(seed)
    labels=rng.permutation([team+"_"+k for team in ("red","white") for k,v in LIMITS.items() for _ in range(v)])
    assert len(labels)==32
    canvas=np.full((1500,2000,3),rng.integers(135,211),np.uint8)
    mask=np.hypot(*np.ogrid[-67:68,-67:68])<=67
    truth=[]
    for i,label in enumerate(labels[:18]):
        group=i//9
        r,c=divmod(i%9,3)
        x=432.+r*72.+rng.uniform(-1.5,1.5)
        y=CENTERS[group]+(c-1)*72.+rng.uniform(-1.5,1.5)
        assert abs(y-CENTERS[group])+33.5<147. and abs(y-CENTERS[1-group])-33.5>147.
        images=bank[label]
        f=cv2.resize(images[rng.integers(len(images))],(135,135),interpolation=cv2.INTER_CUBIC)
        M=cv2.getRotationMatrix2D((67.,67.),float(rng.uniform(0,360)),1.)
        f=cv2.warpAffine(f,M,(135,135),borderValue=(20,20,20))
        u,v=int(2*x),int(2*y)+750
        canvas[v-67:v+68,u-67:u+68][mask]=f[mask]
        team,kind=label.split("_")
        truth.append(dict(x=x+POSE[0],y=y+POSE[1],team=team,kind=kind))
    images={}
    for k in ("front","near"):
        warp=H(k)@np.array([[.5,0,0],[0,.5,-375],[0,0,1.]])
        im=cv2.warpPerspective(canvas,warp,SIZE,borderValue=(158,158,158))
        im=cv2.GaussianBlur(im,(3,3),rng.uniform(.30,.85))
        images[k]=np.clip(im.astype(float)*rng.uniform(.82,1.13)+rng.normal(0.,2.,im.shape),0,255).astype(np.uint8)
    return truth,images

def offers(pieces):
    # Goal +X. Estimate only what is in the two separated footprints.
    own,other=value_arrays(pieces,"white")
    y=np.array([p["y"]-POSE[1] for p in pieces])
    return np.array([0.,*[(own-other)[np.abs(y-c)<=147.].sum() for c in CENTERS]])

def score(truth,guess):
    pick=int(np.argmax(guess))
    attained=truth[pick]
    return [float(truth.max()-attained),float(attained),int(attained==truth.max()),int(attained<0),int(pick==0),
            float(abs(guess[1:]-truth[1:]).mean())]

def summarize(rows):
    x=np.array([[score(np.array(r["true"]),np.array(r[t])) for t in TAGS] for r in rows])
    a=x.reshape(len(FONTS),N,len(TAGS),-1)
    rng=np.random.default_rng(3381)
    draws=sum(f[rng.integers(N,size=(8192,N))].sum(1) for f in a)/len(rows)
    keys=["loss","attained","best","negative","skip","value_mae"]
    out=dict(n=len(rows),optimal=float(np.mean([max(r["true"]) for r in rows])))
    for k,t in enumerate(TAGS):
        out[t]=dict(zip(keys,x[:,k].mean(0).tolist()))
        out[t]["count_best_negative_skip"]=x[:,k,2:5].sum(0).astype(int).tolist()
    for i,j in ((2,0),(1,0),(2,1)):
        d=draws[:,i]-draws[:,j]
        out[TAGS[i]+"_minus_"+TAGS[j]]=dict(zip(keys,np.percentile(d,[2.5,97.5],axis=0).T.tolist()))
    return out

def main():
    cv2.setNumThreads(1)
    stack=NearStack({k:example(k) for k in ("front","near")})
    glyph=GlyphBatch()
    rows=[]
    for f,font in enumerate(FONTS):
        bank=make_bank(["C:/Windows/Fonts/"+font])
        for j in range(N):
            seed=SEED+f*1000+j
            truth,imgs=render(seed,bank)
            raw={k:stack.chess.detect(imgs[k],stack.maps[k],POSE) for k in imgs}
            refined={k:glyph.refine(imgs[k],stack.maps[k],p) for k,p in raw.items()}
            r=dict(seed=seed,font=font,true=offers(truth).tolist())
            exact=[0]+[sum(VALUES[p["kind"]]*(1 if p["team"]=="white" else -1) for p in truth[9*i:9*i+9]) for i in (0,1)]
            assert r["true"]==exact
            for t,maps in zip(TAGS,((raw,raw),(raw,refined),(refined,refined))):
                packet=combine({k:(1.,p[k]) for k,p in zip(("front","near"),maps)})
                r[t]=offers(packet["pieces"]).tolist()
            rows.append(r)
            if f==0 and j==0:
                for k,im in imgs.items():cv2.imencode(".png",im)[1].tofile(ROOT/("lanes_"+k+".png"))
        print("lanes",font,len(rows),flush=True)
    ans=summarize(rows)
    ans.update(seed=SEED,per_font=N,fonts=FONTS,
        scope="Static white +X, 294mm plate. Predict two complete 3x3 groups or abstain. No contact dynamics or opponent.",
        sources={p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),ROOT/"glyph.onnx",ROOT.parents[2]/"strategy.py")})
    (ROOT/"lane_rows.json").write_text(json.dumps(rows),"utf8")
    ans["rows"]=sha256((ROOT/"lane_rows.json").read_bytes()).hexdigest()
    (ROOT/"lanes.json").write_text(json.dumps(ans,indent=2,allow_nan=False),"utf8")
    print(ans["both"],ans["both_minus_no_patch"]["loss"])
if __name__=="__main__":main()
