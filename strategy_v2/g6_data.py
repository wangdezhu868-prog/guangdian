"""Board-grouped archive loader. No privileged inputs or backend simulator calls."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from strategy_v2.g5_report import batch
from strategy_v2.g5_fit import load_policy
from strategy_v2.g5_repeat import BLOCKS,null
from strategy_v2.g5_option import FEATURES

ROOT=Path(__file__).resolve().parent
ARCH=ROOT/"results"/"g5"
OUT=ROOT/"results"/"g6"
CLOCK=(3.90,5.10,6.,7.95)
HEADS=("final","near","travel","rival","commit_final","commit_rival")
DIMS=(3,3,6,6,3,6)
THRESHOLD=.05


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path,data):
    if path.exists():
        if read(path)!=data:
            raise ValueError("Frozen record changed "+str(path))
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


def checked(cond,err):
    if not cond:
        raise ValueError(err)


def schedule(name):
    if name in ("train","val","test"):
        origin="train" if name=="train" else "confirm"
        lo=19300000 if name=="train" else 19400000
        blocks={"train":(0,1),"val":(0,),"test":(1,2)}[name]
        return [(ARCH/origin/f"{j}_{tag}.json",lo+10000*i+24*j,lo+17381+j)
                for j in blocks for i,tag in enumerate(("standard","dr"))]
    if name!="repeat":
        raise ValueError(name)
    return [(ARCH/"repeat"/("null_"+tag+".json"),seed,shift) for tag,seed,shift in BLOCKS]


def targets(x,live,score,time):
    # Terminal outcome from the candidate's perspective, first event.
    n=len(score)
    y=np.full((n,4,4),-100,np.int64)
    win=np.where(score==1.,0,np.where(score==0.,1,2))
    y[:,:,0]=np.where(live,win[:,None],-100)
    near=np.where((time>0.)&(time<=7.9505),win,2)
    y[:,:3,1]=np.where(live[:,:3],near[:,None],-100)
    for i in range(3):
        a,b=x[:,i],x[:,i+1]
        alive=live[:,i+1]
        # Capture competing events explicitly; do not call an ended match a stall.
        advance=b[:,2]>=80.
        pushing=b[:,19]>.5
        motion=2+2*pushing.astype(int)+advance.astype(int)
        seen=(a[:,11]>.5)&(b[:,11]>.5)
        # Opponent depth on our normalized axis; positive points toward their goal.
        dx=(b[:,0]-b[:,12])-(a[:,0]-a[:,12])
        tol=80.*(CLOCK[i+1]-CLOCK[i])
        rival=np.where(~seen,2,np.where(dx< -tol,3,np.where(dx>tol,5,4)))
        for j,label in ((2,motion),(3,rival)):
            y[:,i,j]=np.where(live[:,i],np.where(alive,label,np.where(win<2,win,-100)),-100)
    return y


def load(name):
    audited=read(ARCH/"audit.json")["hashes"]
    policy=None if name=="train" else null if name=="repeat" else load_policy()
    chunks=[]
    for j,(path,seed,dr) in enumerate(schedule(name)):
        checked(audited[path.relative_to(ROOT).as_posix()]==digest(path),"Raw hash")
        d=batch(path,seed,dr,policy)
        keep=np.repeat(d["keep"][...,None],2,axis=2)
        xs=d["x"][:,:,keep].transpose(0,2,1,3)
        alive=d["live"][:,:,keep].transpose(0,2,1)
        p=d["p"][:,keep]
        t=d["time"][:,keep]
        y0=targets(xs[0],alive[0],p[0],t[0])
        y1=targets(xs[1],alive[1],p[1],t[1])
        y=np.full((len(y0),4,6),-100,np.int64)
        y[:,:,:4]=y0
        executed=d["push"][1][keep]>0
        paired=executed&d["eligible"][0][keep]
        y[paired,0,4]=y1[paired,0,0]
        y[paired,0,5]=y1[paired,0,3]
        chunks.append(dict(x=xs[0],live=alive[0],y=y,p=p.T,board=d["boards"][keep],
             block=np.full(len(y0),j),eligible=d["eligible"][0][keep],treated=executed,
             observed_alt=y1[:,0,3],risky=d["risk"][:,keep].any(-1).T))
    return {k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}


def subset(data,k):
    return {a:v[k] for a,v in data.items()}


def plan():
    seeds={}
    raw={}
    for k in ("train","val","test","repeat"):
        seeds[k]=[s+i for f,s,_ in schedule(k) for i in range(24)]
        for f,_,_ in schedule(k):
            raw[f.relative_to(ROOT).as_posix()]=digest(f)
    all_s=sum(seeds.values(),[])
    checked(len(set(all_s))==len(all_s)==288,"Overlapping board groups")
    return dict(protocol="G5 archived PPO: validation selects epoch and temperature; no G6 test fit. Primary final multiclass Brier at 5.10 s on test. Secondary independent repeat. Action screen uses four-fold cross-fitting within original train with fixed 0.05 estimated gain threshold.",
                boards=seeds,sha256=raw,g5_audit=digest(ARCH/"audit.json"),features=list(FEATURES),
                clock=list(CLOCK),heads=list(HEADS),dimensions=list(DIMS),action_threshold=THRESHOLD)
