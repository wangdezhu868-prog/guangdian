"""Independent analytic trajectories -> camera corners or raster -> reconstruction -> CPU validation."""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib
import numpy as np
import cv2
from hardware_v3.stop.overhead import GROUND,lens_hash,detector,dictionary
from hardware_v3.stop.log import CLOCK
from hardware_v3.field.session import read,write
from .capture import tags
from .analysis import analyze
from .transfer import fit,evaluate,contacts

ROOT=Path(__file__).parent
K=[[1720.,0.,728.],[0.,1720.,544.],[0.,0.,1.]]
T=2_000_000_000


def calibration():
    return dict(camera="front",source="synthetic",profile=dict(id="SIM",size=[1456,1088],crop=None,
         lens_position=None,optics="virtual"),reject=[],K=K,rectified_K=K,D=[0.]*5,model="pinhole")


def settings(name,mode,split,wall=1050.):
    cfg=read(ROOT/"settings.template.json")
    cfg.update(source="synthetic",run_id=name,setup_id="coast-synthetic",surface="test",piece_id=name,
               mode=mode,split=split)
    cfg["plane"]["wall_x_mm"]=wall if mode=="wall" else None
    cfg["optics"].update(max_exposure_us=1300.,rest_jitter_mm=1.65,pose_bound_mm=2.,line_bound_mm=.5)
    return cfg


def continuous(v,t,friction):
    speed=np.linalg.norm(v)
    dt=min(max(t,0),speed/friction)
    return v*dt*(1.-.5*friction*dt/max(1.e-9,speed))


def positions(t,speed,mu,mode,wall,offset,restitution,second):
    """Point impacts with independent continuous Coulomb slide. Does not run MuJoCo."""
    x0=950.5
    y=428.
    sled=np.clip(770.+speed*t,350.,770.)
    a=mu*9810.
    b=np.array([second,y+offset])
    pusher=np.array([sled+4.,339.])
    first=np.array([max(830.5,min(x0,x0+speed*t)),y])
    if t<=0:return first,pusher,b
    collision=wall-33.5 if mode=="wall" else second-np.sqrt(67.**2-offset**2)
    if mode=="free":collision=1.e5
    remaining=speed**2-2.*a*(collision-x0)
    hit=(speed-np.sqrt(remaining))/a if remaining>0 else np.inf
    if t<=hit:return first+continuous(np.array([speed,0.]),t,a),pusher,b
    incoming=np.array([np.sqrt(remaining),0.])
    target=np.array([collision,y])
    if mode=="wall":va,vb=-incoming*restitution,np.zeros(2)
    else:
        normal=(b-target)/67.
        vb=(1.+restitution)*.5*(normal@incoming)*normal
        va=incoming-vb
    return target+continuous(va,t-hit,a),pusher,b+continuous(vb,t-hit,a)


def project(i,xy,noise,rng):
    height=17. if i in (4,7) else 6. if i==6 else 0.
    half=16. if i in (4,7) else 25.
    vertices=xy+half*np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
    quad=[728.,544.]+1720.*(vertices-[750.,500.])/(2100.-height)
    return quad+rng.normal(0.,noise,(4,2))


def raster(quads):
    frame=np.full((1088,1456),255,np.uint8)
    for i,q in quads.items():
        x,y=np.rint(q[0]).astype(int)
        side=round(q[1,0]-q[0,0])
        frame[y:y+side,x:x+side]=cv2.aruco.generateImageMarker(dictionary(),int(i),side)
    return frame


def session(name="trial",mode="free",split="fit",speed=610.,mu=.28,seed=9,
            wall=1050.,offset=0.,restitution=.46,second=1110.,noise=.045,
            pixels=False,raw_to=None,missing=(),fps=60):
    lens=calibration()
    cfg=settings(name,mode,split,wall)
    det=detector()
    rng=np.random.default_rng(seed)
    digest=hashlib.sha256()
    rows=[]
    prior=int(np.ceil((420./speed+.48)*fps))
    count=int(np.ceil((max(.45,speed/(mu*9810.))+.56)*fps))
    for index in range(-prior,count):
        t=index/fps
        items=positions(t,speed,mu,mode,wall,offset,restitution,second)
        points={**GROUND,4:items[0],6:items[1]}
        if mode=="pair":points[7]=items[2]
        q={str(key):project(key,p,noise,rng) for key,p in points.items()}
        if index in missing:q.pop("4")
        if pixels:
            image=raster(q)
            digest.update(image.tobytes())
            if raw_to is not None:raw_to.write(memoryview(image))
            coords=tags(image,lens,det)
        else:
            digest.update(np.array(list(q.values())).tobytes())
            coords={k:v.tolist() for k,v in q.items()}
        now=T+round(t*1.e9)+1_000_000_000
        rows.append(dict(seq=prior+index,sensor_ns=now-400_000,exposure_us=800.,
              received_ns=now+8_000_000,saved_ns=now+10_000_000,corners=coords))
    log=dict(schema=1,clock=CLOCK,boot="synthetic",source="synthetic",run_id=name,profile=lens["profile"],
        camera=lens["camera"],lens=lens_hash(lens),raw_sha256=digest.hexdigest(),events=rows,complete=True,
        offline_only=True)
    travel=speed**2/(2*mu*9810.)
    hit=mode=="wall" and travel>wall-33.5-950.5 or mode=="pair" and travel>second-np.sqrt(67.**2-offset**2)-950.5
    truth=dict(speed_at_pin=speed,mu=mu,pin_ns=T+1_000_000_000,impact_ratio=restitution if hit else None,
       final_id4_mm=positions(2.,speed,mu,mode,wall,offset,restitution,second)[0].tolist(),
       final_id7_mm=positions(2.,speed,mu,mode,wall,offset,restitution,second)[2].tolist() if mode=="pair" else None)
    return log,lens,cfg,truth


def describe(r,truth):
    err=np.linalg.norm(np.asarray(truth["final_id4_mm"])-r["final_centres_mm"]["4"])
    return dict(truth=truth,final_error_mm=float(err),quality=r["quality"],coast_fit=r["coast_fit"],
        pin_error_ms=(r["pin_ns"]-truth["pin_ns"])*1.e-6,clear_after_ns=None if not r["first_clear_ns"]
        else r["first_clear_ns"]-r["pin_ns"],after_stop_xy_mm=r["after_stop_xy_mm"],collision=r["collision"],
        first_window=r["initial_window"],reference_goal=next(v for v in r["goals"]["4"] if
            v["front_mm"]==960 and v["top_mm"]==128))


def suite(keep=None):
    cv2.setNumThreads(1)
    specs={**{f"fit{i}":dict(speed=v,seed=i) for i,v in enumerate((495.,540.,590.,635.,680.,720.))},
         "bump0":dict(speed=755.,mode="wall",seed=91),
         "bump1":dict(speed=780.,mode="wall",seed=92),
         "bump2":dict(speed=819.,mode="pair",seed=93),
         "bump3":dict(speed=841.,mode="pair",offset=-18.,seed=94),
         "free0":dict(speed=515.,seed=110,split="holdout"),
         "free1":dict(speed=615.,seed=112,split="holdout"),
         "free2":dict(speed=710.,seed=113,split="holdout"),
         "wall":dict(speed=720.,mode="wall",seed=122,split="holdout"),
         "wall2":dict(speed=805.,mode="wall",seed=125,split="holdout"),
         "no_hit":dict(speed=570.,mode="wall",wall=1240.,seed=127,split="holdout"),
         "pair":dict(speed=805.,mode="pair",seed=134,split="holdout"),
         "glancing":dict(speed=850.,mode="pair",offset=20.,seed=136,split="holdout"),
         "no_pair_hit":dict(speed=655.,mode="pair",seed=130,split="holdout"),
         "short":dict(speed=710.,mode="pair",second=1050.,seed=137,split="holdout"),
         "too_slow":dict(speed=170.,seed=150,split="holdout"),
         "gap_one":dict(speed=615.,missing=(4,),seed=159,split="holdout"),
         "raster":dict(speed=830.,noise=0.,pixels=True,seed=11,split="holdout",mode="pair")}
    output=dict(source="synthetic",cases={},auto_apply=False)
    records={}
    for key,kw in specs.items():
        data,lens,cfg,truth=session(key,**kw)
        r=analyze(data,lens,cfg)
        records[key]=r
        output["cases"][key]=describe(r,truth)
        if keep:
            for name,obj in (("corners",data),("lens",lens),("setup",cfg),("metrics",r)):
                write(keep/key/(name+".json"),obj)
    ids=[k for k in records if k.startswith("fit")]
    model=fit([records[k] for k in ids])
    if keep:write(keep/"floor.json",model)
    model=contacts(model,[r for key,r in records.items() if key.startswith("bump")])
    hold=[v for k,v in records.items() if v["settings"]["split"]=="holdout"]
    validation=evaluate(model,hold)
    output["train"]={k:v for k,v in model.items() if k not in ("initials","train_endpoint_errors_mm")}
    output["validation"]={k:v for k,v in validation.items() if k!="shots"}
    if keep:
        write(keep/"frozen.json",model)
        write(keep/"verification.json",validation)
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--keep",type=Path)
    args=p.parse_args()
    if args.keep:args.keep.mkdir(exist_ok=False,parents=True)
    report=suite(args.keep)
    write(args.out,report)
    print(report["train"]["selected_mu"],report["validation"])
