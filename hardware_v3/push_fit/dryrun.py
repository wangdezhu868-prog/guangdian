"""Synthetic regression, not an estimate of real PETG, carpet or tyre behaviour."""
import argparse,hashlib
import numpy as np
import cv2
from hardware_v3.stop.overhead import GROUND,lens_hash
from hardware_v3.stop.log import CLOCK
from .track import read,write,project
from .geometry import ROOT,CASES,TAGS,SLOPES,STROKE
from .fit import fit
from .simulate import replay


def configuration():
    c=read(ROOT/"settings.template.json")
    c.update(source="synthetic",batch="synthetic-regression",surface="virtual",piece="fake01",front_face="F",
             plate_n_mm=147.,tip_mm=146.8,radius_mm=33.5,mass_g=30.,floor_mu=.32,floor_error=.02,
             puck_bound_mm=.20,tag_bound_mm=.18,assembly_bound_mm=.15,max_anchor_mm=1.,max_exposure_us=1000)
    return c

def rot(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.array([[c,-s],[s,c]])

def make(case,rep,c=None,noise=.017):
    c=c or configuration()
    data=CASES[case];slope=SLOPES[data["guide"]]
    speed=[220,270,320][rep]
    duration=STROKE/speed+.15
    t=np.arange(int((duration+1.15)*60)+1)/60.
    span=np.clip(t-.46,0.,duration)
    q=np.minimum(span,duration-span)
    travel=speed*np.where(q<.15,q*q/.30,q-.075)
    travel=np.where(span<=duration/2,travel,STROKE-travel)
    yaw=np.deg2rad(.08*np.sin(travel/STROKE*np.pi))
    body=np.column_stack((350+travel,-500+travel*slope,yaw))
    pos=np.array([data["place_x_mm"],-data["place_y_mm"],0.])
    mu=.45
    disc,n=replay(c,t,body,pos,mu,.32)
    assert n>0
    K=[[1720.,0.,728.],[0.,1720.,544.],[0.,0.,1.]]
    lens=dict(camera="top",source="synthetic",profile=dict(id="SYNTHETIC",size=[1456,1088],crop=None,
         lens_position=None,optics="virtual"),reject=[],K=K,rectified_K=K,D=[0.]*5,model="pinhole")
    run=f"synthetic_{case}_{rep}"
    rows=[]
    seed=int(hashlib.sha256(run.encode()).hexdigest()[:8],16)
    rng=np.random.default_rng(seed)
    for j,(b,p) in enumerate(zip(body,disc)):
        visible={i:(np.array(q),0.,50.,0.) for i,q in GROUND.items()}
        visible[4]=(p[:2]*[1,-1],-p[2],32.,17.)
        for i in (6,7):
            xy=b[:2]+rot(b[2])@np.array(TAGS[i])
            visible[i]=(xy*[1,-1],-b[2],50.,6.1)
        corners={}
        for i,(xy,a,size,h) in visible.items():
            uv=xy+size/2*np.array([[-1,-1],[1,-1],[1,1],[-1,1]])@rot(a).T
            corners[str(i)]=([728,544]+1720*(uv-[750,500])/(2100-h)+rng.normal(0.,noise,(4,2))).tolist()
        now=1_000_000_000+round(t[j]*1.e9)
        rows.append(dict(seq=j,sensor_ns=now-300000,exposure_us=600.,received_ns=now+4000000,
                      saved_ns=now+5000000,corners=corners))
    log=dict(schema=1,clock=CLOCK,boot="synthetic",run_id=run,profile=lens["profile"],camera=lens["camera"],
       source="synthetic",lens=lens_hash(lens),raw_sha256=hashlib.sha256(run.encode()).hexdigest(),
       events=rows,complete=True,offline_only=True)
    return log,lens,body,disc

def generate(c):
    for key in CASES:
        for i in range(3):
            raw,lens,b,d=make(key,i,c)
            t,tr,dr,meta=project(raw,lens,c,raw["run_id"])
            meta["raw_sha256"]=raw["raw_sha256"]
            meta["centre_error_mm"]=float(np.linalg.norm(b[:,:2]-tr[:,:2],axis=-1).max())
            meta["piece_error_mm"]=float(np.linalg.norm(d[:,:2]-dr[:,:2],axis=-1).max())
            yield raw["run_id"],key,t,tr,dr,meta

def main():
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True)
    opts=p.parse_args()
    c=configuration()
    data=fit(c,generate(c))
    assert len(data["passes"])==108 and "synthetic_only" in data["not_resolved"]
    data["generated_with"]=dict(panel=.45,floor=.32,noise_px=.017,
          limitation="Identical simulation family used to generate and compare. No physical estimate.")
    write(opts.out,data)
    print(data["nominal_fit_candidate"],data["possible_grid_values"],data["holdout"],data["not_resolved"])
if __name__=="__main__":main()
