"""Generate a synthetic bench session and replay every rendered image."""
import argparse
from tempfile import TemporaryDirectory
from pathlib import Path
from hashlib import sha256
import numpy as np
import cv2
from .motion import ANCHORS,CHECK,side,dictionary,observations
from .analysis import fit,evaluate
from .capture import CAL_STEPS
from hardware_v3.field.session import CLOCK,save_image,write,read


def simulated(mode="hand_sled",slope=-64000):
    rng=np.random.default_rng(14729)
    meta=dict(source="synthetic",mode=mode,fixture="SYNTH-01",clock=CLOCK,schema=1,
            adc=dict(address=42,sps=80,channel=1,gain=128,ldo_target_v=3.3,
                     ctrl1=39,ctrl2=48,adc="SEN-15242"),
            span_n=.4*9.80665,excitation_v=3.2,boot="generated")
    def samples(s,n,zero,force):
        rows=[]
        for i in range(n):
            t=round(s*1e9)+i*12_500_000
            v=force(i/80.) if callable(force) else force
            rows.append([t-800000,t,t+550000,round(zero+slope*v+rng.normal(0,28))])
        return rows
    stages=[]
    for i,(usage,ratio) in enumerate(CAL_STEPS):
        f=ratio*meta["span_n"]
        stages.append(dict(usage=usage,force_n=f,rows=samples(1+2*i,120,145000,f)))
    trial=dict(meta,empty=samples(30,120,112000,0),final=samples(38,120,112080,0),
          rows=samples(33,240,112000,lambda t:.64 if .5<=t<2.45 else 0.),
          stop_clear=True,camera_sha256=None)
    return dict(meta,stages=stages),trial


def image(x,check=CHECK,hidden=False):
    im=np.full((560,800,3),255,np.uint8)
    for i,xy in enumerate([*ANCHORS,(x,100),check]):
        if hidden and i==4: continue
        u,v=np.rint(2*np.asarray(xy)+[100,80]).astype(int)
        m=side(i)
        bit=cv2.aruco.generateImageMarker(dictionary(),i,2*m)
        im[v-m:v+m,u-m:u+m]=bit[...,None]
    return im


def generate(folder):
    cal,run=simulated()
    cam=folder/"camera"
    cam.mkdir(parents=True)
    profile=dict(id="sim",size=[800,560],optics="virtual_bench",crop=None,lens_position=None)
    k=[[500.,0.,400.],[0.,500.,280.],[0.,0.,1.]]
    model=dict(profile=profile,source="synthetic",camera="front",model="pinhole",
               reject=[],K=k,D=[0.]*5,rectified_K=k)
    events=[]
    for i in range(60):
        t=33_005_000_000+50_000_000*i
        x=60+3*min(max(0,i-13),20)
        name=f"front_{i:06}.png"
        save_image(cam/name,image(x,hidden=i==31))
        events.append(dict(camera="front",sensor_ns=t,received_ns=t+15000000,
                           copied_ns=t+16500000,sequence=i,storage="saved",image=name))
    write(cam/"session.json",dict(schema=1,profiles=dict(front=profile),period_ns=50000000,
                clock=CLOCK,source="synthetic",origin_ns=32000000000,events=events))
    run["camera_sha256"]=sha256((cam/"session.json").read_bytes()).hexdigest()
    write(folder/"lens.json",model)
    write(folder/"stages.json",cal)
    write(folder/"run.json",run)


def replay(folder):
    generate(folder)
    cal=fit(read(folder/"stages.json"))
    run=read(folder/"run.json")
    frames=observations(folder/"camera",run,read(folder/"lens.json"))
    result=evaluate(run,cal,frames)
    assert frames[31][1] is None and result["frames"][31]["state"]=="contact_only"
    assert all(result["windows"].get(k,0)>0 for k in ["pushing","no_load","blocked_candidate"])
    write(folder/"cal.json",cal)
    write(folder/"report.json",result)
    del result["frames"]
    result.update(heldout_max_abs_n=cal["heldout_max_abs_n"],
                  slope_counts_per_n=cal["counts_per_n"],images=len(frames),
                  unavailable=sum(xy is None for _,xy in frames),
                  warning="Synthetic timing, load and images. No physical trial.")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--keep",type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    if args.keep:
        args.keep.mkdir(parents=True,exist_ok=False)
        result=replay(args.keep)
    else:
        with TemporaryDirectory() as folder:
            result=replay(Path(folder))
    if args.out: write(args.out,result)
    print(result)
