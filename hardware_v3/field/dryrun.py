"""Synthetic board pixels, lens changes and replay. Does not import record."""
import argparse
from pathlib import Path
import tempfile
import cv2
import numpy as np
from .calibrate import fit,detect,board,replay
from .session import CLOCK,load,audit,write,save_image

SIZE=(800,512)
K=np.array([[475.,0,400.],[0,475.,256.],[0,0,1.]])
D=np.array([-.16,.045,.001,-.001,0.])
PROFILE=dict(id="synthetic-0",size=list(SIZE),optics="cover",lens_position=1.5,crop=None)


def poses(fish=False,dist=D,n=24):
    rng=np.random.default_rng(174)
    xyz=board(22.)
    corners=np.array([[x,y,0] for x in (-24.,200.) for y in (-24.,134.)])
    project=cv2.fisheye.projectPoints if fish else cv2.projectPoints
    i=0
    for _ in range(300):
        r=rng.uniform([-.49,-.43,-.3],[.49,.43,.3])
        R=cv2.Rodrigues(r)[0]
        z=rng.uniform(330,455)
        t=np.array([rng.uniform(-.56,.56)*z,rng.uniform(-.31,.31)*z,z])-R@xyz.mean(0)
        def uv(x):
            return project(x.reshape(-1,1,3),r,t,K,dist)[0].reshape(-1,2)
        if np.any(uv(corners)<18) or np.any(uv(corners)>np.array(SIZE)-18): continue
        yield i,r,t,uv(xyz)
        i+=1
        if i==n: return
    raise RuntimeError("synthetic board generation")


def render(folder):
    folder.mkdir(parents=True,exist_ok=False)
    width,height=SIZE
    uv=np.indices((height,width),dtype="float32")[::-1].transpose(1,2,0).copy()
    und=cv2.undistortPoints(uv.reshape(-1,1,2),K,D,P=K).reshape(height,width,2)
    tex=((np.indices((7,10)).sum(0)%2)*226+14).astype("uint8")
    tex=cv2.resize(tex,(880,616),interpolation=cv2.INTER_NEAREST)
    corners=np.array([[-22,-22,0],[198,-22,0],[198,132,0],[-22,132,0]],float)
    data=dict(schema=1,clock=CLOCK,origin_ns=1_000_000_000,period_ns=50_000_000,source="synthetic",
        profiles={"front":PROFILE,"rear":dict(PROFILE,id="synthetic-1")},events=[])
    for i,r,t,_ in poses():
        dst=cv2.projectPoints(corners,r,t,K,None)[0].astype("float32")
        H=cv2.getPerspectiveTransform(np.float32([[0,0],[880,0],[880,616],[0,616]])-.5,dst)
        raw=cv2.warpPerspective(tex,H,SIZE,borderValue=248)
        distorted=cv2.remap(raw,und,None,cv2.INTER_LINEAR,borderValue=248)
        img=cv2.GaussianBlur(distorted,(3,3),.85)
        for cam,lag in (("front",0),("rear",8_000_000)):
            if cam=="rear" and i in (4,12): continue
            s=data["origin_ns"]+(i+1)*data["period_ns"]+lag
            name=f"{cam}_{i:06}.png"
            save_image(folder/name,img)
            data["events"].append(dict(camera=cam,sequence=100+i,image=name,storage="saved",
                sensor_ns=s,received_ns=s+18_000_000,copied_ns=s+20_000_000))
    write(folder/"session.json",data)


def validate(folder):
    cv2.setNumThreads(1)
    render(folder)
    data=load(folder)
    timing=audit(data)
    models={}
    result=dict(synthetic=True,timing=timing)
    for cam,profile in data["profiles"].items():
        rows,bad=detect(folder,data,cam)
        m=fit(rows,cam,profile)
        m.update(source=data["source"],undetected=bad)
        write(folder/f"{cam}.json",m)
        result[cam]=dict(found=len(rows),rms_px=m["fit_rms_px"],outer_px=m["validation"]["outer_px"],
                         fx=m["K"][0][0],k1=m["D"][0][0],reject=m["reject"])
        models[cam]=m
    times=[]
    for views,t in replay(folder,models):
        assert set(views)==set(models)
        a,b=views["front"],views["rear"]
        assert abs(b[0]-a[0]-.008)<1e-8 and abs(t-a[0]-.028)<1e-8
        assert a[1].shape==(512,800,3)
        times.append(t)
    result["replayed"]=len(times)
    assert len(times)==22
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--keep",type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        report=validate(args.keep or (Path(tmp)/"simulated"))
    print(report)
    if args.out: write(args.out,report)
