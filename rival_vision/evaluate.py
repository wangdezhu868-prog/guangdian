"""Honest pixel-to-mm tests with known synthetic calibration, no real footage."""
import argparse
from time import perf_counter
from hashlib import sha256
import json
import cv2
import numpy as np
from .infer import GroundDetector
from .scenes import ROOT,OUT,W,H,intrinsics,scene


def inverse(uv,label):
    m=intrinsics(*label[10:13])[:,[0,1,3]]
    pt=np.linalg.solve(m,np.r_[uv,1])
    return pt[:2]/pt[2] if pt[2]>0 else np.array([1e6,1e6])


def save(p,data):
    p.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")


def stats(arr,cut):
    positive,distance,score,error,pixel,present=arr.T
    hit=score>=cut
    valid=(positive>0)
    fine=hit & valid & (error<=150.)
    return dict(n=len(arr),admissible=int(valid.sum()),called=int(hit.sum()),
                empty_n=int((present==0).sum()),empty_fp=int((hit&(present==0)).sum()),
                clipped_n=int(((present==1)&~valid).sum()),
                clipped_called=int((hit&~valid&(present>0)).sum()),
                in_frame_called=int((hit&valid).sum()),good=int(fine.sum()),
                precision=float(fine.sum()/max(1,hit.sum())),recall=float(fine.sum()/max(1,valid.sum())),
                error_mm=np.percentile(error[hit&valid],[50,90,95]).tolist() if (hit&valid).any() else None,
                error_px=np.percentile(pixel[hit&valid],[50,90,95]).tolist() if (hit&valid).any() else None)


def evaluate(label,det):
    with np.load(ROOT/"cache"/(label+".npz")) as data:
        imgs,tags=data["images"],data["labels"]
    rows=[]
    times=[]
    for j,(im,k) in enumerate(zip(imgs,tags)):
        start=perf_counter()
        res=det.detect(im,"front",j*.1)
        times.append((perf_counter()-start)*1000)
        true=k[8:10]
        if res:
            uv=np.array(res[0]["contact_uv"])
            err=float(np.linalg.norm(inverse(uv,k)-true))
            pixel=float(np.linalg.norm(uv-k[1:3]))
            score=res[0]["confidence"]
        else:score=0.;err=pixel=-1.
        rows.append((k[0],np.linalg.norm(true),score,err,pixel,k[7]))
    return np.array(rows),np.percentile(times[12:],[50,95,99]).tolist()


def run(name):
    cv2.setNumThreads(1)
    dest=OUT/name
    fit=json.loads((dest/"fit.json").read_text("utf8"))
    assert all(sha256((ROOT/f).read_bytes()).hexdigest()==fit["hashes"][f] for f in ("train.py","scenes.py"))
    detector=GroundDetector(dest,threshold=.01)
    va,_=evaluate("mixval" if name=="v2" else "val",detector)
    # Prefer 85% precision within 150 mm. Rank by harmonic mean if the target
    # cannot be met. All choices made on the validation split.
    grid=[(i/100,stats(va,i/100)) for i in range(30,96,5)]
    def rank(t):
        _,s=t
        p,r=s["precision"],s["recall"]
        return (int(p>=.85 and s["called"]>=25),2*p*r/max(1e-9,p+r))
    threshold=max(grid,key=rank)[0]
    save(dest/"threshold.json",dict(model=fit["hashes"]["foot.onnx"],score=threshold,grid=grid))
    result=dict(criterion="Valid full silhouette and ground centre error <=150mm",score=threshold,
                val=stats(va,threshold))
    for label in ("test","novel"):
        rows,times=evaluate(label,detector)
        np.save(dest/(label+"_errors.npy"),rows,allow_pickle=False)
        report=dict(all=stats(rows,threshold),tick_ms=times)
        for near,far in ((0,650),(650,1200),(1200,1800),(1800,4000)):
            report[str(near)+"_"+str(far)]=stats(rows[(rows[:,1]>=near)&(rows[:,1]<far)],threshold)
        result[label]=report
        print(label,report["all"],times)
    save(dest/"results.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",default="v1")
    run(p.parse_args().run)
