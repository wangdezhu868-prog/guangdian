"""Train intrinsics on raw board images and check disjoint frames."""
from pathlib import Path
import argparse
import numpy as np
import cv2
from .session import read,write,load,load_image,save_image,saved,quant,pairs,STALE_NS

PATTERN=(9,6)
GRID=np.mgrid[:9,:6].T.reshape(-1,2)
CORE=(np.abs(GRID[:,0]-4)<=2)&(np.abs(GRID[:,1]-2.5)<=1.5)


def board(square):
    if not 5<=square<=100: raise ValueError("square side in mm")
    return np.column_stack((GRID*square,np.zeros(len(GRID)))).astype(float)


def matrices(model):
    return [np.asarray(model[k],float) for k in ("K","D","rectified_K")]


def mappings(model):
    size=tuple(model["profile"]["size"])
    K,D,P=matrices(model)
    fn=cv2.fisheye.initUndistortRectifyMap if model["model"]=="fisheye" else cv2.initUndistortRectifyMap
    return fn(K,D,np.eye(3),P,size,cv2.CV_32FC1)


def rectify_pixels(model,uv):
    K,D,P=matrices(model)
    fn=cv2.fisheye.undistortPoints if model["model"]=="fisheye" else cv2.undistortPoints
    return fn(np.array(uv,float).reshape(-1,1,2),K,D,P=P).reshape(-1,2)


def detect(root,obj,cam):
    good=[]; bad=[]
    for e in saved(obj,cam):
        im=load_image(Path(root)/e["image"],obj["profiles"][cam]["size"])
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        ok,p=cv2.findChessboardCornersSB(gray,PATTERN,flags=0)
        if not ok:
            ok,p=cv2.findChessboardCornersSB(gray,PATTERN,flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok and np.isfinite(p).all():
            good.append((e["image"],p.reshape(-1,2).astype(float)))
        else: bad.append(e["image"])
    return good,bad


def holdout(model,rows,xyz):
    K,D,P=matrices(model)
    fish=model["model"]=="fisheye"
    outer=[]; per_frame={}
    for name,uv in rows:
        aligned=rectify_pixels(model,uv)
        ok,r,t=cv2.solvePnP(xyz[CORE],aligned[CORE],P,None)
        if not ok or t[2,0]<=0: raise ValueError("invalid board pose")
        fn=cv2.fisheye.projectPoints if fish else cv2.projectPoints
        pred=fn(xyz[~CORE].reshape(-1,1,3),r,t,K,D)[0].reshape(-1,2)
        err=np.linalg.norm(pred-uv[~CORE],axis=1)
        if not np.isfinite(err).all(): raise ValueError("unstable projection")
        outer.extend(err)
        per_frame[name]=quant(err)
    return dict(outer_px=quant(outer),frames=per_frame)


def fit(rows,cam,profile,square=22.,kind="pinhole",reference=None):
    if kind not in ("fisheye","pinhole"): raise ValueError("camera model")
    if len(rows)<16: raise ValueError(f"{len(rows)} usable boards, need 16 or more")
    train=[r for i,r in enumerate(rows) if i%4!=3]
    test=rows[3::4]
    xyz=board(square)
    size=tuple(profile["size"])
    uv=[x[1] for x in train]
    data=np.vstack(uv)
    span=np.ptp(data,axis=0)/size
    if min(span)<.55: raise ValueError(f"poor image coverage {span}")
    if kind=="pinhole":
        rms,K,D,rs,_=cv2.calibrateCamera([xyz.astype("float32")]*len(train),
                [v.astype("float32") for v in uv],size,None,None)
        P=cv2.getOptimalNewCameraMatrix(K,D,size,0.,size)[0]
    else:
        fish=cv2.fisheye
        opts=fish if hasattr(fish,"CALIB_RECOMPUTE_EXTRINSIC") else cv2
        flags=opts.CALIB_RECOMPUTE_EXTRINSIC|opts.CALIB_CHECK_COND|opts.CALIB_FIX_SKEW
        rms,K,D,rs,_=fish.calibrate([xyz.reshape(1,-1,3)]*len(train),
            [p.reshape(1,-1,2) for p in uv],size,None,None,flags=flags)
        P=fish.estimateNewCameraMatrixForUndistortRectify(K,D,size,np.eye(3),balance=0.)
    normals=np.stack([cv2.Rodrigues(r)[0][:,2] for r in rs])
    variation=np.std(normals[:,:2],axis=0)
    if not np.isfinite(np.r_[rms,K.ravel(),P.ravel(),D.ravel(),variation]).all():
        raise ValueError("nonfinite calibration")
    result=dict(schema=1,camera=cam,profile=profile,model=kind,grid=list(PATTERN),square_mm=square,
        K=K.tolist(),D=D.reshape(-1,1).tolist(),rectified_K=P.tolist(),fit_rms_px=float(rms),
        fit_images=[k for k,_ in train],span=span.tolist(),tilt_std=variation.tolist())
    result["validation"]=holdout(result,test,xyz)
    if reference is not None:
        if reference["camera"]!=cam or any(profile.get(k)!=reference["profile"].get(k)
            for k in set(profile)|set(reference["profile"]) if k!="optics"):
            raise ValueError("reference sensor, crop and focus must match")
        result["reference_optics"]=reference["profile"]["optics"]
        result["reference_on_same_holdout"]=holdout(reference,test,xyz)
    x,y=mappings(result)
    valid=(x>=0)&(x<size[0]-1)&(y>=0)&(y<size[1]-1)
    det=np.diff(x,axis=1)[:-1]*np.diff(y,axis=0)[:,:-1]-np.diff(y,axis=1)[:-1]*np.diff(x,axis=0)[:,:-1]
    result["valid_area"]=float(valid.mean())
    result["foldover_pixels"]=int(np.count_nonzero(~np.isfinite(det)|(det<=0)))
    tests={"rms":rms<=1., "outer":result["validation"]["outer_px"]["p95"]<=2.,
           "map_domain":result["valid_area"]>=.94,"no_foldover":result["foldover_pixels"]==0,
           "tilted_both_axes":min(variation)>=.06,
           "positive_focal":min(K[0,0],K[1,1],P[0,0],P[1,1])>0}
    result["reject"]=[k for k,v in tests.items() if not v]
    return result


def prepare(obj,cam,model):
    if (model["camera"]!=cam or model["profile"]!=obj["profiles"][cam]
            or model["source"]!=obj["source"] or model["reject"]):
        raise ValueError(f"{cam}: wrong optics, unverified calibration or simulated/real mix")
    return mappings(model)


def lens_spec(model):
    return {key:model[key] for key in ("model","K","D","rectified_K")}


def frame(folder,obj,e,maps):
    cam=e["camera"]
    im=load_image(Path(folder)/e["image"],obj["profiles"][cam]["size"])
    return cv2.remap(im,*maps,cv2.INTER_LINEAR)


def replay(folder,models):
    """Yield rectified CameraStack.infer input and original copy-ready time.
    The second value is not inference completion time. No commands generated.
    """
    obj=load(folder)
    if not 1<=len(models)<=2: raise ValueError("one or two models")
    remaps={k:prepare(obj,k,m) for k,m in models.items()}
    streams=[saved(obj,k) for k in models]
    from .session import skew_limit
    groups=pairs(*streams,limit=skew_limit(obj)) if len(streams)==2 else zip(*streams)
    for group in groups:
        ready=max(e["copied_ns"] for e in group)
        if ready-min(e["sensor_ns"] for e in group)>=STALE_NS: continue
        frames={e["camera"]:((e["sensor_ns"]-obj["origin_ns"])/1e9,
                frame(folder,obj,e,remaps[e["camera"]])) for e in group}
        yield frames,(ready-obj["origin_ns"])/1e9


def export(folder,obj,cam,model,dst):
    maps=prepare(obj,cam,model)
    samples=saved(obj,cam)
    if not samples: raise ValueError("no stored images")
    dst.mkdir(parents=True,exist_ok=False)
    for e in samples:
        save_image(dst/Path(e["image"]).name,frame(folder,obj,e,maps))
    write(dst/"index.json",dict(profile=model["profile"],camera=cam,source=obj["source"],lens_spec=lens_spec(model),
        origin_ns=obj["origin_ns"],frames=samples,rectified_K=model["rectified_K"]))


if __name__=="__main__":
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["fit","export"])
    p.add_argument("folder",type=Path)
    p.add_argument("camera")
    p.add_argument("model",type=Path)
    p.add_argument("--square-mm",type=float,default=22.)
    p.add_argument("--kind",choices=["pinhole","fisheye"],default="pinhole")
    p.add_argument("--reference",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    obj=load(a.folder)
    if a.action=="fit":
        good,bad=detect(a.folder,obj,a.camera)
        ref=read(a.reference) if a.reference else None
        if ref and (ref["source"]!=obj["source"] or ref["reject"]): p.error("invalid reference")
        model=fit(good,a.camera,obj["profiles"][a.camera],a.square_mm,a.kind,ref)
        model.update(source=obj["source"],undetected=bad)
        write(a.model,model)
        print(len(good),"detected",len(bad),"missed",model["validation"]["outer_px"],model["reject"])
        if model["reject"]: raise SystemExit(2)
    else:
        if a.out is None: p.error("--out NEW_FOLDER required")
        export(a.folder,obj,a.camera,read(a.model),a.out)
