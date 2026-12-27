"""Read-only Q31 calibration. This module never opens a camera or a motor device."""
from __future__ import annotations
import argparse
from pathlib import Path
from hashlib import sha256
import numpy as np
import cv2
from hardware_v3.field import session,calibrate
from .layout import (ROOT,NAMES,anchors,corners,checks,dots,family,triangles,TILE_N,TILE_Y)
from .marks import dictionary


def project(pts,H):
    pts=np.asarray(pts,float).reshape(-1,2)
    a=np.c_[pts,np.ones(len(pts))]@H.T
    if not np.all(np.isfinite(a)) or np.min(abs(a[:,2]))<1e-8:
        raise ValueError("singular projection")
    return a[:,:2]/a[:,2:3]


def raw(model,uv):
    """Original sensor coordinate, without clipping against the rectified canvas."""
    K,D,P=calibrate.matrices(model)
    xy=project(uv,np.linalg.inv(P))
    p=np.c_[xy,np.ones(len(xy))].reshape(-1,1,3)
    fn=cv2.fisheye.projectPoints if model["model"]=="fisheye" else cv2.projectPoints
    return fn(p,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)


def locate_anchors(gray,model,kind):
    params=cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize=3
    det=cv2.aruco.ArucoDetector(dictionary(),params)
    boxes,ids,_=det.detectMarkers(gray)
    if ids is None or len(ids)!=8 or set(ids.flatten())!=set(anchors(kind)):
        raise ValueError("expected exactly 8 Q31 anchors, correct board pair, no duplicate or other ID")
    pts=np.vstack([corners(anchors(kind)[int(i)]) for i in ids.flatten()])
    uv=np.vstack(boxes).reshape(-1,2).astype(float)
    rect=calibrate.rectify_pixels(model,uv)
    H,_=cv2.findHomography(pts,rect,0)
    if H is None:raise ValueError("anchor geometry")
    err=np.linalg.norm(raw(model,project(pts,H))-uv,axis=1)
    a,b,c=raw(model,project([[270.,0],[320.,0],[270.,50.]],H))
    if np.max(err)>5. or b[1]>=a[1] or c[0]>=a[0]:
        raise ValueError("anchor ordering, orientation, splice or optics")
    return H,float(err.max())


def locate_dots(gray,model,H,xy):
    h,w=gray.shape
    _,bw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    _,_,stats,centers=cv2.connectedComponentsWithStats(bw,connectivity=8)
    l,t,a,b,area=stats.T
    good=(l>=1)&(t>=1)&(l+a<w-1)&(t+b<h-1)&(area>=6)&(area<=260)&(a>=2)&(b>=2)
    good&=(area>=a*b*.42)&(a<=3*b)&(b<=3*a)
    candidates=centers[good]
    pred=raw(model,project(xy,H))
    if not len(candidates):raise ValueError("no full dots")
    d=np.linalg.norm(candidates[None,:,:]-pred[:,None,:],axis=2)
    hit=(d<6.)
    # Suppress ambiguous neighbours and one-to-many associations.
    keep=(hit.sum(axis=1)==1)&(hit.sum(axis=0)[d.argmin(axis=1)]==1)
    found=candidates[np.argmin(d,axis=1)]
    return found,keep


def affine_field(q,a,b,cells):
    """Linear correction in ground-plane space, supporting complete triangles only."""
    q=np.asarray(q,float).reshape(-1,2)
    out=np.full_like(q,np.nan)
    for ids in cells:
        src=a[ids]
        lo=src.min(axis=0)-1e-7
        hi=src.max(axis=0)+1e-7
        subset=np.flatnonzero((q[:,0]>=lo[0])&(q[:,0]<=hi[0])&(q[:,1]>=lo[1])&(q[:,1]<=hi[1]))
        if not len(subset):continue
        w=(q[subset]-src[0])@np.linalg.inv(src[1:]-src[0])
        select=(w.min(axis=1)>=-1e-7)&(w.sum(axis=1)<=1.+1e-7)
        dst=b[ids]
        out[subset[select]]=dst[0]+w[select]@(dst[1:]-dst[0])
    return out


def fit(im,model):
    if model["camera"] not in NAMES or model["reject"] or model["model"] not in ("pinhole","fisheye"):
        raise ValueError("Q31 lens required")
    if im.shape[1::-1]!=tuple(model["profile"]["size"]):raise ValueError("wrong native resolution")
    kind=family(model["camera"])
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    anchor,anchor_err=locate_anchors(gray,model,kind)
    p,q=dots(kind),checks(kind)
    got,keep=locate_dots(gray,model,anchor,np.vstack([p,q]))
    n=len(p)
    usable,hold=keep[:n],keep[n:]
    if min((usable&(p[:,1]*sign>0.)).sum() for sign in (-1,1))<16:
        raise ValueError("insufficient complete fit nodes on one leaf")
    observed=got[:n][usable]
    rect=calibrate.rectify_pixels(model,observed)
    H,_=cv2.findHomography(p[usable],rect,0)
    if H is None:raise ValueError("invalid fit")
    measured=p.copy()
    measured[usable]=project(rect,np.linalg.inv(H))
    delta=np.linalg.norm(measured[usable]-p[usable],axis=1)
    inverse=np.linalg.norm(raw(model,rect)-observed,axis=1)
    if max(inverse)>.75 or max(delta)>1.5:raise ValueError("optics residual or splice failed")
    cells=triangles(kind)
    cells=cells[usable[cells].all(axis=1)]
    for ids in cells:
        J=np.linalg.inv(p[ids[1:]]-p[ids[0]])@(measured[ids[1:]]-measured[ids[0]])
        if not .65<np.linalg.det(J)<1.35:raise ValueError("unreliable cell")
    if hold.sum()<10:raise ValueError("too few holdouts in frame")
    base=project(calibrate.rectify_pixels(model,got[n:][hold]),np.linalg.inv(H))
    fixed=affine_field(base,measured,p,cells)
    ok=np.isfinite(fixed).all(axis=1)
    if min((ok&(q[hold,1]*sign>0.)).sum() for sign in (-1,1))<5:
        raise ValueError("too few independent holdouts inside valid triangles")
    raw_delta=np.linalg.norm(base[ok]-q[hold][ok],axis=1)
    final_delta=np.linalg.norm(fixed[ok]-q[hold][ok],axis=1)
    stats=lambda z:{"n":int(len(z)),"median_mm":float(np.median(z)),
                    "p95_mm":float(np.percentile(z,95.)),"max_mm":float(np.max(z))}
    if max(final_delta)>1.25 or np.percentile(final_delta,95)>.8:
        raise ValueError("holdout failed; inspect optics, calibration, print and flatness")
    report=dict(board=kind,camera=model["camera"],source=model["source"],profile=model["profile"],
             support="surveyed points only at z=17 mm",anchor_max_px=anchor_err,
             native_roundtrip_max_px=float(inverse.max()),n_fit=int(usable.sum()),n_cells=len(cells),
             missing_fit=np.flatnonzero(~usable).tolist(),fit_global=stats(delta),
             held_global=stats(raw_delta),held_grid=stats(final_delta),
             held_ids=np.flatnonzero(hold)[ok].tolist(),
             held_raw_uv=got[n:][hold][ok].tolist(),held_grid_mm=final_delta.tolist(),
             fit_raw_uv=got[:n][usable].tolist())
    return dict(model=model,H=H,nominal=p,measured=measured,cells=cells,report=report)


def world_to_raw(solution,q):
    pts=affine_field(q,solution["nominal"],solution["measured"],solution["cells"])
    ok=np.isfinite(pts).all(axis=1)
    out=np.full_like(pts,np.nan)
    if ok.any():
        model=solution["model"]
        uv=raw(model,project(pts[ok],solution["H"]))
        drift=np.linalg.norm(calibrate.rectify_pixels(model,uv)-project(pts[ok],solution["H"]),axis=1)
        good=(uv>=1.).all(axis=1)&(uv<np.asarray(model["profile"]["size"])-2).all(axis=1)&(drift<=.75)
        out[np.flatnonzero(ok)[good]]=uv[good]
    return out


def raw_to_world(solution,uv):
    model=solution["model"]
    uv=np.asarray(uv,float).reshape(-1,2)
    valid=(uv>=1.).all(axis=1)&(uv<np.asarray(model["profile"]["size"])-2).all(axis=1)
    out=np.full_like(uv,np.nan)
    if valid.any():
        rp=calibrate.rectify_pixels(model,uv[valid])
        p=project(rp,np.linalg.inv(solution["H"]))
        r=affine_field(p,solution["measured"],solution["nominal"],solution["cells"])
        r[np.linalg.norm(raw(model,rp)-uv[valid],axis=1)>.75]=np.nan
        out[valid]=r
    return out


def maps(solution):
    # 0.5 mm pixel grid, local +n right and +tangent up.
    values=np.arange(TILE_N[0],TILE_N[1]+.25,.5)
    cross=np.arange(TILE_Y[1],TILE_Y[0]-.25,-.5)
    x,y=np.meshgrid(values,cross)
    uv=world_to_raw(solution,np.c_[x.ravel(),y.ravel()]).reshape(x.shape+(2,))
    valid=np.isfinite(uv).all(axis=2)
    uv[~valid]=-1.
    return dict(uv=uv.astype("f4"),valid=valid,normal_mm=values,left_mm=cross)


def render(image,m):
    view=cv2.remap(image,np.ascontiguousarray(m["uv"]),None,cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_CONSTANT,borderValue=(127,127,127))
    view[~m["valid"]]=127
    return view


def from_session(folder,lens,name,out):
    model=session.read(lens)
    data=session.load(folder)
    cam=model["camera"]
    calibrate.prepare(data,cam,model)
    row=[e for e in session.saved(data,cam) if e["image"]==name]
    if len(row)!=1:raise ValueError("require unique relative saved image name")
    path=Path(folder)/name
    im=session.load_image(path,model["profile"]["size"])
    result=fit(im,model)
    m=maps(result)
    rep=result["report"]
    rep.update(image=name,sensor_ns=row[0]["sensor_ns"],
               image_sha256=sha256(path.read_bytes()).hexdigest(),
               lens_sha256=sha256(Path(lens).read_bytes()).hexdigest(),
               targets_sha256=sha256((ROOT/"targets.csv").read_bytes()).hexdigest(),
               cells_sha256=sha256((ROOT/"cells.json").read_bytes()).hexdigest())
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    session.write(out/"lens.json",model)
    np.savez_compressed(out/"map.npz",**m,**{k:result[k] for k in ("nominal","measured","H","cells")})
    session.save_image(out/"survey.png",render(im,m))
    rep["exports"]={k:sha256((out/k).read_bytes()).hexdigest() for k in ("map.npz","lens.json","survey.png")}
    session.write(out/"audit.json",rep)
    print(rep["camera"],rep["n_fit"],rep["held_grid"])


def restore(folder):
    path=Path(folder)
    data=session.read(path/"audit.json")
    for key in ("map.npz","lens.json","survey.png"):
        if data["exports"][key]!=sha256((path/key).read_bytes()).hexdigest():
            raise ValueError("inconsistent calibration export")
    for filename in ("targets","cells"):
        if data[filename+"_sha256"]!=sha256((ROOT/(filename+(".csv" if filename=="targets" else ".json"))).read_bytes()).hexdigest():
            raise ValueError("template changed")
    model=session.read(path/"lens.json")
    if data["camera"]!=model["camera"] or data["profile"]!=model["profile"] or data["source"]!=model["source"]:
        raise ValueError("invalid report")
    with np.load(path/"map.npz",allow_pickle=False) as z:
        return dict(model=model,report=data,**dict(z))


if __name__=="__main__":
    cv2.setNumThreads(1)
    ap=argparse.ArgumentParser()
    for k in ("session","lens","image","out"):ap.add_argument("--"+k,required=True)
    a=ap.parse_args()
    from_session(a.session,a.lens,a.image,a.out)
