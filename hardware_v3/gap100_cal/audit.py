"""Geometry of previously fitted Q31 maps, no on-board device calls."""
from __future__ import annotations
import argparse
from pathlib import Path
from hashlib import sha256
import numpy as np
from hardware_v3.gap100.matrix import rows,table,turn
from . import grid
from .layout import NAMES,ROOT
from hardware_v3.field import session


def local(points,j):
    # World in this file means body frame, +X forward, +Y left, z=17 mm.
    x,y=points[...,0],points[...,1]
    return np.stack(((x,y),(y,-x),(-x,-y),(-y,x))[j],axis=-1)


def points():
    yield from (r for r in rows() if r["gap_mm"] in (99,100))


def registry(folders,source):
    result=[]
    for name,d in zip(NAMES,folders,strict=True):
        sol=grid.restore(d)
        model=sol["model"]
        if model["camera"]!=name or model["source"]!=source or model["reject"]:
            raise ValueError("camera order, optics or source mismatch")
        result.append(sol)
    return result


def offset_pattern():
    a=np.deg2rad(np.arange(360))
    rim=33.5*np.stack((np.cos(a),np.sin(a)),axis=1)
    # A second set probes gaps *inside* the footprint, especially a lost internal node.
    x,y=np.meshgrid(np.arange(-33,34,2),np.arange(-33,34,2))
    inside=np.c_[x.ravel(),y.ravel()]
    inside=inside[np.linalg.norm(inside,axis=1)<33.5]
    return np.vstack(([[0.,0.]],rim,inside))


def evaluate(solutions,repeats=None):
    if len(solutions)!=4 or (repeats is not None and len(repeats)!=4):
        raise ValueError("all four calibrated maps are required")
    use=list(points())
    xy=np.array([(r["x_forward_mm"],r["y_left_mm"]) for r in use])
    offsets=offset_pattern()
    coverage=[]
    entries=[dict(case_id=r["case_id"],gap_mm=r["gap_mm"],
                  x_forward_mm=r["x_forward_mm"],y_left_mm=r["y_left_mm"]) for r in use]
    for j,(cam,sol) in enumerate(zip(NAMES,solutions)):
        p=local(xy[:,None,:]+offsets[None,:,:],j)
        uv=grid.world_to_raw(sol,p.reshape(-1,2)).reshape(p.shape)
        ok=np.isfinite(uv).all(axis=2)
        coverage.append(ok)
        center=uv[:,0,:]
        repeat_delta=None
        if repeats is not None:
            trial=repeats[j]
            if (trial["model"]!=sol["model"] or
                    trial["report"]["image_sha256"]==sol["report"]["image_sha256"]):
                raise ValueError("need same lens, camera and optics but independent second frame")
            repeat_delta=np.linalg.norm(grid.raw_to_world(trial,center)-p[:,0,:],axis=1)
        for i,r in enumerate(entries):
            r[cam+"_u_px"]=round(float(center[i,0]),4) if ok[i,0] else ""
            r[cam+"_v_px"]=round(float(center[i,1]),4) if ok[i,0] else ""
            r[cam+"_sample_n"]=int(ok[i].sum())
            if repeat_delta is not None:
                d=repeat_delta[i]
                r[cam+"_repeat_mm"]=round(float(d),5) if np.isfinite(d) else ""
    masks=np.asarray(coverage)
    for i,r in enumerate(entries):
        a=masks[:,i,:]
        r.update(center=int(a[:,0].any()),single_all_samples=int(a.all(axis=1).any()),
            union_all_samples=int(a.any(axis=0).all()),
            center_views="|".join(np.asarray(NAMES)[a[:,0]]),
            all_sample_views="|".join(np.asarray(NAMES)[a.all(axis=1)]))
    summary=dict(source=solutions[0]["model"]["source"],sample_count_per_disc=len(offsets),
        scope="Static survey geometry only. No chess detector. Rim at 1 degree + 2 mm interior lattice.",
        cameras=[dict(camera=n,id=s["model"]["profile"]["id"],image_sha256=s["report"]["image_sha256"],
                  map_sha256=s["report"]["exports"]["map.npz"]) for n,s in zip(NAMES,solutions)],groups={})
    if repeats is not None:
        summary["repeat_images"]=[x["report"]["image_sha256"] for x in repeats]
    for g in (99,100):
        part=[r for r in entries if r["gap_mm"]==g]
        count={k:sum(r[k] for r in part) for k in ("center","single_all_samples","union_all_samples")}
        count["total"]=len(part)
        if repeats is not None:
            delta=[r[n+"_repeat_mm"] for r in part for n in NAMES if r[n+"_repeat_mm"]!=""]
            count["repeat_pairs"]=len(delta)
            count["repeat_missing"]=sum(r[n+"_u_px"]!="" for r in part for n in NAMES)-len(delta)
            count["repeat_max_mm"]=max(delta,default=None)
            count["repeat_p95_mm"]=round(float(np.percentile(delta,95)),5) if delta else None
        summary["groups"][str(g)]=count
    return summary,entries


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--views",nargs=4,required=True,metavar=("F","L","B","R"))
    ap.add_argument("--repeat",nargs=4,metavar=("F2","L2","B2","R2"))
    ap.add_argument("--source",choices=("pi","synthetic"),required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    solutions=registry(args.views,args.source)
    repeat=registry(args.repeat,args.source) if args.repeat else None
    summary,entries=evaluate(solutions,repeat)
    args.out.mkdir(exist_ok=False,parents=True)
    table(args.out/"probes.csv",entries)
    session.write(args.out/"support.json",summary)
    print(summary["groups"])


if __name__=="__main__":main()
