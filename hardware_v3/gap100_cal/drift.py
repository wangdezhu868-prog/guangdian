"""Perturb extrinsics after a nominal survey. No change to camera count, crop or thresholds."""
import math,json
import numpy as np
from .layout import ROOT,NAMES,family
from . import dryrun,audit,grid
from hardware_v3.gap100.matrix import table
from hardware_v3.field.session import quant

# outward shift, tangent left, h increase, pitch down change, yaw toward left
SCENES={"nominal":[0,0,0,0,0],"n+1":[1,0,0,0,0],"left+1":[0,1,0,0,0],"h+1":[0,0,1,0,0],
        "h+3":[0,0,3,0,0],"h-3":[0,0,-3,0,0],"down0.1":[0,0,0,.1,0],
        "up0.1":[0,0,0,-.1,0],"down0.5":[0,0,0,.5,0],"up0.5":[0,0,0,-.5,0],
        "down1":[0,0,0,1,0],"up1":[0,0,0,-1,0],"yaw0.5":[0,0,0,0,.5],
        "yaw-0.5":[0,0,0,0,-.5],"combined":[1,1,2,.5,-.5]}


def forward(cam,pose,xy):
    u,v,z,pitch,yaw=pose
    l,r=np.deg2rad([31.+pitch,yaw])
    x,y=(xy-np.array([(116. if family(cam)=="FB" else 139.)+u,v])).T
    n,t=x*np.cos(r)+y*np.sin(r),y*np.cos(r)-x*np.sin(r)
    zc=(223.+z)*np.sin(l)+n*np.cos(l)
    a=(223.+z)*np.cos(l)-n*np.sin(l)
    return grid.project(np.c_[-t/zc,a/zc],dryrun.intrinsics(102,67))


def build():
    grid.cv2.setNumThreads(1)
    cases=list(audit.points())
    xy=np.array([[r["x_forward_mm"],r["y_left_mm"]] for r in cases])
    setups=[]
    for j,cam in enumerate(NAMES):
        im,lens,_=dryrun.scene(cam,use_pdf=True)
        state=grid.fit(im,lens)
        local=audit.local(xy,j)
        uv=grid.world_to_raw(state,local)
        margin=np.nan_to_num(np.min(np.minimum(uv,[1919.,1079.]-uv),axis=1),nan=-1.)
        setups.append((state,local,margin))
    chosen=np.argmax([s[2] for s in setups],axis=0)
    assert min(np.max([s[2] for s in setups],axis=0))>0
    details=[]
    report={}
    for name,pose in SCENES.items():
        estimated=np.full_like(xy,np.nan)
        for j,cam in enumerate(NAMES):
            sol,p,_=setups[j]
            where=(chosen==j)
            observed=forward(cam,pose,p[where])
            estimated[where]=audit.local(grid.raw_to_world(sol,observed),(-j)%4)
        dist=np.linalg.norm(np.maximum(abs(estimated)-147.,0.),axis=1)-33.5
        report[name]={}
        for g in (99,100):
            selected=np.asarray([r["gap_mm"]==g for r in cases])
            ok=selected&np.isfinite(dist)
            e=dist[ok]-g
            report[name][str(g)]=dict(used=int(sum(ok)),outside=int(sum(selected&~ok)),
                gap_abs_mm=quant(abs(e)),gap_bias_mm=round(float(e.mean()),4),
                strict_lt100=int((dist[ok]<100).sum()),
                interval_overlaps_100_if_1mm_error=int((abs(dist[ok]-100.)<=1.).sum()))
        for i,r in enumerate(cases):
            details.append(dict(scene=name,case_id=r["case_id"],gap_mm=r["gap_mm"],camera=NAMES[chosen[i]],
                  returned=int(np.isfinite(dist[i])),gap_est_mm=round(float(dist[i]),5) if np.isfinite(dist[i]) else ""))
    table(ROOT/"drift.csv",details)
    (ROOT/"drift.json").write_text(json.dumps(dict(source="synthetic frozen nominal calibration",
        units=["n_mm","left_mm","camera_height_mm","pitch_down_deg","yaw_left_deg"],
        poses=SCENES,groups=report),indent=2)+"\n",encoding="utf8")
    for name,r in report.items():
        print(name,[(o["used"],o["strict_lt100"],o["gap_abs_mm"]["p95"]) for o in r.values()])


if __name__=="__main__":build()
