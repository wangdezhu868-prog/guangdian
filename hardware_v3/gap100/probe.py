"""Compare stock 31 degree and T31 on identical, independent centre annotations.

Bench diagnostics only. This module never emits or changes live calibrations.
"""
from pathlib import Path
import argparse,csv,math
import cv2
import numpy as np
from hardware_v3.field.calibrate import lens_spec,prepare
from hardware_v3.field.session import read,write
from hardware_v3.electronics.calibrate_rig import POINTS
from vision.detect import Calibration
from .matrix import ROOT,SIDES,NAMES,turn,position,dist,table

PLANS={"stock":(0,1,2,3),"T31":(4,5,2,3)}
CHECK=(("C",95),("C",99),("C",100),("C",101),("C",105),
       ("P72",95),("M72",105),("P147",99),("M147",101),("AP15",100),("AM15",100))


def require(ok,reason):
    if not ok:raise ValueError(reason)


def layout(cam):
    i=NAMES.index(cam)
    pts=[*POINTS[:4],(265,210),(265,-210),*POINTS[4:]]
    data=[]
    for j,(u,v) in enumerate(pts):
        role="fit_stock" if j<2 else "fit_both" if j<4 else "fit_T31" if j<6 else "check_far"
        x,y=turn(u,v,i)
        data.append(dict(camera=cam,marker=str(j),usage=role,x_forward_mm=x,y_left_mm=y,z_mm=17,
                u_undist="",v_undist="",mount="31",image=""))
    for station,g in CHECK:
        p=position(SIDES[i],station,g)
        data.append(dict(camera=cam,marker=p["case_id"],usage="check_gate",x_forward_mm=p["x_forward_mm"],
             y_left_mm=p["y_left_mm"],z_mm=17,u_undist="",v_undist="",mount="31",image=""))
    return data


def compare(cam,observations,lens,index):
    rows=layout(cam)
    require(len(observations)==len(rows) and index["source"] in ("synthetic","pi") and
            index["camera"]==lens["camera"]==cam and index["lens_spec"]==lens_spec(lens)
            and index["rectified_K"]==lens["rectified_K"],"unverified view, lens or batch size")
    w,h=index["profile"]["size"]
    xy=[]
    pixels=[]
    available={p["image"] for p in index["frames"] if p["camera"]==cam}
    for expected,r in zip(rows,observations):
        check_keys=("camera","marker","usage","mount")
        axes=("x_forward_mm","y_left_mm","z_mm")
        require(all(str(expected[k])==str(r[k]) for k in check_keys) and
                all(abs(float(expected[k])-float(r[k]))<.000001 for k in axes) and
                r["image"] in available,"wrong frame or target")
        x,y=float(r["x_forward_mm"]),float(r["y_left_mm"])
        xy.append([x,-y])
        u,v=float(r["u_undist"]),float(r["v_undist"])
        require(0<=u<w and 0<=v<h,"point outside image")
        pixels.append([u,v])
    require(len({(r["image"],str(r["u_undist"]),str(r["v_undist"])) for r in observations})==len(rows),
            "repeated annotation")
    uv=np.asarray(pixels,np.float32)
    real=np.asarray(xy,np.float32)
    mapx,mapy=prepare(dict(profiles={cam:index["profile"]},source=index["source"]),cam,lens)
    inner=(mapx>=0)&(mapx<w-1)&(mapy>=0)&(mapy<h-1)
    out={}
    for name,indices in PLANS.items():
        cfg=dict(frame="robot",image_size_px=[w,h],image_points=uv[list(indices)].tolist(),
                 plane_points_mm=real[list(indices)].tolist(),pixels_per_mm=1.)
        c=Calibration(cfg)
        used=np.zeros((h,w),np.uint8)
        cv2.fillConvexPoly(used,np.rint(c.source).astype(np.int32),1)
        clipped=int(np.sum((used==1)&~inner))
        table_rows=[]
        for j in range(6,len(rows)):
            truth=real[j]
            truth_dist=cv2.pointPolygonTest(np.float32(cfg["plane_points_mm"]),tuple(map(float,truth)),True)
            measured_dist=cv2.pointPolygonTest(c.source,tuple(map(float,uv[j])),True)
            hit=bool(truth_dist>=0 and measured_dist>=0)
            rec=dict(marker=rows[j]["marker"],group=rows[j]["usage"],inside=hit,
                     plane_support_mm=truth_dist,pixel_support=measured_dist,xy_error_mm=None,gap_error_mm=None)
            if hit:
                xy=cv2.perspectiveTransform(uv[j:j+1,None],c.transform)[0,0]/c.scale+c.minimum
                rec.update(x_forward_mm=float(xy[0]),y_left_mm=float(-xy[1]),
                    xy_error_mm=float(np.linalg.norm(xy-truth)),gap_error_mm=dist(*xy)-dist(*truth))
            table_rows.append(rec)
        near=[v for v in table_rows if v["group"]=="check_gate"]
        usable=[r["xy_error_mm"] for r in table_rows if r["inside"]]
        gap=[abs(v["gap_error_mm"]) for v in near if v["inside"]]
        out[name]=dict(mask_clipped_px=clipped,near_covered=len(gap),near_total=len(near),
            usable=len(usable),max_abs_near_gap_mm=max(gap,default=None),max_xy_mm=max(usable,default=None),
            passes_10mm_all=bool(clipped==0 and len(usable)==len(table_rows) and max(usable)<=10.),
            checks=table_rows)
    return dict(camera=cam,source=index["source"],bench_only=True,autodeploy=False,summary=out)


def synthetic(cam,noise=0.,seed=5):
    i=NAMES.index(cam)
    obs=layout(cam)
    fx=960./math.tan(math.radians(51.))
    fy=540./math.tan(math.radians(33.5))
    a=math.radians(31.)
    origin=139. if i%2 else 116.
    K=[[fx,0.,960.],[0.,fy,540.],[0.,0.,1.]]
    profile=dict(id="test_"+cam,size=[1920,1080],optics="synthetic")
    lens=dict(source="synthetic",profile=profile,model="pinhole",K=K,D=[0.]*5,rectified_K=K,
              reject=[],camera=cam)
    index=dict(source="synthetic",camera=cam,profile=profile,rectified_K=K,lens_spec=lens_spec(lens),frames=[])
    rng=np.random.default_rng(seed)
    for j,r in enumerate(obs):
        u,v=turn(r["x_forward_mm"],r["y_left_mm"],-i)
        x=u-origin
        z=x*math.cos(a)+223*math.sin(a)
        r.update(u_undist=960.-fx*v/z+rng.normal(0.,noise),
                 v_undist=540.+fy*(223.*math.cos(a)-x*math.sin(a))/z+rng.normal(0.,noise),
                 image=f"{cam}_{j}.png")
        index["frames"].append(dict(camera=cam,image=r["image"]))
    return obs,lens,index


if __name__=="__main__":
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("template","check","example"))
    p.add_argument("--camera",choices=NAMES,default="front")
    for path in ("csv","lens","rect"):p.add_argument("--"+path,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    if a.action=="template":table(a.out,layout(a.camera))
    elif a.action=="example":
        write(a.out,{cam:compare(cam,*synthetic(cam,.5)) for cam in NAMES})
    else:
        if not all((a.csv,a.lens,a.rect)):p.error("supply --csv --lens --rect")
        with a.csv.open(encoding="utf-8-sig",newline="") as stream:marks=list(csv.DictReader(stream))
        result=compare(a.camera,marks,read(a.lens),read(a.rect/a.camera/"index.json"))
        write(a.out,result)
        for k,r in result["summary"].items():
            print(k,r["near_covered"],r["max_abs_near_gap_mm"],"clipped pixels",r["mask_clipped_px"])
