"""Nominal optical rays, static CAD occlusion and distinct 17 mm surveyed support.

Run only with the project's CAD Python. No camera, detection, GPU or field truth.
"""
from pathlib import Path
import os,sys,csv,json,math
from hashlib import sha256
import numpy as np
from shapely.geometry import Polygon,Point
from shapely import prepare
from .matrix import ROOT,rows,turn,table

HW=ROOT.parent
sys.path.insert(0,str(HW/"near"))
from geometry import read,tess,envelopes
from optics import ray,coverage,shadows
sys.path.pop(0)

DIRECTIONS=("F","L","B","R")
W,H=1920,1080
CONFIG={
 "FR":("mechanical/light/mounted.step",[(0,"F31"),(2,"B31")]),
 "N45":("near/N45_mounted.step",[(0,"N45"),(2,"B31")]),
 "D54":("near/D54_mounted.step",[(0,"F31"),(0,"D54")]),
 "Q31":("mechanical/quad/mounted.step",[(i,name+"31") for i,name in enumerate(DIRECTIONS)]),
}
CENTRES={"N45":(124.,0.,240.,45.),"D54":(137.,-47.,240.,54.),
         "F31":(116.,0.,240.,31.),"B31":(116.,0.,240.,31.),
         "L31":(139.,0.,240.,31.),"R31":(139.,0.,240.,31.)}


def region(name):
    path,view={"N45":("near45_stock.csv","front"),"D54":("stock_d54.csv","near")}.get(name,("stock_d54.csv","front"))
    with (HW/"field"/path).open(encoding="utf8") as fp:
        points=[(float(r["x_forward_mm"]),float(r["y_left_mm"])) for r in csv.DictReader(fp)
                 if r["camera"]==view and r["usage"]=="fit"]
    assert len(points)==4
    return Polygon(points)


def rot(mesh,index):
    # Inverse quarter-turn into the camera-facing axes around the chassis centre.
    if not index:return mesh
    out=mesh.copy()
    out[:,:,0],out[:,:,1]=turn(mesh[:,:,0],mesh[:,:,1],-index)
    return out


def mesh_of(part):
    v,f=tess(part)
    return v[f].astype(np.float32)


def summarize(log,ids,allrows):
    flags=("sensor","clear","within","margin10","full_roi","candidate",
           "probe_margin10","probe_full_roi","contracted_candidate")
    summary={}
    for g in (None,0,85,95,99,100,101,105,115,140):
        subset=[x["case_id"] for x in allrows if g is None or x["gap_mm"]==g]
        out={"n":len(subset)}
        out.update({label:sum(int(any(log[(case,name)][label] for name in ids))
                    for case in subset) for label in flags})
        out.update({s:sum(int(any(log[(case,name)]["within"] for name in ids))
                      for case in subset if case.startswith(s+"-")) for s in DIRECTIONS})
        summary[str(g) if g is not None else "all"]=out
    return summary


def build():
    cases=rows()
    details=[]
    summary={}
    for combo,(filename,cameras) in CONFIG.items():
        path=HW/filename
        parts=read(path)+list(envelopes().values())
        meshes=[mesh_of(q) for q in parts]
        log={}
        cfg={}
        for side,key in cameras:
            cam=CENTRES[key]
            spot=(*turn(*cam[:2],side),cam[2])
            excluded=[i for i,s in enumerate(parts) if s.isInside(spot)]
            assert len(excluded)==1,(combo,side,spot,excluded)
            mesh=rot(np.concatenate([m for j,m in enumerate(meshes) if j!=excluded[0]]),side)
            mask=shadows(mesh,cam,z=17.)
            fov,near,far=coverage(cam,17.)
            roi=region(key)
            support=fov.difference(mask)
            cropped=support.intersection(roi)
            # Only 31 degree views are changed for this sensitivity study.
            trial=Polygon([(265.,210.),(265.,-210.),(950.,-900.),(950.,900.)]) if key.endswith("31") else roi
            candidate=support.intersection(trial)
            tilted=(*cam[:3],cam[3]-1.)
            narrow=coverage(tilted,17.,hfov=98.,vfov=63.)[0]
            tight=narrow.intersection(trial).difference(mask)
            for shape in (mask,fov,roi,support,cropped,candidate,tight):prepare(shape)
            cfg[key]=dict(body_xyz_mm=spot,tilt_deg=cam[3],excluded_camera_solid=excluded[0],
                   axis_fov_from_mm=near,axis_fov_until_mm=far,polygon_mm=list(roi.exterior.coords)[:-1],
                   probe_polygon_mm=list(trial.exterior.coords)[:-1],
                   probe_occluded_mm2=round(trial.difference(support).area,4),
                   probe_contracted_loss_mm2=round(trial.difference(tight).area,4),
                   minimum_probe_corner_margin_px=round(min(min(u,W-u,v,H-v) for u,v in
                          [ray(x,y,17.,cam) for x,y in trial.exterior.coords]),3))
            for p in cases:
                x,y=turn(p["x_forward_mm"],p["y_left_mm"],-side)
                centre=Point(x,y)
                disc=centre.buffer(33.5,quad_segs=96)
                depth=(x-cam[0])*math.cos(math.radians(cam[3]))+223*math.sin(math.radians(cam[3]))
                pix=ray(x,y,17,cam) if depth>0 else (None,None)
                visible=fov.covers(centre)
                valid=support.covers(centre)
                accepted=cropped.covers(centre)
                d=centre.distance(cropped.boundary) if accepted else -centre.distance(cropped)
                def ratio(s):
                    return round(100*s.intersection(disc).area/disc.area,3) if s.intersects(disc) else 0.
                row=dict(case_id=p["case_id"],rig=combo,camera=key,
                    face_x_mm=x,face_left_mm=y,lens_forward_mm=round(x-cam[0],6),
                    lens_right_mm=round(cam[1]-y,6),optical_depth_mm=round(depth,4),
                    u_ideal_px=None if pix[0] is None else round(pix[0],3),
                    v_ideal_px=None if pix[1] is None else round(pix[1],3),
                    sensor=int(visible),clear=int(valid),within=int(accepted),
                    margin10=int(d>=10.),full_roi=int(cropped.covers(disc)),
                    signed_margin_mm=round(d,4),visible_top_pct=ratio(support),crop_top_pct=ratio(cropped),
                    candidate=int(candidate.covers(centre)),
                    probe_margin10=int(candidate.covers(centre) and centre.distance(candidate.boundary)>=10.),
                    probe_full_roi=int(candidate.covers(disc)),contracted_candidate=int(tight.covers(centre)))
                log[p["case_id"],key]=row
                details.append(row)
            print(combo,key,"ok",flush=True)
        keys=[x[1] for x in cameras]
        summary[combo]=dict(cameras=cfg,step=filename,source_sha256=sha256(path.read_bytes()).hexdigest(),
                            counts=summarize(log,keys,cases))
    table(ROOT/"rays.csv",details)
    report=dict(source="synthetic geometry only",cases=len(cases),rays=len(details),
                source_size_px=[W,H],height_mm=17.,nominal_hfov_deg=102.,nominal_vfov_deg=67.,
                mask="Modeled solids except active camera, plus 4 sonar keepouts and emergency stop. "
                     "Original near.optics shadow clipping starts at forward coordinate 147 mm.",
                summary=summary)
    (ROOT/"coverage.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    for combo,obj in summary.items():print(combo,obj["counts"]["100"])


if __name__=="__main__":build()
