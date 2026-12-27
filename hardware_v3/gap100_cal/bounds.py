"""Compare physical ray support, multi-view union and in-survey support at chess-top height."""
from __future__ import annotations
import csv,math,json
from hashlib import sha256
import numpy as np
from shapely.geometry import Polygon,Point,shape,box
from shapely.affinity import rotate
from shapely import union_all
from hardware_v3.gap100.matrix import rows,table
from .layout import ROOT,dots,triangles

SCENES={
    "nominal":(0.,102.,67.,0.),
    "tilt_down_1":(1.,102.,67.,0.),
    "tilt_down_2":(2.,102.,67.,0.),
    "tilt_up_1":(-1.,102.,67.,0.),
    "tilt_up_2":(-2.,102.,67.,0.),
    "yaw_left_1":(0.,102.,67.,1.),
    "yaw_right_2":(0.,102.,67.,-2.),
    "crop":(0.,98.,63.,0.),
    "crop_up_1":(-1.,98.,63.,0.),
    "crop_up_2":(-2.,98.,63.,0.),
    "crop_up_2_yaw_2":(-2.,98.,63.,2.),
}
SHADOW=json.loads((ROOT/"shadow.json").read_text(encoding="utf8"))
CASES=[r for r in rows() if r["gap_mm"] in (99,100)]
VIEWS=("F31","L31","B31","R31")
ZONE=box(147,-350,390,350)


def fov(cx,delta=0,hf=102.,vf=67.,yaw=0.):
    p=math.radians(31+delta)
    y=math.radians(yaw)
    points=[]
    for sign,n in ((1,223/math.tan(p+math.radians(vf/2))),
                   (-1,223/math.tan(p+math.radians(vf/2))),(-1,800),(1,800)):
        v=sign*math.tan(math.radians(hf/2))*(n*math.cos(p)+223*math.sin(p))
        points.append((cx+n*math.cos(y)-v*math.sin(y),v*math.cos(y)+n*math.sin(y)))
    return Polygon(points).intersection(ZONE)


def mesh_mask(kind,optical):
    points=dots(kind)
    # A 2 mm dot and an extra 0.25 mm around it must be visible.
    ok=np.array([optical.covers(Point(p)) and Point(p).distance(optical.boundary)>=1.25 for p in points])
    cells=triangles(kind)
    regions=[Polygon(points[face]) for face in cells if ok[face].all()]
    return union_all(regions).intersection(optical),int(ok.sum()),len(regions)


def masks(scene):
    options={k:[] for k in ("rays","cad","stock","T31","mesh")}
    counts=[]
    for j,key in enumerate(VIEWS):
        k="LR" if j%2 else "FB"
        raw=fov(139 if j%2 else 116,*scene)
        shadow=shape(SHADOW["views"][key]["mask"])
        clear=raw.difference(shadow)
        old=Polygon([(280,250),(280,-250),(950,-900),(950,900)])
        t31=Polygon([(265,210),(265,-210),(950,-900),(950,900)])
        mesh,seen,active=mesh_mask(k,clear)
        counts.append(dict(camera=key,visible_nodes=seen,cells=active))
        for name,area in zip(options,(raw,clear,clear.intersection(old),clear.intersection(t31),mesh)):
            options[name].append(rotate(area,90*j,origin=(0.,0.)))
    return options,counts


def clearance(regions,pt):
    return np.asarray([pt.distance(region.boundary) if region.covers(pt) else -pt.distance(region)
                       for region in regions])


def evaluate(name):
    geometries,fit=masks(SCENES[name])
    summaries={str(g):{} for g in (99,100)}
    cases=[]
    for mode,reg in geometries.items():
        merged=union_all(reg)
        checks=[]
        for row in CASES:
            p=Point(row["x_forward_mm"],row["y_left_mm"])
            d=clearance(reg,p)
            best=int(np.argmax(d))
            same=float(d[best])
            total=float(clearance([merged],p)[0])
            circle=p.buffer(33.5,quad_segs=120)
            item=dict(scene=name,mode=mode,case_id=row["case_id"],gap_mm=row["gap_mm"],
                best_view=VIEWS[best],signed_center_margin_mm=round(same,5),
                full_disc_margin_mm=round(same-33.5,5),union_disc_margin_mm=round(total-33.5,5),
                center=int(same>0),center_2mm=int(same>=2.),center_5mm=int(same>=5.),
                full_disc=int(same>=33.5),union_full=int(total>=33.5),full_plus_2mm=int(same>=35.5),
                best_area_pct=round(max(area.intersection(circle).area for area in reg)*100./circle.area,3),
                union_area_pct=round(merged.intersection(circle).area*100./circle.area,3))
            checks.append(item)
            cases.append(item)
        for g,out in summaries.items():
            part=[r for r in checks if r["gap_mm"]==int(g)]
            out[mode]={k:sum(r[k] for r in part) for k in
                    ("center","center_2mm","center_5mm","full_disc","union_full","full_plus_2mm")}
            out[mode].update(min_margin_mm=min(r["signed_center_margin_mm"] for r in part),
                 min_union_area_pct=min(r["union_area_pct"] for r in part),
                 min_single_area_pct=min(r["best_area_pct"] for r in part))
    return dict(camera_tolerance=SCENES[name],support=fit,summary=summaries),cases


def build():
    assert sha256((ROOT.parent/"mechanical/quad/mounted.step").read_bytes()).hexdigest()==SHADOW["mesh"]
    allcases=[]
    out={}
    for scene in SCENES:
        out[scene],cases=evaluate(scene)
        allcases+=cases
        print(scene,[(v["cad"]["center"],v["cad"]["full_disc"],v["cad"]["union_full"],v["mesh"]["center"],v["mesh"]["full_disc"]) for v in out[scene]["summary"].values()])
    table(ROOT/"ability.csv",allcases)
    (ROOT/"bounds.json").write_text(json.dumps(dict(source="synthetic nominal CAD geometry",n_per_gap=48,
           order=["pitch_delta_deg","hfov_deg","vfov_deg","yaw_left_deg"],scenes=out),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":build()
