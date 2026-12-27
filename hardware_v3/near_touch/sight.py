"""Project fixture triangles and the released full vehicle to the z=17 chess plane."""
import sys
sys.dont_write_bytecode=True
from fixture import *
import json,csv
import optics as lens
from shapely.geometry import Point,Polygon,box as rectangle

def mesh(parts,exclude):
    out=[]
    for k,s in parts.items():
        if k==exclude or s.BoundingBox().zmax<16.999:continue
        pts,indices=tess(s)
        out.append(pts[indices])
    return np.concatenate(out)

def test_points():
    with (g.ROOT/"D54_template.csv").open(encoding="utf-8-sig") as stream:rows=list(csv.DictReader(stream))
    return [(r["usage"],float(r["x_forward_mm"]),float(r["y_left_mm"])) for r in rows]

def visible(parts,camera):
    cam=g.ANG[camera]
    block=lens.shadows(mesh(parts,camera+"_camera"),cam)
    frustum=lens.coverage(cam)[0]
    return frustum.intersection(lens.LIMIT).difference(block),block

def metrics():
    p=printed()
    src=stock()
    single=populate(p,src,False,False,False)
    both=populate(p,src)
    a,_=visible(single,"D54")
    d54,blocking=visible(both,"D54")
    main,_=visible(both,"M31")
    gauge,_=visible({**single,"N06":p["N06"]},"D54")
    with np.load(g.ROOT/"sight_mesh.npz") as z:old,sonar=lens.select(z,"D54","D54")
    cam=g.ANG["D54"]
    old_visible=lens.coverage(cam)[0].intersection(lens.LIMIT).difference(
        lens.shadows(np.concatenate([old,sonar]),cam))
    variants={"A":a,"AB":d54,"AB_front31":main,"stock_D54":old_visible}
    checks=test_points()
    roi=Polygon([(x,y) for mode,x,y in checks if mode=="fit"])
    domain=rectangle(147,-146,540,146)
    meta={"physical_mm":dict(axial_center=cam,disc_diameter=67,chess_z=17)}
    for k,shape in variants.items():
        selected=[(x,y) for mode,x,y in checks if shape.covers(Point(x,y))]
        meta[k]=dict(all_markers=len(checks),visible_markers=len(selected),
                     invisible_in_fit_mm2=round(roi.difference(shape).area,5),
                     lost_vs_stock_test_zone_mm2=round(old_visible.intersection(domain).difference(shape).area,4))
    assert all(meta[k]["visible_markers"]==len(checks) and meta[k]["invisible_in_fit_mm2"]<.01 for k in ("A","AB"))
    table=[]
    for x in (179.95,180.5,187.,215.,247.5,255.,350.,480.5,555.):
        for y in (-145,-120,-72,-25,-5,0,5,25,30,72,110,120,145,154):
            disc=Point(x,y).buffer(33.5,quad_segs=128)
            u,v=lens.ray(x,y,17,cam)
            table.append(dict(x_forward_mm=x,y_left_mm=y,near_u=round(u,2),near_v=round(v,2),
                center_in_roi=roi.covers(Point(x,y)),**{k+"_pct":lens.area_pct(body,disc) for k,body in variants.items()}))
    with (OUT/"sight.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    for key in ("A","AB","AB_front31","stock_D54"):
        for x,label in [(179.95,"loaded"),(180.5,"contact")]:
            vals=[r[key+"_pct"] for r in table if abs(r["y_left_mm"])<=145 and r["x_forward_mm"]==x]
            meta[key][label+"_minimum_pct"]=min(vals)
    meta["N06_target_pct"]=lens.area_pct(gauge,Point(180.5,72).buffer(33.5,quad_segs=128))
    meta["fov_drift_pct"]=[]
    for pitch,vfov in [(53,63),(54,67),(55,67)]:
        view=lens.coverage((*cam[:3],pitch),vfov=vfov)[0].intersection(lens.LIMIT).difference(blocking)
        meta["fov_drift_pct"].append(dict(pitch=pitch,vfov=vfov,
             min_loaded_pct=min(lens.area_pct(view,Point(179.95,y).buffer(33.5,quad_segs=128)) for y in (-145,0,145))))
    # A long diffuse band outside the test corridor provides a stable clock patch
    # through the complete 420 mm translation. For z=0 the same clipping is repeated.
    ground=lens.coverage(cam,0)[0].difference(lens.shadows(mesh(both,"D54_camera"),cam,0))
    strip=rectangle(345,-240,385,-210)
    assert ground.covers(strip)
    meta["light_ground"]={"world_relative_start_strip_bounds_mm":[310,-250,850,-200],
         "optical_axis_sample_mm":[365,-225,0],"uv_rectified_only":list(lens.ray(365,-225,0,cam))}
    assert meta["AB"]["loaded_minimum_pct"]>94
    (OUT/"sight.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(meta)

if __name__=="__main__":metrics()
