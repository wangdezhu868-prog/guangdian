"""Synthetic overhead clearance check. Test conservative projected *boxes* before mesh rays."""
from design import *
from shapely.geometry import MultiPoint,box as rect
from optics import shadows
CAM=(750.,500.,2400.)
def clear(objects,cam,target):
    x,y,z,d=target
    # Full white quiet zone. Height above the tagged surface is the obstruction criterion.
    R=rect(x-d/2,y-d/2,x+d/2,y+d/2)
    hidden=[]
    for k,bb in objects.items():
        (x0,x1),(y0,y1),(z0,z1)=bb
        if z1<=z+.005:continue
        poly=MultiPoint([(cam[0]+(a-cam[0])*(cam[2]-z)/(cam[2]-c),
                         cam[1]+(b-cam[1])*(cam[2]-z)/(cam[2]-c))
                        for a in (x0,x1) for b in (y0,y1) for c in (max(z,z0),z1)]).convex_hull
        if poly.intersection(R).area>1.e-4:hidden.append(k)
    return hidden

def main():
    r=slide_ref()
    parts=models()
    row=[]
    for xx in PARAM["wall_x"]:
        w=wall(PARAM,parts,xx,300)
        static={k:bbox(v) for k,v in {**w,**guide(PARAM,parts)}.items()}
        moving={k:bbox(v) for k,v in r.items()}
        for s in (0,300,420):
            bodies={k:((a+s-420,b+s-420),y,z) for k,((a,b),y,z) in moving.items()}
            scene={**bodies,**static}
            views={"ID6":(354+s,339,6.,200/3),"ID4":(max(830.5,530.5+s),428,17,128/3)}
            if s==420:views["ID4_wall"]=(xx-33.5,428,17,128/3)
            covered={k:clear(scene,CAM,v) for k,v in views.items()}
            refined={}
            for k,items in covered.items():
                x,y,z,d=views[k]
                region=rect(x-d/2,y-d/2,x+d/2,y+d/2)
                refined[k]=[]
                for name in items:
                    solid=r[name].translate((s-420,0,0)) if name in r else (w[name] if name in w else guide(PARAM,parts)[name])
                    vertices,faces=tess(solid)
                    triangles=vertices[faces]
                    triangles=triangles[triangles[:,:,2].max(axis=1)>z+.005]
                    if len(triangles) and shadows(triangles,(*CAM,90),z).intersection(region).area>1.e-4:
                        refined[k].append(name)
            row.append(dict(wall_x=xx,stroke=s,broad_phase=covered,possible_occluders=refined))
    occluded=sum(bool(q) for r in row for q in r["possible_occluders"].values())
    report=dict(assumed_top_camera_xyz_mm=CAM,method="AABB projection then triangle shadows including white borders",
                sampled=sum(len(r["possible_occluders"]) for r in row),flagged=occluded,
                theoretical_black_side_px_at_f1700=1700*32/(2400-17),checks=row)
    (HERE/"sight.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["sampled"],report["flagged"],row[:3])
if __name__=="__main__":main()
