"""Make quarter panels, corner samples and D54 assembly. Units mm."""
from pathlib import Path
import sys, os, json, math, itertools
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent/"near"))
import geometry as g
from geometry import cq, np, box, cyl, turn, overlap, read, Y, X, tess, LIGHT
import manifold3d as mf
import trimesh
import optics

DENSITY=.00127
PARTS=("L297","L296","L298")
HEIGHT=49
LOW=3
R=.6
B=144
SKIN=1.75
SEAM=.30
FRONT=[(8,24),(8,39),(136,24),(136,38)]
LEFT=[(8,24),(8,39),(136,31),(136,45)]


def cross(poly,start,length):
    return cq.Workplane("XZ",origin=(0,start+length,0)).polyline(poly).close().extrude(length).val()


def mirror(s):
    return s.mirror((1,-1,0))


def face(h):
    skin=h-SKIN
    # Vertical web, two full-depth lands and a lower rail. The upper rail
    # grows inward at 45 degrees so no internal ledge floats in mid-air.
    lower=box(139.5,h,17,127,3,5)
    upper=cross([(skin,47.7-(skin-142)),(142,47.7),(142,49),(skin,49)],17,110)
    raw=box(B,h,.15,17,3,49).fuse(box(B,h,127,144,3,49),
                  box(skin,h,17,127,3,49),lower,upper)
    # Clear the inside of both unscrewed areas below the posts. A 45° roof
    # returns to full contact depth at z=18, below the posts starting at z=19.
    openings=[cross([(143,5),(skin,5),(skin,18-(skin-144)),(143,19)],u,v-u)
              for u,v in ((2,16.9),(127.1,142.5))]
    for y in (28,50,72,94,116):
        poly=[(y-9,26),(y+9,26),(y+9,33),(y+2,40),(y-2,40),(y-9,33)]
        opening=cq.Workplane("YZ",origin=(141,0,0)).polyline(poly).close().extrude(12).val()
        openings.append(opening)
    return raw.cut(*openings).clean()


def sink(h,y,z):
    return cyl(h-12,y,z,3.5,14,X).fuse(
            cq.Solid.makeCone(1.75,3.55,1.8,(h-1.70,y,z),X))


def corner(h):
    plate=face(h)
    tip=box(B,h,B,h,3,49)
    body=plate.fuse(mirror(plate),tip).clean()
    outer_edges=[e for e in body.Edges() if e.BoundingBox().xmin>h-.001 and e.BoundingBox().ymin>h-.001]
    assert len(outer_edges)==1
    body=body.fillet(R,outer_edges)
    tools=[sink(h,y,z) for y,z in FRONT]+[mirror(sink(h,y,z)) for y,z in LEFT]
    body=body.cut(*tools).clean()
    assert body.isValid() and len(body.Solids())==1
    return body.Solids()[0]


def export(key,s):
    assert s.isValid() and len(s.Solids())==1
    path=HERE/"step"/(key+".step")
    s.exportStep(str(path))
    a=read(path)
    assert len(a)==1 and a[0].isValid() and abs(a[0].Volume()-s.Volume())<.005
    bb=s.BoundingBox()
    stl=HERE/"stl"/(key+".stl")
    a[0].translate((-bb.xmin,-bb.ymin,-bb.zmin)).exportStl(str(stl),tolerance=.01,angularTolerance=.07,
                                                                relative=False,parallel=False)
    t=trimesh.load_mesh(stl)
    assert np.max(t.extents[:2])<150 and np.max(np.abs(t.bounds[0]))<.001
    assert t.is_volume and t.is_watertight and t.is_winding_consistent and len(t.split(only_watertight=False))==1
    assert abs(t.volume/s.Volume()-1)<.002
    man=mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices,np.float32),tri_verts=np.asarray(t.faces,np.uint32)))
    assert man.status()==mf.Error.NoError
    layers=[man.slice(float(z)).area() for z in np.arange(.10,t.extents[2],.20)]
    assert len(layers)==230 and min(layers)>0
    return dict(bounds_mm=t.extents.round(3).tolist(),stl_volume_mm3=round(t.volume,3),step_volume_mm3=round(s.Volume(),3),
                solid_g=round(s.Volume()*DENSITY,3),layers_checked=len(layers),min_area_mm2=round(min(layers),3),
                watertight=True,triangles=len(t.faces))


def bolts(h,panel,base):
    # Check a real screw envelope to the end of the shank and a conservative
    # cylindrical nut envelope on the inner side of each post.
    hardware=[]
    for front,pattern in ((True,FRONT),(False,LEFT)):
        for y,z in pattern:
            n=16 if y==8 else 25
            end=h-.2-n
            inside=137 if y==8 else 128
            post=base["light_03" if front and y==8 else "light_07" if y==8 else "light_02"]
            rod=cyl(end,y,z,3.,n-1.5,X)
            head=cq.Solid.makeCone(1.50,3.,1.5,(h-1.70,y,z),X)
            nut=cyl(inside-2.5,y,z,6.4,2.5,X)
            nut=nut.cut(cyl(inside-3,y,z,3.15,4,X))
            probe=cyl(end,y,z,3.35,n-1.5,X)
            fat=cyl(end,y,z,4,n-1.5,X)
            if not front:
                rod,head,nut,probe,fat=map(mirror,(rod,head,nut,probe,fat))
            assert min(overlap(fat,v) for v in (panel,post))>1
            assert max(overlap(probe,v) for v in (panel,post))<1.e-5
            for member in (rod,head,nut):
                for name,other in {"panel":panel,**base}.items():
                    assert overlap(member,other)<1.e-5,(front,y,z,name)
            hardware.extend([rod,head,nut])
    assert all(overlap(a,b)<1.e-5 for a,b in itertools.combinations(hardware,2))
    return hardware


def shell(key,panel,base):
    h=int(key[1:])/2
    quarters={f"quarter_{i}":turn(panel,i) for i in range(4)}
    keepouts=g.envelopes()
    checks=0
    items={**quarters,**base}
    for (i,a),(j,b) in itertools.combinations({**items,**keepouts}.items(),2):
        if i not in quarters and j not in quarters:continue
        assert overlap(a,b)<1.e-5,(i,j)
        checks+=1
    hardware=bolts(h,panel,base)
    for i in range(1,4):
        for s in hardware:
            assert overlap(s,quarters[f"quarter_{i}"])<1.e-5
    path=HERE/(key+"_D54.step")
    assy=cq.Assembly(name=key+"_D54")
    for name,s in items.items():
        rgb=(.04,.54,.49) if name in quarters else (.24,.32,.44)
        if name in ("bridge","camera_D54","camera_M31"):rgb=(.91,.51,.12)
        assy.add(s,name=name,color=cq.Color(*rgb))
    assy.export(str(path))
    imported=read(path)
    assert len(imported)==len(items) and all(s.isValid() for s in imported)
    all_parts=cq.Compound.makeCompound(imported+list(keepouts.values()))
    b=all_parts.BoundingBox()
    assert abs(b.xlen-2*h)<.001 and abs(b.ylen-2*h)<.001 and b.zmax<300
    assert abs(panel.BoundingBox().zmin-3)<.001
    with np.load(g.ROOT/"sight_mesh.npz") as z:
        highest=max(b.zmax,float(z["D54_fasteners"][:,:,2].max()))
    assert highest<300
    return dict(part_count=len(imported),conflict_checks=checks,axis_checks_in_one_quarter=len(FRONT+LEFT),
                envelope_mm=np.round([b.xlen,b.ylen,highest],3).tolist(),skirt_gap_mm=3,
                corners="integrated, rounded",radius=R,midseam=SEAM)


def triangles(shapes):
    mesh=[]
    for s in shapes:
        p,f=tess(s)
        mesh.append(p[f])
    return np.concatenate(mesh)


def visibility(h,panel):
    archive=g.ROOT/"sight_mesh.npz"
    with np.load(archive) as z:
        meshes={k:z[k] for k in z if k not in {f"light_{i:02d}" for i in (0,1,4,5,8,9,12,13)}}
    meshes["light_new"]=triangles([turn(panel,i) for i in range(4)])
    reports={}
    for var,key,roi in (("D54","D54",[(165,155),(165,-155),(615,-440),(615,360)]),
                        ("N45","N45",[(175,100),(175,-100),(950,-780),(950,780)])):
        cam=g.ANG[key]
        field,_,_=optics.coverage(cam)
        shadow=optics.shadows(np.concatenate(optics.select(meshes,var,key)),cam)
        poly=optics.Polygon(roi)
        assert poly.difference(field).area<1.e-4 and poly.intersection(shadow).area<1.e-4
        seen=field.difference(shadow)
        points=[]
        for y in (0,80,120,h-R,h,154,-h,-154):
            dy=max(0,abs(y)-(h-R))
            x=h-R+math.sqrt((33.5+R)**2-dy**2)
            center=optics.Point(x,y)
            points.append(dict(x=round(x,3),y=y,seen_pct=optics.area_pct(seen,center.buffer(33.5,quad_segs=128)),
                            center_in_roi=poly.covers(center),center_visible=seen.covers(center)))
        if key=="D54":assert all(v["center_visible"] and v["center_in_roi"] for v in points)
        reports[key]=dict(roi_shadow_mm2=round(shadow.intersection(poly).area,6),min_roi_gap_mm=round(poly.distance(shadow),3),
                        contact=points)
    return reports


def main():
    for k in ("step","stl"):(HERE/k).mkdir(exist_ok=True)
    orig=g.original()
    stock=sum(orig.pop(f"light_{i:02d}").Volume() for i in (0,1,4,5,8,9,12,13))*DENSITY
    near={k:read(g.ROOT/"step"/(k+".step"))[0] for k in ("D54","D54_keeper")}
    base=g.components("D54",near,orig)
    report={"stock_holes_measured":False,"stock_skins_g":round(stock,3),"parts":{},"assembly":{}}
    for key in PARTS:
        h=int(key[1:])/2
        s=corner(h)
        sample=s.intersect(box(127,160,127,160,0,60)).clean()
        parts=report["parts"]
        parts[key]=export(key,s)
        parts[key+"_sample"]=export(key+"_sample",sample)
        print(key,parts[key],flush=True)
        checks=shell(key,s,base)
        checks["views"]=visibility(h,s)
        delta=4*s.Volume()*DENSITY-stock
        checks.update(change_g=round(delta,3),D54_including_supports_g=round(611.41+delta,3),
                      D54_other_max_g_exclusive=round(2500-611.41-delta,3))
        report["assembly"][key]=checks
        print(key,checks["change_g"],checks["envelope_mm"],flush=True)
    (HERE/"inspection.json").write_text(json.dumps(report,indent=2)+"\n","utf8")


if __name__=="__main__":main()
