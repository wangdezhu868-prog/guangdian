"""Export printable solids, assemblies and kinematic checks. CPU only."""
import sys
sys.dont_write_bytecode=True
from fixture import *
import trimesh,manifold3d as mf
from shapely.geometry import MultiPoint,Point
import json
def stl(key,obj,flip):
    assert obj.isValid() and len(obj.Solids())==1
    out=OUT/"step"/(key+".step")
    obj.exportStep(str(out))
    parts=read(out)
    assert len(parts)==1 and abs(parts[0].Volume()-obj.Volume())<.01
    s=parts[0].rotate((0,0,0),(0,1,0),90) if flip else parts[0]
    b=s.BoundingBox()
    path=OUT/"stl"/(key+".stl")
    s.translate((-b.xmin,-b.ymin,-b.zmin)).exportStl(str(path),tolerance=.015,
                angularTolerance=.09,relative=False,parallel=False)
    t=trimesh.load_mesh(path)
    assert t.is_volume and t.is_watertight and t.is_winding_consistent
    assert abs(t.volume-obj.Volume())/obj.Volume()<.001 and len(t.split(only_watertight=False))==1
    assert max(t.extents)<180 and np.max(np.abs(t.bounds[0]))<.001
    shape=mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices,np.float32),tri_verts=np.asarray(t.faces,np.uint32)))
    assert shape.status()==mf.Error.NoError
    area=[shape.slice(float(z)).area() for z in np.arange(.10,t.extents[2],.20)]
    assert min(area)>0
    return dict(STL_mm=np.round(t.extents,3).tolist(),PETG_g=round(obj.Volume()*PETG,3),
                wt=True,connected=True,slices_at_0_2_mm=len(area),minimum_mm2=round(min(area),3))



def export(name,r):
    obj=cq.Assembly(name=name)
    for k,v in r.items():obj.add(v,name=k,color=cq.Color(*color(k)))
    path=OUT/(name+".step")
    obj.export(str(path))
    ret=read(path)
    assert len(ret)==len(r) and all(s.isValid() for s in ret)
    assert abs(sum(s.Volume() for s in ret)-sum(s.Volume() for s in r.values()))<.1
    bb=cq.Compound.makeCompound(ret).BoundingBox()
    return dict(solids=len(ret),size_mm=np.round([bb.xlen,bb.ylen,bb.zlen],3).tolist())

def paths():
    corridor=[]
    for key in ("A","B"):
        lead=box(58,125.5,68,76,10,12).fuse(box(58,65,68,76,10,65),
                     box(58,65,33,76,59,65)).clean()
        corridor.append(orient(lead,key))
    return dict(wire_A=corridor[0],wire_B=corridor[1])

def stability(r):
    pts=[]
    masses=[]
    print_g=0.
    for key,s in r.items():
        b=s.BoundingBox()
        # OCC expands a cached tessellated bounding box by the deflection. The
        # actual support plane comes from vertices, not the bounding box.
        if b.zmin<.2:
            p,_=tess(s)
            pts.extend(p[np.abs(p[:,2])<1.e-4,:2].tolist())
        v=s.Volume()
        if "nut_" in key or "_M" in key or key.startswith("M3_"):
            m=.00785*v
        elif "PET" in key:m=PET*v
        elif "_ele_" in key:m=.00185*v
        elif key.endswith("camera"):m=10.
        else:
            print_g+=PETG*v
            m=0
        masses.append((s.Center().toTuple(),m,PETG*v if m==0 else 0))
    poly=MultiPoint(pts).convex_hull
    assert abs(poly.bounds[2]-122)<1e-4 and abs(poly.bounds[0]+36)<1e-4
    assert abs(poly.bounds[3]-(215 if "N04" in r else 144))<1.e-4
    scenarios=[]
    for factor in (.45,1.):
        mass=np.array([p+factor*q for _,p,q in masses])
        com=(mass@np.array([v for v,_,_ in masses]))/sum(mass)
        arm=Point(com[:2]).distance(poly.boundary)
        assert poly.contains(Point(com[:2])) and arm>15
        scenarios.append(dict(plastic_factor=factor,estimated_g=round(sum(mass),2),
                      center_mm=com.round(2).tolist(),static_support_margin_mm=round(arm,2)))
    return dict(printed_solid_g=round(print_g,3),support_polygon_mm=list(poly.exterior.coords),estimates=scenarios)

def motion(r):
    delta=[]
    fixed={k:v for k,v in r.items() if "PET" not in k}
    for d,yaw in [(0,0),(.275,tac.ANG),(.275,-tac.ANG),(.55,0)]:
        m={"A_paddle":tac.move(r["A_paddle"],d,yaw),
           "B_paddle":tac.move(r["A_paddle"],d,-yaw).mirror("XZ")}
        combined={**fixed,**m}
        result=check(combined,only=set(m))
        if yaw==0:
            for y in [-145,-72,-25,0,25,72,120,145]:
                disc=cyl(180.5-d,y,0,67,17)
                p={**combined,"disc":disc}
                check(p,only={"disc"})
                assert min(s.distance(disc) for s in m.values())<.002
            for i,(x,y) in enumerate([(180.5-d,30),(180.5-d,110),(247.5-d,30)]):
                combined["piece_"+str(i)]=cyl(x,y,0,67,17)
            check(combined,only={k for k in combined if k.startswith("piece")})
        delta.append(dict(travel=d,yaw=yaw,**result))
    # A straightedge parallel to X occupies the same transverse envelope at any stroke.
    rail=box(-480,535,215,233,0,12)
    data=check({**r,"rail":rail},only={"rail"})
    return dict(strokes=delta,guide=data,guide_mm=TRAVEL,nominal_contact_stroke_mm=300,
                nominal_push_mm=TRAVEL-300,chess_corridor_to_rail_mm=215-(145+33.5))

def build_all():
    for sub in ("step","stl"):(OUT/sub).mkdir(exist_ok=True)
    src=stock()
    p=printed()
    data={"printed":{}}
    for k,v in p.items():
        print("STL",k,flush=True)
        data["printed"][k]=stl(k,v,False)
    a=populate(p,src,False,False,False)
    r=populate(p,src)
    for name,body in (("single",a),("seam",r)):
        print("assembly",name,flush=True)
        data[name]=dict(collision=check(body),**stability(body),**export(name,body))
    data["single_guided"]=stability(populate(p,src,False,True,False))
    gauge=read(g.BENCH/"step"/"B05_17mm_target.step")[0].translate((180.5,72,0))
    sample={**a,"N06":p["N06"],"piece_ref":gauge}
    data["reference"]=dict(**export("reference",sample),
              check=check(sample,only={"N06","piece_ref"}),
              unpressed_gap_mm=round(p["N06"].distance(a["A_paddle"]),5),
              full_gap_mm=round(p["N06"].distance(tac.move(a["A_paddle"],.55)),5))
    data["T04_check"]=check({**a,"T04":read(tac.HERE/"step"/"T04.step")[0]},only={"T04"})
    data["corridors"]=check({**r,**paths()},only=set(paths()))
    data["dynamic"]=motion(r)
    data["reused"]={k:dict(PETG_g=round(v.Volume()*PETG,3)) for k,v in src.items()}
    data["camera_mount"]=dict(D54=g.ANG["D54"],M31=g.ANG["M31"],deck_z=140,deck_front=144,
                             alignment_holes_mm=[*TOP,(110,-45)],tag_mm=TAG)
    (OUT/"inspection.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(data["single"],data["seam"])

if __name__=="__main__":build_all()
