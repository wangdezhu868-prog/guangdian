"""Export and test all printed parts, coupled EE-SX1320 boards and M294 interfaces."""
import sys
sys.dont_write_bytecode=True
from parts import *
import json,itertools
import trimesh,manifold3d as mf

def stl(key,obj,flip):
    assert obj.isValid() and len(obj.Solids())==1
    out=HERE/"step"/(key+".step")
    obj.exportStep(str(out))
    parts=read(out)
    assert len(parts)==1 and abs(parts[0].Volume()-obj.Volume())<.01
    s=parts[0].rotate((0,0,0),(0,1,0),90) if flip else parts[0]
    b=s.BoundingBox()
    path=HERE/"stl"/(key+".stl")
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



def bbox(s):
    b=s.BoundingBox()
    return ((b.xmin,b.xmax),(b.ymin,b.ymax),(b.zmin,b.zmax))

def check(items,old=(),only=()):
    bs={k:bbox(v) for k,v in items.items()}
    n=q=0
    for i,j in itertools.combinations(items,2):
        if i in old and j in old: continue
        if only and i not in only and j not in only: continue
        n+=1
        if any(min(u,v)-max(x,y)<1e-5 for (x,u),(y,v) in zip(bs[i],bs[j])):continue
        q+=1
        vol=items[i].intersect(items[j]).Volume()
        assert abs(vol)<1e-5,(i,j,round(vol,6))
    return dict(pairs=n,boolean_operations=q)

def clr(k):
    if "paddle" in k:return (.04,.61,.57)
    if "fixed" in k:return (.17,.32,.48)
    if "PET" in k:return (.87,.33,.12)
    if "ele_00" in k:return (.08,.52,.34)
    if "ele_01" in k:return (.15,.13,.14)
    if "ele_" in k:return (.8,.65,.28)
    if "M2" in k or "M3" in k:return (.52,.57,.59)
    if "stack" in k:return (.23,.54,.3)
    if "bridge" in k:return (.93,.51,.12)
    return (.63,.70,.77)

def export(name,parts):
    path=HERE/(name+".step")
    a=cq.Assembly(name=name)
    for k,s in parts.items():a.add(s,name=k,color=cq.Color(*clr(k)))
    a.export(str(path))
    ret=read(path)
    assert len(ret)==len(parts) and all(s.isValid() for s in ret)
    vol=sum(s.Volume() for s in ret)
    assert abs(vol-sum(s.Volume() for s in parts.values()))<.05
    b=cq.Compound.makeCompound(ret).BoundingBox()
    return dict(solids=len(ret),size_mm=np.round([b.xlen,b.ylen,b.zlen],4).tolist())

def sweep(s):
    # Flexure's undeformed mid-plane must not be tested against a translated endpoint.
    # Test nominal bending at pure translation and bound the free length separately.
    out=[]
    a=module(s)
    moving=a.pop("paddle")
    a={k:v for k,v in a.items() if not k.startswith("PET")}
    for d,ang in [(0,0),(.125,0),(.275,0),(.425,0),(.55,0),(.275,-ANG),(.275,ANG)]:
        m=move(moving,d,ang)
        edge=[147+((147-PIVOT)*(math.cos(math.radians(ang))-1)
               -(y-72)*math.sin(math.radians(ang)))-d for y in (.25,145.85)]
        assert min(edge)>FACE+.45
        fixed={**a,"moving":m,"stand":s["T05"]}
        checks=check(fixed,only={"moving"})
        foil=None
        if ang==0:
            films={}
            zs=[11]+np.linspace(17,40,13).tolist()+[46]
            for y in STATIONS:
                for x in (128.15,138.55):
                    def shift(z):
                        u=max(0.,min(1.,(z-17)/23))
                        return x-d*(1-u*u*(3-2*u))
                    poly=[(shift(z),z) for z in zs]+[(shift(z)+.3,z) for z in zs[::-1]]
                    f=cq.Workplane("XZ",origin=(0,y+4,0)).polyline(poly).close().extrude(8).val()
                    films[f"flex_{x}_{y}"]=f
            foil=check({**fixed,**films},only=set(films))
        out.append(dict(travel_mm=d,yaw_deg=ang,x_max_mm=round(bbox(m)[0][1],5),
                        lower_face_lead_mm=round(min(edge)-FACE,5),
                        checks=checks,bent_film_translation_only=foil))
    # Test PCB slot extremes with the fasteners held at their nominal pilot holes.
    adj=[]
    for off in (-1.19,1.19):
        dev=detector(off)
        for d in (0,STOP):
            p={k:v for k,v in a.items() if not k.startswith("ele_")}
            p.update(moving=move(moving,d),**dev)
            adj.append(dict(travel_mm=d,offset_mm=off,**check(p,only=set(dev))))
    states=[move(moving,d,ang) for d,ang in [(0,0),(.55,0),(.275,ANG),(.275,-ANG)]]
    seams={}
    for key,j in (("center",0),("corner",1)):
        ds=[u.distance(turn(v.mirror("XZ"),j)) for u,v in itertools.product(states,repeat=2)]
        assert min(ds)>.25
        seams[key]={"rest_mm":round(ds[0],5),"min_mm":round(min(ds),5),"samples":len(ds)}
    return dict(samples=out,pcb_slot_tests=adj,neighbor=seams)

def robot(s):
    r=original()
    prior=sum(r.pop(f"light_{i:02d}").Volume()*PETG for i in (0,1,4,5,8,9,12,13))
    r.pop("light_26")
    old=set(r)
    r.update({f"stack_{i}":v for i,v in enumerate(read(ELEC/"stack_placed.step"))})
    faces={"A":module(s,"A"),"B":module(s,"B")}
    for i,label in enumerate(("front","left","rear","right")):
        for key,parts in faces.items():
            r.update({label+"_"+key+"_"+k:turn(v,i) for k,v in parts.items()})
    checks=check(r,old=old)
    # A rigid panel moves independently of its four leaf strips. Sample both
    # polarities around a full corner; the other three corners share these parts.
    cases={}
    for d,ang in [(.55,0),(.275,ANG),(.275,-ANG)]:
        changes={}
        for label,key,i in (("front","A",0),("front","B",0),("left","B",1),
                            ("left","A",1),("right","A",3)):
            changes[label+"_"+key+"_paddle"]=turn(orient(move(s["T03a"],d,ang),key),i)
        p={k:v for k,v in r.items() if "_PET_" not in k}
        cases[f"{d}_{ang:.4f}"]=check({**p,**changes},only=set(changes))
    wheel_gap=min(v.distance(r["light_24"]) for k,v in r.items() if k.startswith("front_A_"))
    print("installed",checks,"wheel",wheel_gap,flush=True)
    record=export("installed",r)
    return dict(checks=checks,**record,loaded=cases,front_A_wheel_gap_mm=round(wheel_gap,4)),prior

def build():
    for name in ("stl","step"):(HERE/name).mkdir(exist_ok=True)
    parts=printed()
    report={"items":{}}
    for key,s in parts.items():
        print("export",key,flush=True)
        report["items"][key]=stl(key,s,key!="T05")
    sample=module(parts,"A",True)
    jig={k:v for k,v in sample.items() if k in ("paddle","fixed") or k.startswith("PET")}
    jig["T04"]=parts["T04"]
    report["bonding"]=dict(checks=check(jig),**export("bonding",jig))
    sample["T05"]=parts["T05"]
    report["bench"]=dict(checks=check(sample),**export("bench",sample))
    print("sweep",flush=True)
    report["motion"]=sweep(parts)
    print("robot",flush=True)
    report["installed"],prior=robot(parts)
    ep=json.loads((ELEC/"geometry.json").read_text())
    printed_g=4*sum(parts[k].Volume()*PETG for k in ("T01","T02","T03a","T03b"))
    film_g=8*sum(s.Volume()*PET for s in leaves().values())
    boards_g=ep["bare_laminate_g_if_1p85"]
    delta=printed_g+film_g+boards_g-prior
    report["mass_g"]=dict(full_density_PETG=round(printed_g,3),PET=round(film_g,3),
          electric_bare_laminates=round(boards_g,3),removed=round(prior,3),
          delta_including_bare_boards=round(delta,3),
          moving_com_mm=np.round(parts["T03a"].Center().toTuple(),3).tolist())
    (HERE/"inspection.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["mass_g"])

if __name__=="__main__":build()
