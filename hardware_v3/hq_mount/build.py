"""Export the fabrication drawings and check actual printed solids and all assembly envelopes."""
import os,sys
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
from design import *
import numpy as np
import itertools,csv
import trimesh
import ezdxf
S=HERE/"stl"
D=HERE/"step"
C=HERE/"cut"
def need(v,label):
    if not v:raise ValueError(label)
def part(key,s):
    need(s.isValid() and len(s.Solids())==1,key)
    path=D/(key+".step")
    cq.exporters.export(s,str(path))
    b=cq.importers.importStep(str(path)).val()
    need(b.isValid() and abs(b.Volume()/s.Volume()-1)<1.e-5,key+" STEP")
    if key in ("H01","H04","H05"):s=s.rotate(O,X,180)
    bb=s.BoundingBox()
    s=s.translate((-bb.xmin,-bb.ymin,-bb.zmin))
    target=S/(key+".stl")
    cq.exporters.export(s,str(target),tolerance=.012,angularTolerance=.07)
    m=trimesh.load_mesh(target,process=True)
    need(m.is_volume and m.is_watertight and len(m.split())==1,key+" STL")
    need(abs(m.volume/s.Volume()-1)<.001 and np.allclose(m.bounds[0],0.,atol=.001),key+" STL deviation")
    layers=np.arange(.091,m.extents[2],.2)
    for z in layers:
        section=trimesh.intersections.mesh_plane(m,np.array(Z,dtype=float),np.array([0.,0.,z]))
        # Match pairs in continuous coordinates; rounding to a 10 um grid can
        # split coincident nodes exactly on a bin boundary.
        from scipy.spatial import cKDTree
        points=section.reshape(-1,3)
        neighbors=cKDTree(points).query_ball_point(points,r=1.e-7,return_length=True)
        need(len(section) and np.all(neighbors%2==0),(key,z,int(np.sum(neighbors%2))))
    return dict(size=m.extents.round(3).tolist(),volume_mm3=round(s.Volume(),2),solid_g=round(s.Volume()*.00127,2),
                triangles=len(m.faces),closed_sections=len(layers))

def check(groups,full):
    f,u,m=groups
    shapes={**f,**u,**m}
    boxes={k:s.BoundingBox() for k,s in shapes.items()}
    n=0;booleans=0;worst=0.
    for i,j in itertools.combinations(shapes,2):
        if not full and not (i in m or j in m or i in ("jack","cap","jam","drive_nuts")):continue
        n+=1
        a,b=boxes[i],boxes[j]
        if min(min(getattr(a,t+"max"),getattr(b,t+"max"))-
               max(getattr(a,t+"min"),getattr(b,t+"min")) for t in "xyz")<1e-5:continue
        booleans+=1
        v=shapes[i].intersect(shapes[j]).Volume()
        worst=max(v,worst)
        need(v<1.e-4,(i,j,v))
    return dict(pairs=n,booleans=booleans,worst_overlap_mm3=worst)

def assemble(key,components):
    a=cq.Assembly(name=key)
    for name,s in components.items():
        need(s.isValid() and len(s.Solids())==1,name)
        color=(.14,.19,.24) if name in ("camera_shoe","lens") else (
            (.72,.59,.39) if name in ("base","table") else
            ((.1,.58,.6) if name in ("tower_L","tower_R","cradle","nut_plate","prop") else (.56,.6,.62)))
        a.add(s,name=name,color=cq.Color(*color))
    path=HERE/(key+".step")
    a.export(str(path))
    back=cq.importers.importStep(str(path)).val()
    need(back.isValid() and len(back.Solids())==len(components),"assembly STEP readback")
    b=back.BoundingBox()
    return dict(solids=len(components),size_mm=[round(v,4) for v in (b.xlen,b.ylen,b.zlen)])

def template():
    with (C/"holes.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f);w.writerow(["board","thick_mm","x_from_rear_mm","y_from_right_mm","diameter_mm","function"])
        for name,x,y,length,width,t in [("upper",46,90,202,180,12),("base",67,110,244,220,18)]:
            paths=[(a,b,9,"M8") for a,b in RODS]
            if name=="upper":paths.extend([(a,b,4.6,"M4") for a,b in TOWER+JACK]+[(ARM,0,5.8,"M5_jack")])
            doc=ezdxf.new("R2010");doc.units=4;m=doc.modelspace()
            m.add_lwpolyline([(0,0),(length,0),(length,width),(0,width)],close=True)
            for a,b,d,fn in paths:
                m.add_circle((x+a,y+b),d/2)
                w.writerow([name,t,x+a,y+b,d,fn])
            file=C/(name+".dxf");doc.saveas(file)
            need(len(ezdxf.readfile(file).modelspace().query("CIRCLE"))==len(paths),name+" DXF holes")
    # Keep reference board STEP separate from print files.
    for b in (True,False):
        name="upper" if b else "base"
        cq.exporters.export(wood(b),str(C/(name+".step")))

def build():
    for p in (S,D,C):p.mkdir(exist_ok=True)
    template();p=plates()
    stats={k:part(k,s) for k,s in p.items()}
    print(stats,flush=True)
    out=dict(parts=stats,solid_g_excluding_coupon=sum(stats[k]["solid_g"] for k in stats if k!="H05"),positions=[])
    for h,t,x in [(240,6,83),(225,3,75),(270,9,91)]:
        f,u,m=hardware(p,t,h,x)
        report=check((f,u,m),t==6)
        print(h,t,x,report,flush=True)
        out["positions"].append(dict(**setting(h,t),saddle=x,**report))
        if t==6:
            out["assembly"]=assemble("mount",{**f,**u,**m})
            out["head"]=assemble("head",{**{k:v for k,v in f.items() if k in ("cap","jam","jack","drive_nuts")},**u,**m})
    (HERE/"inspection.json").write_text(json.dumps(out,indent=2),"utf8")
if __name__=="__main__":build()
