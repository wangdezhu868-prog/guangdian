"""Six-piece optical bench kit. STEP uses +X away from camera, +Y left, +Z up."""
import sys,os,json,itertools,math
from pathlib import Path
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import cadquery as cq
import numpy as np
import trimesh

HERE=Path(__file__).resolve().parent
S=HERE/"stl"
P=HERE/"step"
PAPER=.20
D=67.0
ANGLE=6.0
Z=(0,0,1)

def box(x,y,z,l,w,h):
    return cq.Solid.makeBox(l,w,h,(x,y,z))

def cylinder(z,r,h):
    return cq.Solid.makeCylinder(r,h,(0,0,z))

def wedge(points,y,thickness):
    return cq.Workplane("XZ",origin=(0,y,0)).polyline(points).close().extrude(thickness).val()

def parts():
    h=17-PAPER
    blank=cylinder(0,D/2,h)
    hollow=cylinder(-1,D/2-2,h-1)
    hollow=hollow.cut(box(-40,-.9,-2,80,1.8,30),box(-.9,-40,-2,1.8,80,30))
    low=blank.cut(hollow).clean()
    upright=box(PAPER,-33.5,0,40,67,3).fuse(box(PAPER,-33.5,0,3,67,84))
    for y in (-29,32):
        upright=upright.fuse(wedge([(2,2),(38,2),(2,70)],y,3))
    upright=upright.clean()
    angle=wedge([(0,0),(100,0),(100,3),(0,3+100*math.tan(math.radians(ANGLE)))],3,6)
    stand=box(-22,-14,0,66,28,3).fuse(box(-6,-14,2,6,28,12),box(3.4,-14,2,6,28,12)).clean()
    return dict(F01=low,F02=upright,F03=angle,F04=stand)

def assembly(p):
    # Target face at x=0. Occluder is optional. F03 is a separate angle gauge.
    return dict(rear=p["F01"],rear_mark=cylinder(17-PAPER,33,PAPER),
                front=p["F01"].translate((-72,0,0)),front_mark=cylinder(17-PAPER,33,PAPER).translate((-72,0,0)),
                upright=p["F02"].translate((0,200,0)),upright_mark=box(0,167,17,PAPER,66,66),
                stand_l=p["F04"].translate((-420.2,117,0)),stand_r=p["F04"].translate((-420.2,-117,0)),
                screen=box(-420,-147,3,3,294,137),gauge=p["F03"].translate((-181,-230,0)))

def one(folder,name,shape):
    if not shape.isValid() or len(shape.Solids())!=1:raise ValueError(name)
    path=folder/(name+".step")
    cq.exporters.export(shape,str(path))
    back=cq.importers.importStep(str(path)).val()
    if not back.isValid() or abs(back.Volume()/shape.Volume()-1)>1e-5:raise ValueError(name+" STEP")
    if name=="F01":shape=shape.rotate((0,0,0),(1,0,0),180)
    bb=shape.BoundingBox()
    shape=shape.translate((-bb.xmin,-bb.ymin,-bb.zmin))
    file=S/(name+".stl")
    cq.exporters.export(shape,str(file),tolerance=.01,angularTolerance=.07)
    m=trimesh.load_mesh(file,process=True)
    if not m.is_volume or not m.is_watertight or len(m.split())!=1 or abs(m.volume/shape.Volume()-1)>.001:
        raise ValueError(name+" mesh")
    if not np.allclose(m.bounds[0],0,atol=.02):raise ValueError(name+" origin")
    # Check horizontal sections on every 0.2 mm level, avoiding coincident faces.
    layers=np.arange(.097,m.extents[2],.2)
    for z in layers:
        line=trimesh.intersections.mesh_plane(m,np.array([0.,0.,1.]),np.array([0.,0.,z]))
        pts=line.reshape(-1,3)
        if not len(pts) or np.any(np.unique(pts.round(5),axis=0,return_counts=True)[1]%2):
            raise ValueError((name,z,"section"))
    return dict(size=m.extents.round(4).tolist(),solid_PETG_g=round(shape.Volume()*.00127,3),
                closed_slices=len(layers),watertight=True,triangles=len(m.faces))

def build():
    S.mkdir(exist_ok=True);P.mkdir(exist_ok=True)
    shapes=parts()
    checks={k:one(P,k,s) for k,s in shapes.items()}
    a=assembly(shapes)
    tests=0
    for i,j in itertools.combinations(a,2):
        overlap=a[i].intersect(a[j]).Volume()
        if overlap>1e-4:raise ValueError((i,j,overlap))
        tests+=1
    kit=cq.Assembly(name="Far_gate_experiment")
    for name,s in a.items():
        color=(.92,.92,.86) if "mark" in name else ((.16,.17,.23) if name=="screen" else (.06,.49,.57))
        kit.add(s,name=name,color=cq.Color(*color))
    path=HERE/"bench.step"
    kit.export(str(path))
    back=cq.importers.importStep(str(path)).val()
    if not back.isValid() or len(back.Solids())!=len(a):raise ValueError("assembly")
    info=dict(parts=checks,assembly_solids=len(a),interference_checks=tests,
              slot_each_side_mm=.2,screen_bottom_mm=3.,center_spacing_mm=72.,paper_mm=PAPER,
              solid_g=sum(checks[k]["solid_PETG_g"] for k in ("F01","F01","F02","F03","F04","F04")))
    (HERE/"inspection.json").write_text(json.dumps(info,indent=2),"utf8")
    print(info)

if __name__=="__main__":build()
