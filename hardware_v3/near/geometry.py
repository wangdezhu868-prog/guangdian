"""Near-field mounts in the Mini light assembly frame. mm, +X front, +Y left."""
from pathlib import Path
import os,sys,math,itertools
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
sys.dont_write_bytecode=True
import numpy as np
import cadquery as cq
from OCP.BRepMesh import BRepMesh_IncrementalMesh

ROOT=Path(__file__).resolve().parent
LIGHT=ROOT.parent/"mechanical"/"light"
BENCH=ROOT.parent/"bench"
O=(0,0,0)
X,Y,Z=np.eye(3).tolist()
ANG={"M31":(116,0,240,31),"N45":(124,0,240,45),"D54":(137,-47,240,54)}
HOLES=list(itertools.product([84,112],[-16,16]))
PCB=list(itertools.product([-10.5,10.5],[-12.5,0]))
KEYS=["N45","D54"]
VARIANTS={"M31":["M31"],"N45":["N45"],"D54":["M31","D54"]}

def read(p):
    return [s for v in cq.importers.importStep(str(p)).vals() for s in v.Solids()]

def box(x,X,y,Y,z,Z):
    return cq.Solid.makeBox(X-x,Y-y,Z-z,(x,y,z))

def cyl(x,y,z,d,l,axis=Z):
    return cq.Solid.makeCylinder(d/2,l,(x,y,z),axis)

def pose(s,key):
    x,y,z,t=ANG[key]
    return s.rotate(O,Y,t).translate((x,y,z))

def turn(s,j=2):
    return s.rotate(O,Z,j*90)

def overlap(s,t):
    a,b=s.BoundingBox(),t.BoundingBox()
    if any(min(getattr(a,u+"max"),getattr(b,u+"max"))-max(getattr(a,u+"min"),getattr(b,u+"min"))<1.e-5 for u in "xyz"): return 0.
    return s.intersect(t).Volume()

def sensor(key):
    s=box(-9.5,-8.3,-12.5,12.5,-14.5,9.5)
    for y,z in PCB: s=s.cut(cyl(-10,y,z,2.2,3,X))
    return pose(s.fuse(cyl(-8.3,0,0,13.4,11.2,X)),key)

def back(key):
    s=box(-17,-13,-22,22,-17,4)
    s=s.cut(box(-18,-12,-8.2,8.2,-18,-1.5))
    for y,z in PCB:s=s.cut(cyl(-18,y,z,2.45,7,X))
    return pose(s,key)

def leg(poly,slot,y):
    def xz(p,y,h):
        return cq.Workplane("XZ",origin=(0,y,0)).polyline(p).close().extrude(h).val()
    return xz(poly,y,6).cut(xz(slot,y+1,8))

def n45():
    base=box(78,118,-22,22,140,144).cut(box(84,112,-10,10,139,145))
    for x,y in HOLES:
        base=base.cut(cyl(x,y,139,3.5,6))
    legs=[]
    for y in (-16,22):
        p=leg([(92,140),(103,140),(103,202),(114,236),(114,248),(103,248),(103,237),(92,203)],
              [(95,154),(100,154),(100,202),(95,202)],y)
        p=p.cut(cq.Workplane("XZ",origin=(0,y+1,0)).polyline(
            [(97,209),(102,209),(110.5,235),(105.5,235)]).close().extrude(8).val())
        legs.append(p)
    return base.fuse(back("N45"),*legs).clean()

def d54():
    # Preserve all 05 mounting surfaces and its complete optical datum.
    old=read(LIGHT/"step"/"05_cam_bridge.step")[0]
    arm=box(95,132,-32,-17,140,144).fuse(box(106,132,-69,-29,140,144))
    arm=arm.cut(cyl(112,-16,139,3.5,7),cyl(110,-45,139,3.5,7),
                box(122,128,-59,-35,139,145))
    legs=[]
    for y in (-25,-63):
        # Recess the upright closest to the primary pupil. A straight post
        # at x=128 would vignette the lower-right corner of the 31 deg view.
        shift=4 if y==-25 else 0
        p=leg([(117,140),(128,140),(128,166),(128-shift,186),(128-shift,250),
               (117-shift,250),(117-shift,186),(117,166)],
              [(120,154),(125,154),(125,166),(125-shift,186),(125-shift,191),
               (120-shift,191),(120-shift,186),(120,166)],y)
        legs.append(p.cut(box(120-shift,125-shift,y-7,y+1,198,233)))
    # Low lateral web, joining both towers outside camera and FPC spaces.
    web=box(98,122,-28,-19,144,155).cut(cyl(112,-16,143,8.2,15))
    return old.fuse(arm,web,back("D54"),*legs).clean()

def clip():
    # Locates in the factory relief of the G10 plate. No new deck hole.
    s=box(104,128,-51,-39,134.5,138.5)
    # Keep the lip short of the 1.5 mm board plane to allow clamping.
    return s.fuse(box(105,114,-50,-40,138.5,139.65)).cut(cyl(110,-45,134,3.5,7)).clean()

def gauge(t):
    return cq.Workplane("XY").polyline([(0,0),(70,0),(70,70*math.tan(math.radians(t)))]).close().extrude(4).val()

def small_mark():
    s=cyl(0,0,0,32,17)
    for x,y in [(9,.65),(.65,9)]: s=s.cut(box(-x,x,-y,y,16.6,18))
    return s.clean()

def tess(s):
    BRepMesh_IncrementalMesh(s.wrapped,.045,False,.135,False)
    p,f=s.tessellate(.045,.135)
    return np.asarray([v.toTuple() for v in p]),np.asarray(f)

def original():
    a=read(LIGHT/"mounted.step")
    assert len(a)==39
    assert len(a[16].Solids())==1 and a[16].BoundingBox().zlen>110
    assert abs(a[17].BoundingBox().ylen-25)<.001 and a[17].BoundingBox().xmin>90
    assert abs(a[31].BoundingBox().zmax-140)<1.e-3 and a[31].BoundingBox().xlen>280
    return {f"light_{i:02d}":s for i,s in enumerate(a) if i not in (16,17)}

def components(key,parts,base):
    items=dict(base)
    items["bridge"]=parts[key] if key!="M31" else read(LIGHT/"step"/"05_cam_bridge.step")[0]
    for name in VARIANTS[key]:
        items["camera_"+name]=sensor(name)
    if key=="D54":items["clip"]=parts["D54_keeper"]
    return items

def envelopes():
    e={f"sonar_{j}":turn(box(116,146,54,106,140,170),j) for j in range(4)}
    e["stop"]=box(-102.5,-57.5,-133,-99,140,205)
    return e
