"""M294 compliant lower panels. All dimensions mm. Positive local y is A."""
from pathlib import Path
import sys,os,math
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"near"))
import geometry as g
from geometry import cq,np,box,cyl,turn,read,tess,overlap,X,Y,Z

PETG=.00127
PET=.00139
STOP=.55
YM=72
STATIONS=(36,108)
PADS=(27,117)
PIVOT=133.5
ANG=math.degrees(math.atan(STOP/96))
FACE=145.8
CORD=(46,98)
def flat(poly,z,h):
    return cq.Workplane("XY",origin=(0,0,z)).polyline(poly).close().extrude(h).val()

def holes(key):
    return [(8,24),(8,39),(136,24),(136,38)] if key=="A" else [(8,24),(8,39),(136,31),(136,45)]

def orient(s,key):
    return s if key=="A" else s.mirror("XZ")

def fixed(key):
    skin=flat([(144,.15),(FACE,.15),(FACE,FACE-.2),(144,143.8)],19.5,29.5)
    skin=skin.cut(*[box(143,148,y,y+16,24,43) for y in (38,90)])
    ribs=[box(140,144,15,127,46,49)]
    for y in STATIONS:
        ribs.extend([box(128.5,145.25,y-5,y+5,46,48.5),
                     box(128.5,138.5,y-5,y+5,40,46)])
    for y in PADS:
        ribs.extend([box(134.5,138.45,y-2,y+2,6,27),
                     box(134.5,145.25,y-2,y+2,24.75,27.5),
                     box(142,145.25,y-2,y+2,19.5,24.75)])
    for y,a,b in ((56,56,66.75),(84.5,77.25,88)):
        ribs.extend([box(125,139,a,b,4.4,8.4),box(125,139,y,y+3.5,8.4,26),
                     box(139,145.25,y,y+3.5,20,26)])
    s=skin.fuse(*ribs)
    cuts=[cyl(131.5,y,4,1.7,5) for y in (64,80)]+[cyl(142,y,45,1.6,6) for y in CORD]
    for y,z in holes(key):
        cuts.append(cyl(122,y,z,3.5,27,X).fuse(cq.Solid.makeCone(1.75,3.55,1.8,(144.35,y,z),X)))
    return orient(s.cut(*cuts).clean(),key)

def paddle():
    skin=flat([(145.4,.25),(147,.25),(147,145.85),(145.4,144.25)],3,15.5)
    ribs=[box(140,145.4,7,138,4,5.6),box(140,145.4,7,138,16.5,18.5)]
    for y in PADS:
        ribs.extend([box(139,145.4,y-2.5,y+2.5,6,18.5),
                     box(139.8,142,y-2.5,y+2.5,18.5,24)])
    for y in STATIONS:
        ribs.extend([box(128.5,145.4,y-5,y+5,8.5,11),
                     box(128.5,138.5,y-5,y+5,11,17)])
    vane=cq.Workplane("XZ",origin=(0,72.4,0)).polyline(
          [(132.575,12),(136,12),(136,15),(130.175,15)]).close().extrude(.8).val()
    ribs.extend([box(136,145.4,69.5,74.5,12,16.5),vane])
    return skin.fuse(*ribs).cut(*[cyl(142,y,16,1.6,4) for y in CORD]).clean()

def align():
    ribs=[box(143.5,147,y,y+12,18.5,19.5) for y in (35,96)]
    ribs.extend([box(141,147,2,142,z,z+3) for z in (0,49)])
    ribs.extend([box(144.5,147,-2,.15,20,49),box(145.6,147,-2,.25,3,18.5),
                 box(FACE,147,0,142,19.5,49)])
    return box(147,149.5,-2,142,0,52).fuse(*ribs).clean()

def stand():
    s=box(88,122,.15,144,0,6)
    for y in (8,136):
        s=s.fuse(box(120,135,y-6,y+6,5,19),box(120,144,y-6,y+6,19,21),
                 box(133,144,y-6,y+6,19,49))
    return s.cut(*[cyl(98,y,-1,4.6,10) for y in (27,117)],
                 *[cyl(122,y,z,3.5,27,X) for y,z in holes("A")]).clean()

def leaves():
    return {f"PET_{y}_{i}":box(x,x+.3,y-4,y+4,11,46)
            for y in STATIONS for i,x in enumerate((128.15,138.55))}

ELEC=HERE.parent/"touch_io"/"cad"
from functools import lru_cache
@lru_cache(maxsize=1)
def local():
    h=read(ELEC/"head_local.step")
    assert len(h)==11 and abs(h[0].BoundingBox().xlen-12)<.01
    return h

def detector(offset=0,key="A"):
    return {f"ele_{i:02d}":s.translate((131.5+offset,72 if key=="A" else -72,10))
            for i,s in enumerate(local())}

def fasteners(key="A",bench=False):
    # Nominal unthreaded cores of M2 self-tapping screws only. Nut/washers are not part of model.
    p={}
    for y in (64,80):
        p["M2_"+str(y)]=cyl(131.5,y,5,1.68,3.4).fuse(cyl(131.5,y,8.4,2,1.6),
            cyl(131.5,y,10,4.5,2)).clean()
    for y,z in holes(key):
        length=20 if bench else (16 if y==8 else 25)
        p[f"M3_{y}_{z}"]=cyl(145.6-length,y,z,3,length-1.5,X).fuse(
                 cq.Solid.makeCone(1.5,3,1.5,(144.1,y,z),X)).clean()
    return p

def move(s,d=0,a=0):
    return s.rotate((PIVOT,YM,0),(PIVOT,YM,1),a).translate((-d,0,0))

def module(stock,key="A",bench=False):
    # Model local A-leaf coordinates, then mirror to B. Fixed B has staggered holes.
    p={**leaves(),**fasteners(key,bench)}
    p.update(paddle=stock["T03a"],fixed=orient(stock["T01" if key=="A" else "T02"],key))
    p={k:orient(s,key) for k,s in p.items()}
    # EOL is on the same PCB side for both halves, no mirrored electronics required.
    p.update(detector(key=key))
    return p

def original():
    near={k:read(g.ROOT/"step"/(k+".step"))[0] for k in ("D54","D54_keeper")}
    return g.components("D54",near,g.original())

def printed():
    a=paddle()
    return dict(T01=fixed("A"),T02=fixed("B"),T03a=a,T03b=orient(a,"B"),T04=align(),T04b=orient(align(),"B"),T05=stand())
