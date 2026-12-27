"""Hand slide with actual T05 datum, D54 bridge and original head PCBs.
Millimetres; local +X forward, +Y left. The floor remains z=0 throughout.
"""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"tactile"))
import parts as tac
from parts import cq,np,box,cyl,read,orient,turn,g,tess,X,Y,Z,PETG,PET
sys.path.insert(0,str(OUT.parents[1]))
from hardware_v3.tactile.build import check,bbox,clr
import math,itertools

MAIN=((18,12),(38,12),(18,44),(38,44))
PAD=((98,27),(98,117))
SKID=((-26,44),(-7,44))
TOP=tuple(itertools.product((84,112),(-16,16)))
TAG=(4,161,6)
TRAVEL=420
BOARD=(147,.25,145.85)
def sink(x,y):
    return cyl(x,y,-1,4.6,9).fuse(cq.Solid.makeCone(4.4,2.3,2.1,(x,y,0),Z))

def nut(x,y,z,d=8.1,h=3.2,inner=4.2):
    return cyl(x,y,z,d,h).cut(cyl(x,y,z-.5,inner,h+1))

def floor_fix(x,y):
    b=cq.Solid.makeCone(4,2,2,(x,y,.4),Z).fuse(cyl(x,y,2.4,4,14))
    return {f"s_M4_{x}_{y}":b,f"n_M4_{x}_{y}":nut(x,y,12)}

def web(y):
    def s(p):return cq.Workplane("XZ",origin=(0,y+3,0)).polyline(p).close().extrude(6).val()
    return s([(-25,6),(39,6),(121,130),(76,130)]).cut(
             s([(-9,15),(36,15),(109,122),(78,122)]))

def mast():
    # Keep the front edge solid under both tie rows.
    base=box(-36,48,-54,54,0,6).cut(box(-23,8,-15,15,-1,7))
    for x,y in (*MAIN,*SKID):
        for y2 in (y,-y):
            base=base.cut(sink(x,y2))
    cap=box(74,122,-33,33,130,136)
    for x,y in TOP:cap=cap.cut(cyl(x,y,129,3.5,8))
    # Longitudinal rear grip also braces the two sloping webs.
    rear=box(-34,-18,-32,32,6,22)
    return base.fuse(web(27),web(-27),cap,rear).clean()

def deck():
    # Reproduce the x=144 front edge, including its occlusion of the piece top.
    return box(72,144,-109,69,136,140).cut(
        *[cyl(x,y,135,3.5,7) for x,y in (*TOP,(110,-45))]).clean()

def wing():
    floor=box(48.2,87.8,3,135,0,6).cut(box(56,80,51,101,-1,7))
    bars=[box(9,66,y-7,y+7,6,12) for y in (12,44)]
    bars+=[box(67,108,y-8,y+8,6,12) for y in (27,117)]
    bars+=[box(50,57,12,120,6,13)]
    s=floor.fuse(*bars)
    return s.cut(*[cyl(x,y,5,4.6,10) for x,y in (*MAIN,*PAD)]).clean()

def shoe():
    pad=box(-32,42,54.2,215,0,6).cut(box(-22,32,66,121,-1,7))
    ear=box(-32,0,37,63,6,12)
    rail=box(-32,42,203,215,6,9)
    pointer=cq.Workplane("XY",origin=(0,0,9)).polyline([(-4,204),(4,204),(0,214.8)]).close().extrude(1.5).val()
    s=pad.fuse(ear,rail,pointer)
    return s.cut(*[cyl(x,y,5,4.6,10) for x,y in SKID]).clean()

def stand(which):
    if which=="A":
        s=read(tac.HERE/"step"/"T05.step")[0]
    else:
        # Same T05 seat outline. Shift only the outer pair of holes upward 7 mm.
        s=tac.stand()
        for z in (24,38):s=s.fuse(cyl(133,136,z,3.5,11,X))
        for z in (31,45):s=s.cut(cyl(122,136,z,3.5,27,X))
    return orient(s.cut(*[sink(x,y) for x,y in PAD]).clean(),which)

def register():
    """Lift-off feeler gauge. The touching shoulders seat on T01 above the paddle."""
    s=box(220,228,19,125,0,5)
    for y in (24,120):
        s=s.fuse(box(151,221,y-5,y+5,0,5),
                 box(151,159,y-5,y+5,5,32),
                 box(145.8,151,y-5,y+5,25,32),
                 box(148,151,y-5,y+5,7,13))
    return s.clean()

def stock():
    # Reuse the released production solids without regenerating their print meshes.
    return {n:read(tac.HERE/"step"/(n+".step"))[0] for n in ("T01","T02","T03a","T03b")}

def printed():
    a=wing()
    return dict(N01=mast(),N02a=a,N02b=a.mirror("XZ"),N03=deck(),N04=shoe(),N05a=stand("A"),N05b=stand("B"),N06=register())

def bridge_fix():
    r={}
    for i,(x,y) in enumerate((*TOP,(110,-45))):
        bottom=126 if i<4 else 132
        h=130 if i<4 else 136
        r["M3_bridge_"+str(i)]=cyl(x,y,bottom,3,144-bottom).fuse(cyl(x,y,144,5.5,3))
        r["nut_bridge_"+str(i)]=nut(x,y,h-2.5,6.4,2.5,3.2)
    return r

def populate(p,original,dual=True,guide=True,front=True,with_screws=True):
    r={"N01":p["N01"],"N03":p["N03"],"D54_bridge":read(g.ROOT/"step"/"D54.step")[0],
       "D54_camera":g.sensor("D54")}
    if front:r["M31_camera"]=g.sensor("M31")
    if with_screws:r.update(bridge_fix())
    for key,sgn in [("A",1),("B",-1)][:2 if dual else 1]:
        head=tac.module(original,key,bench=True)
        if key=="B":
            assert abs(head["paddle"].Volume()-original["T03b"].Volume())<.001
            head["paddle"]=original["T03b"]
        for k,v in head.items():r[key+"_"+k]=v
        if with_screws:
            for y,z in tac.holes(key):
                # Hex flat parallel to the lower shelf for the z=24 mounting hole.
                r[f"nut_{key}_{y}_{z}"]=cq.Workplane("YZ",origin=(130.5,y*sgn,z)).polygon(
                        6,6.35).extrude(2.5).val().cut(cyl(130,y*sgn,z,3.2,4,X))
        for n in ("N02","N05"):
            name=n+key.lower();r[name]=p[name]
        if with_screws:
            for x,y in (*MAIN,*PAD):r.update(floor_fix(x,y*sgn))
    if guide:
        r["N04"]=p["N04"]
        if with_screws:
            for x,y in SKID:r.update(floor_fix(x,y))
    return r

def color(key):
    if key=="N06":return (.78,.39,.08)
    if key.startswith(("N01","N02")):return (.22,.40,.58)
    if key.startswith(("N03","N05")):return (.53,.67,.76)
    if key.startswith("N04"):return (.12,.49,.46)
    if key.endswith("_camera"):return (.15,.19,.25)
    if key.startswith("D54_bridge"):return (.95,.48,.08)
    if "M4" in key or "nut" in key:return (.44,.49,.57)
    if "piece" in key:return (.90,.72,.45)
    if key.startswith("rail"):return (.33,.39,.49)
    return clr(key)
