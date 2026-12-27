"""TAL220B reaction fixture, dimensions in mm. Origin = centreline of front contact."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT.parent/"near"))
from geometry import cq,np,box,cyl,X,Y,Z,O,read,turn,overlap
sys.path.pop(0)
from itertools import product,combinations
from math import sqrt
# TAL220B. Confirm these dimensions and threads against the purchased part.
WIDTH=12.7
LENGTH=55.
PITCH=40.
LOW=10.5
HIGH=LOW+PITCH
BACK=15+WIDTH
POST=BACK+8
GAP=.50
ANCHOR=list(product((54,118),(-36,36)))
STOPS=(-30,30)
MARKERS={0:(0,0),1:(300,0),2:(300,200),3:(0,200),5:(150,0)}
MID=-18+LOW

def xz(points,y,thick):
    return cq.Workplane("XZ",origin=(0,y,0)).polyline(points).close().extrude(thick).val()

def fixture():
    base=box(POST,129,-46,46,0,6)
    core=box(POST,POST+8,-21,21,5,60)
    boss=box(BACK,POST,-6,6,HIGH-6,HIGH+6)
    s=base.fuse(core,boss)
    for y in (-15.8,21.8):
        s=s.fuse(xz([(POST+7,5),(69,5),(POST+7,54)],y,6))
    s=s.cut(cyl(BACK-1,0,HIGH,5.6,19,X))
    for y in STOPS:
        s=s.fuse(box(20,44,y-8,y+8,0,20)).cut(cyl(19,y,LOW,4.6,27,X))
    for x,y in ANCHOR:
        s=s.cut(cyl(x,y,-1,5.6,8))
    # Rear hand pads. Push only these two corners for a free sled trial.
    for y in (-44,27): s=s.fuse(box(124,129,y,y+17,5,15))
    # Replace mounting assumptions with two cable ties and an insulated flat bed.
    s=s.fuse(box(71,113,-16,16,5,9))
    for x in (80,104):
        s=s.cut(box(x-2.25,x+2.25,-21,21,-1,2.0))
        for y in (-21,18):s=s.cut(box(x-2.25,x+2.25,y,y+3,-1,7))
    return s.clean()

def pad():
    s=box(1,8,-47,47,3,19).fuse(box(8,15,-6,6,LOW-6,LOW+6))
    s=s.cut(cyl(0,0,LOW,5.6,16,X),cyl(0,0,LOW,10.4,6.5,X))
    return s.clean()

def beam():
    z=LOW-(LENGTH-PITCH)*.5
    s=box(15,BACK,-WIDTH*.5,WIDTH*.5,z,z+LENGTH)
    for h in (LOW,HIGH):
        s=s.cut(cyl(14,0,h,5.02,WIDTH+2,X))
    return s

def cradle():
    s=box(-56,54,-52,52,0,6).fuse(box(-26,-18,-46,46,5,46))
    for y in (-24,30):
        s=s.fuse(xz([(-51,5),(-25,5),(-25,43)],y,6))
    for y in (-36,36):
        s=s.cut(cyl(-28,y,17,5.6,12,X))
    for x,y in product((-44,42),(-42,42)):s=s.cut(cyl(x,y,-1,5.6,8))
    for y in (-26,26):s=s.cut(box(4,32,y-10,y+10,-1,7))
    return s.clean()

def tray():
    # 45 degree tapered walls. The small foot fits inside the 16 mm tall face.
    # Spread the mass onto both sides of the recessed M5 head. The foot must
    # bear on the reinforced plate, not flex its 0.8 mm facing into the hole.
    b=box(MID-6.5,MID+6.5,-15,15,135,137)
    body=cq.Solid.makeCone(5.5,22.,16.5,(MID,0,137),Z)
    lip=cyl(MID,0,153.5,44,5.5).cut(cyl(MID,0,155.5,39,6))
    return b.fuse(body,lip).clean()

def parts():
    return dict(C01_frame=fixture(),C02_plate=pad(),C03_skin=box(0,.8,-47,47,3,19),
                C04_cradle=cradle(),C05_tray=tray(),
                C06_marker=box(-17,17,-17,17,0,17).cut(box(-14,14,-14,14,-1,14)))

def horizontal(p):
    objs={k:s for k,s in p.items() if k[:3] in ("C01","C02","C03")}
    objs["tape_0p2"]=box(.8,1,-46.8,46.8,3.2,18.8).cut(cyl(.7,0,LOW,11,.5,X))
    objs["TAL220B"]=beam()
    objs["NAU7802_zone"]=box(72,112,-15,15,9,25)
    return objs

def bolts():
    # Smooth maximum envelopes including heads and nuts, no internal threads.
    b=dict(lower_M5x20=cyl(1.5,0,LOW,8.6,5,X).fuse(cyl(6.5,0,LOW,4.98,20,X)),
           upper_M5x25=cyl(POST+8,0,HIGH,8.6,5,X).fuse(cyl(POST-17,0,HIGH,4.98,25,X)))
    for y in STOPS:
        a=8+GAP
        b[f"M4_flat_{y}"]=cyl(a,y,LOW,4,40,X)
        for x in (16.8,44):
            b[f"lock_{y}_{x}"]=cyl(x,y,LOW,8.2,3.2,X).cut(cyl(x-.01,y,LOW,4.05,3.22,X))
    return b

def stand(s):
    # X becomes downward. The original rear edge rests at z=6.
    return s.rotate(O,Y,90).translate((-18,0,135))

def vertical(base,p):
    objs={k:stand(s) for k,s in base.items()}
    objs.update(C04_cradle=p["C04_cradle"],C05_tray=p["C05_tray"])
    for y in (-36,36):
        bolt=cyl(-31,y,17,8.6,5,X).fuse(cyl(-26,y,17,4.98,25,X))
        nut=cyl(-12,y,17,9.5,4.7,X).cut(cyl(-12.1,y,17,5.03,5,X))
        objs[f"M5_bolt_{y}"]=bolt
        objs[f"M5_nut_{y}"]=nut
    return objs
