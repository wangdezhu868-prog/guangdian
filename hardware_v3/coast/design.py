"""Slide coast fixture, all coordinates mm. World +X along slide, +Y right in top view.
Invert Y exactly once when importing the slide's mechanical coordinate frame.
"""
from pathlib import Path
import sys,math,json
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"near_touch"))
from fixture import cq,np,read,box,cyl,bbox,check,clr,tess,color,X,Y,Z,PETG
ROOT=HERE.parent

PARAM=dict(wall_x=[1020,1050,1120,1240,1320,1360],wall_center_y=428,wall_width=600,
           wall_thickness=6,carrier_thickness=9,heights=[60,300],guide_width=18,
           guide_height=12,bumper=2,piece_d=67,piece_h=17,label_outer=128/3)
def dim(p):
    assert 5<=p["wall_thickness"]<=10 and 8<=p["carrier_thickness"]<=12
    assert 1<=p["bumper"]<=4 and p["guide_width"]==18 and p["guide_height"]==12
    assert 66<=p["piece_d"]<=68 and 16<=p["piece_h"]<=18
    assert p["wall_width"]>=400 and min(p["heights"])>=55
    assert 1020<=min(p["wall_x"])<max(p["wall_x"])<=1360
    assert 21<p["label_outer"]<44

def hole_bottom(x,y,t):
    return cyl(x,y,-1,4.6,t+2).fuse(cq.Solid.makeCone(4.4,2.3,2.1,(x,y,0),Z))

def stop(p):
    # Fix from underneath a separate shop-made rail. Outer rail surface is y=0.
    a=box(0,66,-18,24,12,18).fuse(box(0,40,.4,24,.5,12),
                           box(0,66,-18,-14,18,21)).clean()
    return a.cut(*[cyl(x,-9,11,4.6,10) for x in (18,48)]).clean()

def gusset(x,y,z,length,height,t):
    return cq.Workplane("XZ",origin=(x,y+t,z)).polyline(
        [(0,0),(length,0),(0,height)]).close().extrude(t).val()

def bracket(p):
    f=box(0,96,-19,19,0,6).fuse(box(0,7,-19,19,6,50),
              *[gusset(7,y,6,69,43,4) for y in (-18,14)])
    return f.cut(*[cyl(x,0,-1,4.6,8) for x in (26,83)],
                 *[cyl(-1,0,z,4.6,10,X) for z in (15,36)]).clean()

def mask(p):
    # Used only to centre the paper identification marker before a run.
    h=p["piece_h"]+.45
    r=(p["label_outer"]+.7)*.5
    s=cyl(0,0,0,84,h+2.4).cut(cyl(0,0,-1,p["piece_d"]+.8,h+1),
                                     box(-r,r,-r,r,h-.2,h+3))
    return s.cut(cq.Workplane("XY",origin=(0,0,h-.2)).polyline(
        [(36,0),(43,4),(43,-4)]).close().extrude(3).val(),
        box(-43,-38,-.6,.6,h-.2,h+3)).clean()

def square():
    s=box(0,70,0,60,0,3).cut(box(15,62,14,46,-1,4))
    return s.fuse(box(0,3,0,60,3,23),*[gusset(3,y,3,39,20,3) for y in (5,52)]).clean()

def models(p=PARAM):
    dim(p)
    return dict(C01=stop(p),C02=bracket(p),C03=mask(p),C04=square())

def screw(x,y,top):
    return cq.Solid.makeCone(4.,2.,2.,(x,y,.4),Z).fuse(cyl(x,y,2.4,4,top-2,Z))

def nut(x,y,z,h=3.2,d=8.1):
    return cyl(x,y,z,d,h).cut(cyl(x,y,z-1,4.2,h+2))

def guide(p,parts):
    seat=812+p["bumper"]
    c=parts["C01"].translate((seat,285,0))
    rail=box(275,875,267,285,0,12)
    r=dict(C01=c,foam=box(812,seat,286,308,1,9))
    for i,q in enumerate((18,48)):
        x=seat+q
        rail=rail.cut(hole_bottom(x,276,12))
        r[f"bolt_stop{i}"]=screw(x,276,22)
        r[f"nut_stop{i}"]=nut(x,276,18)
    r["guide"]=rail
    return r

def stations(p):
    y=p["wall_center_y"]
    a=p["wall_width"]/2
    return [y-a+25,y,y+a-25]

def wall(p,parts,wx,h):
    W=p["wall_width"]
    Y=p["wall_center_y"]
    b=p["wall_thickness"];t=p["carrier_thickness"]
    a=wx+b
    panel=box(wx,a,Y-W/2,Y+W/2,0,h)
    base=box(a,a+100,Y-W/2-38,Y+W/2+38,0,t)
    r={}
    for i,y in enumerate(stations(p)):
        r[f"C02_{i}"]=parts["C02"].translate((a,y,t))
        for j,x in enumerate((a+26,a+83)):
            base=base.cut(hole_bottom(x,y,t))
            r[f"bolt_base{i}_{j}"]=screw(x,y,t+11)
            r[f"nut_base{i}_{j}"]=nut(x,y,t+6)
        if i==1:continue   # dry backing contact at centre; keep the impact face continuous
        for j,z in enumerate((t+15,t+36)):
            panel=panel.cut(cyl(wx-1,y,z,4.6,b+2,X))
            r[f"bolt_wall{i}_{j}"]=cyl(wx-3,y,z,7.6,3,X).fuse(cyl(wx,y,z,4,b+14,X))
            r[f"nut_wall{i}_{j}"]=cyl(a+7,y,z,8.1,3.2,X).cut(cyl(a+6,y,z,4.2,5,X))
    r.update(panel=panel,carrier=base)
    return r

def slide_ref():
    return {f"slide_{i}":s.mirror("XZ").translate((770,500,0))
            for i,s in enumerate(read(ROOT/"near_touch"/"seam.step"))}

def hue(k):
    if k.startswith("C0"):return (.11,.50,.50) if k.startswith("C02") else (.91,.45,.1)
    if k=="panel":return (.73,.80,.84)
    if k=="carrier":return (.87,.70,.49)
    if k=="foam":return (.22,.23,.25)
    if k=="guide":return (.39,.49,.61)
    if k=="piece":return (.88,.50,.18)
    if k=="second":return (.17,.31,.51)
    if k.startswith("slide"):return (.35,.54,.69)
    return (.44,.46,.55)
