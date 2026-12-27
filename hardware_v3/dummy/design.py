"""Common dimensions. mm, CAD +x forward +y left, plan +X right +Y down."""
from pathlib import Path
import math

HERE=Path(__file__).resolve().parent
FIELD=(1500.,1000.)
START=(230.,500.)
OWN=294.
RIVAL=294.
RISER=260.
BOX_TOP=210.
PAD=3.
T=5.
CARD=50+2*50/6
OPTICAL={"front":(116.,0.,240.,31.),"near":(137.,-47.,240.,54.)}
SONAR=(145.,80.,157.4)
LIDAR=(0.,-6.,177.)  # optional reserved area, not a measured scanner
OFFSETS=(0.,80.,-80.,160.,-160.,260.,-260.,320.,-320.)
CENTERS=(344.,369.,394.,419.,450.,494.,500.,550.,570.,594.,650.,750.,794.,800.,850.,920.,950.,1050.,1100.)

# Part name, cut origin (top left), rectangle size. Triangles are cut
# from G2's single rectangle along its diagonal; the CAD contains both.
CUTS=(
 ("F1",2,4,294,207),("F2",298,4,294,207),
 ("S1",2,215,284,207),("S2",298,215,284,207),
 ("B1",2,426,284,284),("B2",298,426,284,284),
 ("T1",2,714,100,100),("T2",106,714,100,45),("T3",106,763,100,45),
 ("T4",210,714,90,45),("T5",210,763,90,45),
 ("G1",304,714,110,35),("G2",304,753,23,30),("I4",418,714,80,80))
# Component envelopes in target CAD coordinates x1,x2,y1,y2,z1,z2.
SHELL={
 "F1":(-147,-142,-147,147,3,210),"F2":(142,147,-147,147,3,210),
 "S1":(-142,142,142,147,3,210),"S2":(-142,142,-147,-142,3,210),
 "B1":(-142,142,-142,142,3,8),"B2":(-142,142,-142,142,205,210),
 "T1":(-50,50,-50,50,255,260),
 "T2":(-50,-45,-50,50,210,255),"T3":(45,50,-50,50,210,255),
 "T4":(-45,45,45,50,210,255),"T5":(-45,45,-50,-45,210,255),
 "G1":(105,110,-55,55,210,245)}
BOARD=(-40,40,-40,40,255,260)
FEET=tuple((x-15,x+15,y-15,y+15,0,3) for x in (-118,118) for y in (-118,118))


def shell_at(tag_mm):
    """Use either ring below T1. Upper ring adds 20 mm without moving the handle."""
    if tag_mm not in (240,260):
        raise ValueError("unsupported target marker height")
    boxes={}
    for key,(a,b,c,d,e,f) in SHELL.items():
        if key=="T1":
            boxes[key]=(a,b,c,d,tag_mm-5,tag_mm)
        elif key.startswith("T"):
            boxes[key+"a"]=(a,b,c,d,210,235)
            if tag_mm==260:
                boxes[key+"b"]=(a,b,c,d,235,255)
        else:
            boxes[key]=(a,b,c,d,e,f)
    return boxes


def check_cuts():
    for i,(name,x,y,w,h) in enumerate(CUTS):
        assert x>=0 and y>=0 and x+w<=594 and y+h<=841
        if name in SHELL or name=="I4":
            a,b,c,d,e,f=BOARD if name=="I4" else SHELL[name]
            assert sorted((b-a,d-c,f-e))==sorted((w,h,T))
        for _,xx,yy,ww,hh in CUTS[:i]:
            assert x>=xx+ww+2 or xx>=x+w+2 or y>=yy+hh+2 or yy>=y+h+2
    return sum(w*h for name,x,y,w,h in CUTS if name!="I4")/1e6


def pose(dx,left):
    return START[0]+dx,START[1]-left


def fit_on_floor(x,y,w=RIVAL,yaw_deg=0):
    a=math.radians(yaw_deg)
    h=w*(abs(math.cos(a))+abs(math.sin(a)))/2
    return h<=x<=FIELD[0]-h and h<=y<=FIELD[1]-h
