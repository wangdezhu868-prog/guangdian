"""Parametric desktop tilt plate and independently adjustable lens saddle."""
from settings import *
import cadquery as cq
from pathlib import Path
import math

HERE=Path(__file__).resolve().parent
O=(0,0,0)
X,Y,Z=(1,0,0),(0,1,0),(0,0,1)
def box(x,y,z,dx,dy,dz):
    return cq.Solid.makeBox(dx,dy,dz,(x,y,z))
def cyl(x,y,z,d,h,axis=Z):
    return cq.Solid.makeCylinder(d/2,h,(x,y,z),axis)
def washer(x,y,z,outer,inner,h,axis=Z):
    return cyl(x,y,z,outer,h,axis).cut(cyl(x,y,z,inner,h,axis))
def oriented(s,side):
    return s if side>0 else s.mirror("XZ")
def slot(x,y,z,l,d,h):
    return cq.Workplane("XY",origin=(x,y,z)).slot2D(l,d).extrude(h).val()
def hexagon(x,y,z,af,h):
    return cq.Workplane("XY",origin=(x,y,z)).polygon(6,af/cos(pi/6)).extrude(h).val()
def cradle():
    s=box(-10,-34,10,128,68,6)
    leg=box(-10,26,-9,78,8,20)
    for x in (0,PIVOT):
        leg=leg.cut(cyl(x,25,0,5.5,10,Y))
    s=s.fuse(leg,leg.mirror("XZ"))
    for y in (-24,24):
        s=s.cut(slot(SADDLE,y,9,20,3.6,9))
    s=s.cut(cyl(FOOT,0,9,7.,10))
    # Tie-down slots for strain relief. The camera ribbon never enters either hole.
    for y in (-19,19):s=s.cut(slot(0,y,9,12,3.2,9))
    return s.clean()
def tower():
    s=box(-15,34.5,-38,85,27,6).fuse(box(-15,34.5,-33,85,8,44))
    for x in (-5,58):s=s.cut(cyl(x,53,-39,4.6,9))
    # Straight chord for 3-9 degrees. Max deviation from true arc is 0.077 mm.
    mid=radians(6);h=radians(3)
    x=PIVOT*cos(h)*cos(mid);z=-PIVOT*cos(h)*sin(mid)
    lock=cq.Workplane("XZ",origin=(x,43,z)).slot2D(2*PIVOT*sin(h)+5.8,5.8,-96).extrude(10).val()
    return s.cut(cyl(0,34,0,5.5,9,Y),lock).clean()
def prop(x=SADDLE):
    def yz(points):
        return cq.Workplane("YZ",origin=(x-5,0,0)).polyline(points).close().extrude(10).val()
    peak=V_BOTTOM+17*tan(pi/6)
    s=box(x-5,-29,16,10,58,4).fuse(yz([(-17,19),(17,19),(17,peak),(0,V_BOTTOM),(-17,peak)]))
    for y in (-24,24):s=s.cut(cyl(x,y,15,3.6,6))
    return s.clean()
def nut_plate():
    s=box(89,-17,-38,38,34,8)
    s=s.cut(hexagon(ARM,0,-39,8.35,5.4),cyl(ARM,0,-39,5.6,10))
    for x,y in JACK:s=s.cut(cyl(x,y,-39,4.6,10))
    return s
def coupon():
    # Along X left to right. Front row 3.6, 4.6, 5.5, 7.0, 8.8 and M5 pocket.
    s=box(0,0,0,119,30,8)
    for j,d in enumerate((3.6,4.6,5.5,7.,8.8)):s=s.cut(cyl(10+18*j,9,-1,d,10))
    s=s.cut(hexagon(105,10,-1,8.35,5.4),cyl(105,10,-1,5.6,10))
    s=s.cut(slot(22,22,-1,20,3.6,10),slot(59,22,-1,12,5.8,10))
    return s
def plates():
    p=tower()
    return {"H01":cradle(),"H02L":p,"H02R":p.mirror("XZ"),"H03":prop(),
            "H04":nut_plate(),"H05":coupon()}

def wood(upper=False):
    if upper:
        s=box(-46,-90,-50,202,180,12)
        for x,y in TOWER+JACK:s=s.cut(cyl(x,y,-51,4.6,14))
        s=s.cut(cyl(ARM,0,-51,5.8,14))
        for x,y in RODS:s=s.cut(cyl(x,y,-51,9,14))
    else:
        s=box(-67,-110,12,244,220,18)
        for x,y in RODS:s=s.cut(cyl(x,y,11,9,20))
    return s

def tilt(shape,pitch,pivot):
    return shape.rotate(O,Y,pitch).translate((0,0,pivot))
def camera_envelope():
    # Mechanical clearance volumes, not fabrication drawings. Axis 32.97 above shoe.
    z=DECK_TOP+CAMERA
    foot=box(26.28,-6.1,16,11.44,12.2,16)
    foot=foot.cut(cyl(FOOT,0,15,6.65,7))
    pcb=box(18,-19,z-19,8,38,38)
    mount=cyl(25,0,z,36,19,X)
    # Provisional barrel projection, check at both focus stops.
    lens=cyl(44,0,z,39,50,X)
    return dict(camera_shoe=foot.fuse(pcb,mount).clean(),lens=lens)

def hardware(parts,angle=6.,height=240.,saddle=SADDLE):
    v=setting(height,angle)
    p=v["pivot_z"];j=v["tip_center_z"]
    fixed={"base":wood(False)}
    upper={"table":wood(True),"tower_L":parts["H02L"],"tower_R":parts["H02R"],"nut_plate":parts["H04"]}
    moving={"cradle":parts["H01"],"prop":parts["H03"].translate((saddle-SADDLE,0,0))}
    moving.update(camera_envelope())
    for i,(x,y) in enumerate(RODS):
        fixed["rod_"+str(i)]=cyl(x,y,1,8,220)
        fixed["foot_"+str(i)]=cyl(-50 if x<0 else 160,-92 if y<0 else 92,0,18,12)
        for a,z in enumerate((3.6,30)):fixed[f"base_washer_nut_{i}_{a}"]=washer(x,y,z,18,8.2,8.4)
        for a,z in enumerate((-58.4,-38)):upper[f"table_washer_nut_{i}_{a}"]=washer(x,y,z,18,8.2,8.4)
    for i,(x,y) in enumerate(TOWER+JACK):
        head=-31 if i<4 else -29
        upper[f"bolt_M4_{i}"]=cyl(x,y,head-30,4,30).fuse(cyl(x,y,head,7,4))
        upper[f"flat_M4_{i}"]=washer(x,y,head-1,9,4.3,1)
        upper[f"bottom_M4_{i}"]=washer(x,y,-56,9,4.3,6)
    upper["nut_M5"]=hexagon(ARM,0,-38,8,4).cut(cyl(ARM,0,-39,5.2,6))
    upper["jack_lock"]=washer(ARM,0,-55.4,11,5.2,5.4)
    # Model a 65 mm M5 cut stud and cap with radius 4 dome. Jam pair at bottom.
    fixed["jack"]=cyl(ARM,0,j-67,5,65)
    cap=cyl(ARM,0,j-8,9.4,8).fuse(cq.Solid.makeSphere(4,(ARM,0,j)))
    fixed["cap"]=cap.cut(cyl(ARM,0,j-9,5.2,7.5))
    fixed["jam"]=washer(ARM,0,j-12,9.4,5.2,4)
    fixed["drive_nuts"]=washer(ARM,0,j-66.5,9.4,5.2,8)
    moving["camera_1_4"]=cyl(FOOT,0,7.5,6.35,12.7).fuse(cyl(FOOT,0,3,12.5,4.5))
    moving["screw_spacer"]=washer(FOOT,0,7.5,14,6.8,2.5)
    for side in (-1,1):
        for x in (0,PIVOT):
            name=f"_{x}_{side}"
            shapes={
                "axle_M5":cyl(x,18.5,0,5,25,Y).fuse(cyl(x,43.5,0,8.5,5,Y)),
                "outside_M5":washer(x,42.5,0,11,5.3,1,Y),
                "inside_M5":washer(x,19,0,11,5.3,7,Y),
                "friction_M5":washer(x,34,0,12,5.3,.5,Y)}
            for key,s in shapes.items():moving[key+name]=oriented(s,side)
        y=side*24
        moving["prop_M3_"+str(side)]=cyl(saddle,y,4.6,3,16).fuse(cyl(saddle,y,20.6,5.5,3))
        moving["prop_washer_"+str(side)]=washer(saddle,y,20,7,3.4,.6)
        moving["prop_nut_"+str(side)]=washer(saddle,y,5.4,7,3.4,4.6)
        # 1 mm uncompressed rubber strips. The mating planes touch the 39 mm cylinder.
        dh=1./cos(pi/6)
        a=4.5;b=14.
        u=V_BOTTOM+a*tan(pi/6);w=V_BOTTOM+b*tan(pi/6)
        pad=cq.Workplane("YZ",origin=(saddle-4,0,0)).polyline([(a,u),(b,w),(b,w+dh),(a,u+dh)]).close().extrude(8).val()
        moving["rubber_"+str(side)]=oriented(pad,side)
    upper={k:s.translate((0,0,p)) for k,s in upper.items()}
    moving={k:tilt(s,angle,p) for k,s in moving.items()}
    return fixed,upper,moving
