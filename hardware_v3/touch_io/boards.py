"""Generate two editable KiCad 6 two-layer boards and independent planar geometry checks.

Coordinate convention for the head only: layout right = mechanical +Y, down = +X.
Component side is +Z. Electrical verification still requires KiCad DRC and a prototype.
"""
from pathlib import Path
import itertools
import math
import csv
import json
from shapely.geometry import box,LineString,Point
from shapely.ops import unary_union

OUT=Path(__file__).parent/"boards"
OUT.mkdir(exist_ok=True)


def fmt(x):
    return f"{x:.4f}".rstrip("0").rstrip(".")


def xy(x,y): return fmt(x)+" "+fmt(y)


class Board:
    def __init__(self,name,w,h):
        self.name,self.w,self.h=name,w,h
        self.foots={}
        self.traces=[]
        self.vias=[]
        self.text=[]
        self.copper=[]
        self.holes=[]

    def pad(self,ref,value,num,net,x,y,w,h,drill=0,bottom=False,paste=True):
        shape="circle" if drill and w==h else "rect"
        g=Point(x,y).buffer(w/2,resolution=24) if shape=="circle" else box(x-w/2,y-h/2,x+w/2,y+h/2)
        side="B" if bottom else "F"
        self.copper.append((net or "_"+ref+"-"+str(num),"FB" if drill else side,g,ref+"."+str(num)))
        self.foots.setdefault(ref,dict(value=value,side=side,pads=[]))["pads"].append(
            (num,net,x,y,w,h,drill,shape,paste))

    def hole(self,x,y,d,dy=None):
        self.holes.append((x,y,d,dy or d))

    def line(self,net,layer,width,*pts):
        pts=list(pts)
        for a,b in zip(pts,pts[1:]):
            if a==b: continue
            self.traces.append((net,layer,width,a,b))
            self.copper.append((net,layer,LineString([a,b]).buffer(width/2),f"trace{a}-{b}"))

    def via(self,net,x,y):
        self.vias.append((net,x,y))
        self.copper.append((net,"FB",Point(x,y).buffer(.36),f"via{x},{y}"))

    def check(self):
        errors=[]
        bound=box(.3,.3,self.w-.3,self.h-.3)
        rows=self.copper
        connected=list(range(len(rows)))
        def root(i):
            while connected[i]!=i: i=connected[i]
            return i
        minimum=100.
        for i,(net,side,g,t) in enumerate(rows):
            if not bound.contains(g): errors.append(("board",net,t))
            for x,y,d,h in self.holes:
                clearance=Point(x,y).buffer(3.35 if self.name=="head" else 2.47)
                if clearance.intersects(g): errors.append(("screw",net,t))
            for j in range(i):
                other,layer,q,u=rows[j]
                if not set(side)&set(layer): continue
                dist=g.distance(q)
                if other==net:
                    if dist<1.e-5: connected[root(i)]=root(j)
                elif dist<.19-1e-6:
                    errors.append((round(dist,3),net,t,other,u))
                else: minimum=min(minimum,dist)
        n={r[0] for r in rows}
        for net in n:
            if len({root(j) for j in range(len(rows)) if rows[j][0]==net})>1:
                errors.append(("open",net))
        for e in errors[:60]: print(self.name,*e)
        if errors: raise ValueError(f"{self.name} {len(errors)} layout errors")
        return dict(board=self.name,footprints=len(self.foots),routes=len(self.traces),vias=len(self.vias),
                    signal_nets=len([s for s in n if not s.startswith("_")]),
                    openings=0,min_copper_gap_mm=round(minimum,4),
                    scope="2D copper geometry and same-net connectivity. Check pinout, courtyard, mask, fab DRC in KiCad.")

    def write(self):
        ver=self.check()
        nets=sorted({k for k,_,_,_ in self.copper if not k.startswith("_")})
        n={s:i+1 for i,s in enumerate(nets)}
        lines=['(kicad_pcb (version 20211014) (generator pcbnew)',
               '(general (thickness 1.6)) (paper "A4")',
               '(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (34 "B.Paste" user) (35 "F.Paste" user)',
               '(36 "B.SilkS" user) (37 "F.SilkS" user) (38 "B.Mask" user) (39 "F.Mask" user) (44 "Edge.Cuts" user))',
               '(setup (pad_to_mask_clearance 0)) (net 0 "")']
        lines.extend(f'(net {i} "{s}")' for s,i in n.items())
        table=[]
        for ref,fp in self.foots.items():
            value=fp["value"]
            side=fp["side"]
            pads=fp["pads"]
            cx=sum(r[2] for r in pads)/len(pads)
            cy=sum(r[3] for r in pads)/len(pads)
            if ref=="Q1": cy=29.5
            lines.append(f'(footprint "M294:{ref}" (layer "{side}.Cu") (at {xy(cx,cy)})')
            for kind,v in (("reference",ref),("value",value)):
                lines.append(f'(fp_text {kind} "{v}" (at 0 0) (layer "{side}.SilkS") hide (effects (font (size 0.7 0.7) (thickness 0.12))))')
            for num,net,x,y,w,h,drill,shape,paste in pads:
                if drill:
                    attrs=f'thru_hole {shape} (at {xy(x-cx,y-cy)}) (size {xy(w,h)}) (drill {fmt(drill)}) (layers "*.Cu" "*.Mask")'
                else:
                    stencil=f' "{side}.Paste"' if paste else ""
                    attrs=f'smd {shape} (at {xy(x-cx,y-cy)}) (size {xy(w,h)}) (layers "{side}.Cu" "{side}.Mask"{stencil})'
                spec=f'(net {n[net]} "{net}")' if net else ""
                lines.append(f'(pad "{num}" {attrs} {spec})')
                table.append((ref,value,side,num,net,x,y,w,h,drill))
            lines.append(')')
        for i,(x,y,w,h) in enumerate(self.holes):
            typ="circle" if w==h else "oval"
            bore=fmt(w) if w==h else "oval "+xy(w,h)
            lines.append(f'(footprint "M294:mount" (layer "F.Cu") (at {xy(x,y)})')
            lines.append(f'(fp_text reference "H{i+1}" (at 0 0) (layer "F.SilkS") hide (effects (font (size 1 1) (thickness 0.15))))')
            lines.append(f'(pad "" np_thru_hole {typ} (at 0 0) (size {xy(w,h)}) (drill {bore}) (layers "*.Cu" "*.Mask")))')
        for net,layer,width,a,b in self.traces:
            lines.append(f'(segment (start {xy(*a)}) (end {xy(*b)}) (width {width}) (layer "{layer}.Cu") (net {n[net]}))')
        for net,x,y in self.vias:
            lines.append(f'(via (at {xy(x,y)}) (size 0.72) (drill 0.35) (layers "F.Cu" "B.Cu") (net {n[net]}))')
        for s,x,y,size in self.text:
            lines.append(f'(gr_text "{s}" (at {xy(x,y)}) (layer "F.SilkS") (effects (font (size {size} {size}) (thickness 0.12))))')
        lines.append(f'(gr_rect (start 0 0) (end {xy(self.w,self.h)}) (layer "Edge.Cuts") (width 0.05) (fill none))')
        lines.append(')')
        (OUT/(self.name+".kicad_pcb")).write_text("\n".join(lines)+"\n",encoding="ascii")
        with (OUT/(self.name+"_pins.csv")).open("w",newline="",encoding="ascii") as f:
            writer=csv.writer(f)
            writer.writerow(["ref","value","side","pin","net","x_mm","y_mm","pad_w","pad_h","drill_mm"])
            writer.writerows([list(fmt(z) if isinstance(z,float) else z for z in r) for r in table])
        return ver


def head():
    b=Board("head",22,12)
    for x in (3.,19.): b.hole(x,6,2.4,4.4)
    for i,(net,x,y) in enumerate((("A",8.45,4.9),("K",8.45,7.1),("E",13.55,7.1),("C",13.55,4.9)),1):
        b.pad("U1","EE-SX1320",i,net,x,y,2.,1.6)
    for i,net in enumerate("AKEC"):
        b.pad("J1","wire",i+1,net,8.+2*i,1.3,1.4,2.,paste=False)
    for i,net in enumerate("EC"):
        b.pad("R1","10k 0603",i+1,net,12.75+1.6*i,10.25,.95,.95)
    b.line("A","F",.28,(8.,1.3),(8.,3.5),(8.45,4.),(8.45,4.9))
    b.line("K","F",.28,(10.,1.3),(10.,7.1),(8.45,7.1))
    b.line("E","F",.28,(12.,1.3),(12.,7.1),(13.55,7.1),(13.55,8.6),(12.75,9.4),(12.75,10.25))
    b.line("C","F",.28,(14.,1.3),(14.,3.5),(13.55,4.),(13.55,4.9),(15.3,4.9),
           (15.3,9.3),(14.35,10.25))
    b.text=[(s,8.+2*i,3.,.62) for i,s in enumerate("AKEC")]
    b.text.extend([("1",6.75,4.9,.63),("10K",10.,10.3,.7)])
    return b


def carrier():
    b=Board("carrier",65.,42.)
    for x in (2.5,62.5):
        for y in (3.,39.): b.hole(x,y,2.8)
    power="P3V3"
    ground="GND"
    pico={3:ground,8:ground,13:ground,17:"PWM",18:ground,20:"SYNC",21:"MISO",22:"CS",23:ground,
          24:"CLK",25:"MOSI",28:ground,36:power,38:ground}
    for i in range(1,41):
        x,y=(56.63-(i-1)*2.54,2.11) if i<=20 else (8.37+(i-21)*2.54,19.89)
        b.pad("U1","Pico headers",i,pico.get(i,""),round(x,3),y,1.64,1.64,1.)
    top=[power,power,ground,"CLK","MISO","MOSI","CS",ground]
    for i in range(8):
        x=round(25.86+2.54*i,3)
        b.pad("U2","MCP3208-CI/P",i+1,"CH"+str(i),x,31.81,1.66,1.66,.95)
        b.pad("U2","MCP3208-CI/P",16-i,top[i],x,24.19,1.66,1.66,.95)
        j=9.75+6.5*i
        a,k,e,c=(j-2.25,j-.75,j+.75,j+2.25)
        for p,net in enumerate(("A"+str(i),"K",ground,"CH"+str(i))):
            b.pad("J"+str(i),"wire",p+1,net,a+p*1.5,40.,1.25,1.25,.78)
        for side,u,net,val in (("A",a,"A"+str(i),"470R"),("C",c,"CH"+str(i),"1k5")):
            b.pad("R"+side+str(i),val+" 0603",1,power,u,36.4,.95,.95)
            b.pad("R"+side+str(i),val+" 0603",2,net,u,38.,.95,.95)
            b.line(net,"F",.25,(u,38.),(u,40.))
        b.line("CH"+str(i),"B",.23,(x,31.81),(x,33.),(c,38.45),(c,40.))
        b.line("K","F",.33,(k,40.),(k,41.17))
        b.line(ground,"B",.33,(e,40.),(e,41.17))
        b.text.append((str(i),j,35.1,.72))
    b.line(power,"F",.4,(7.5,36.4),(59.,36.4),(59.,21.6),(46.47,21.6),(46.47,19.89))
    b.line("K","F",.34,(6.5,30.65),(6.5,41.17),(54.5,41.17))
    b.line(ground,"B",.34,(10.5,41.17),(58.8,41.17),(58.8,18.),(51.55,18.),(51.55,19.89))
    # DMN2056U SOT23, pin 3 at bottom. The three pads face away from LED bus.
    for i,(net,x,y) in enumerate((("G",7.45,28.35),(ground,5.55,28.35),("K",6.5,30.65)),1):
        b.pad("Q1","DMN2056U",i,net,x,y,.95,1.35)
    def part(ref,value,x,y,net1,net2,back=False):
        for i,(pad,net) in enumerate(((y-.8,net1),(y+.8,net2)),1):
            b.pad(ref,value+" 0603",i,net,x,pad,.95,.95,bottom=back)
    part("RG","1k",8.35,25.75,"PWM","G")
    part("RP","100k",6.25,25.75,ground,"G")
    part("RS","2k2",5.5,11.35,"SYNC","GP17_IN")
    b.pad("J9","sync data",1,"GP17_IN",4.25,16.,1.7,1.7,1.)
    b.pad("J9","sync data",2,ground,1.71,16.,1.7,1.7,1.)
    for i,x in enumerate((23.35,21.65,19.95)):
        part("C"+str(i+1),("1u","100n","4u7")[i],x,24.99,power,ground,True)
    b.line(power,"B",.34,(19.95,24.19),(28.4,24.19))
    b.line(power,"F",.45,(19.95,36.4),(19.95,25.6),(21.36,24.19),(25.86,24.19))
    b.line(ground,"B",.45,(19.95,25.79),(30.94,25.79),(30.94,24.19))
    b.line(ground,"B",.45,(30.94,25.79),(43.64,25.79),(43.64,24.19))
    b.line(ground,"B",.34,(43.64,24.19),(49.,24.19),(51.55,21.64),(51.55,19.89))
    b.line(ground,"B",.34,(13.45,19.89),(13.45,18.),(51.55,18.))
    b.line(ground,"B",.34,(26.15,19.89),(26.15,18.))
    b.line(ground,"B",.34,(51.55,2.11),(51.55,18.))
    b.line(ground,"B",.34,(13.45,2.11),(13.45,4.),(51.55,4.))
    for x in (26.15,38.85): b.line(ground,"B",.34,(x,2.11),(x,4.))
    b.line("MISO","F",.25,(8.37,19.89),(8.37,21.5),(9.37,22.5),(36.02,22.5),(36.02,24.19))
    b.line("CS","F",.25,(10.91,19.89),(10.91,17.),(12.41,15.5),(41.16,15.5),(42.66,17.),
           (42.66,21.4),(41.1,22.96),(41.1,24.19))
    b.line("CLK","B",.25,(15.99,19.89),(15.99,21.),(16.59,21.6),(33.48,21.6),(33.48,24.19))
    b.line("MOSI","F",.25,(18.53,19.89),(18.53,21.),(19.13,21.6),(38.56,21.6),(38.56,24.19))
    b.line("SYNC","F",.25,(8.37,2.11),(8.37,7.68),(5.5,10.55))
    b.line("GP17_IN","F",.25,(5.5,12.15),(5.5,14.75),(4.25,16.))
    b.line("PWM","F",.25,(15.99,2.11),(15.99,8.),(6.5,17.49),(6.5,23.1),(8.35,24.95))
    b.line("G","F",.25,(6.25,26.55),(8.35,26.55))
    b.line("G","F",.25,(7.45,26.55),(7.45,28.35))
    b.line(ground,"F",.3,(5.55,28.35),(4.6,27.4),(4.6,24.95),(6.25,24.95))
    b.line(ground,"F",.3,(4.6,24.95),(1.71,22.06),(1.71,16.))
    b.line(ground,"B",.3,(1.71,16.),(1.71,11.5),(9.21,4.),(13.45,4.))
    b.text.extend([("1",56.6,4.2,.8),("M294  A-K-E-C",44.,34.,.75),("GP17",3.3,13.6,.65),
                   ("MCP3208    1",28.,30.,.64),("USB  ->",60.7,8.25,.65)])
    return b


if __name__=="__main__":
    data=[b.write() for b in (head(),carrier())]
    (OUT/"checks.json").write_text(json.dumps(data,indent=2)+"\n",encoding="ascii")
    print(data)
