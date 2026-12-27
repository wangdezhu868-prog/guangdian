"""1:1 vector floor artwork. Front/rear use an identical local chart rotated 180 degrees."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
from pypdf import PdfReader
import csv,math,json
from itertools import product
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"targets"
OUT.mkdir(exist_ok=True)
DARK="#19374c"; GAUGE="#006f70"; RIVAL="#a73900"; GREY="#6b7984"
rows=list(csv.DictReader((ROOT.parent/"electronics"/"rig_targets.csv").open(encoding="utf8")))
front=[r for r in rows if r["camera"]=="front"]
assert len(front)==10 and all(int(r["z_mm"])==17 for r in front)
goals=[(x,y) for x,y in product((450,650,950,1100),(0,160,-160))]
def page(name,w,h):
    c=Canvas(str(OUT/name),pagesize=(w*mm,h*mm))
    c.setTitle("GDX bench | "+name)
    return c

def start(c):
    c.scale(mm,mm)
    c.setLineWidth(.18)
    c.setStrokeColor(HexColor(DARK))
    c.setFillColor(HexColor(DARK))

def tx(c,x,y,t,size=3,col=DARK):
    c.setFont("Helvetica",size)
    c.setFillColor(HexColor(col))
    c.drawString(x,y,str(t))

def cross(c,x,y,col=DARK,r=4):
    c.setStrokeColor(HexColor(col)); c.setLineWidth(.22)
    c.line(x-r,y,x+r,y); c.line(x,y-r,x,y+r)
    c.circle(x,y,r/2,stroke=1,fill=0)

def ruler(c,x,y):
    c.setStrokeColor(HexColor(DARK));c.setLineWidth(.2)
    c.line(x,y,x+100,y)
    for i in range(0,101,10):c.line(x+i,y-1.8,x+i,y+1.8)
    tx(c,x+110,y-1,"100 mm  |  ACTUAL SIZE  |  no scaling",3)

def plan(c):
    c.setStrokeColor(HexColor("#cbd4da"));c.setLineWidth(.08)
    for y in range(-900,901,50):c.line(-150,y,1190,y)
    for x in range(-150,1191,50):c.line(x,-900,x,900)
    c.setStrokeColor(HexColor(DARK));c.setLineWidth(.32)
    c.rect(-147,-147,294,294)
    c.line(-150,0,1190,0);c.line(0,-900,0,900)
    tx(c,3,4,"O  (0,0)",4);tx(c,61,48,"+X  FRONT  > ",4);tx(c,3,117,"+Y LEFT",4)
    for x in (-116,116):
        cross(c,x,0,GAUGE)
        tx(c,x-8,-10,"LENS",3,GAUGE)
    for x,y in product((-98,98),(-37,37,-108,108)):
        cross(c,x,y,GREY,2.0)
    c.setStrokeColor(HexColor(GREY)); c.setDash(2,1)
    for x,y in product((-120,76),(-121,25)): c.rect(x,y,44,96)
    c.setDash()
    for y in range(-900,901,100):
        if abs(y)>150:tx(c,4,y+2,f"y {y}",3.6,GREY)
    for x in range(300,1191,100):
        tx(c,x,-7,f"x {x}",3.4,GREY)
    for i,x in enumerate([180.5,195,210,220,225,230,240,250,260,280]):
        c.line(x,-2,x,2)
        yy=11+(i%3)*10
        c.line(x,2,x,yy)
        tx(c,x-4,yy+1,str(x),2.6,DARK)
    for x in (180.5,260):
        c.setStrokeColor(HexColor(GREY));c.setDash(1.3,1.3)
        c.circle(x,0,33.5);c.setDash()
    cross(c,487.135,0,GAUGE,3)
    tx(c,473,7,"axis @ z17",3,GAUGE)
    for x,y in goals:
        n=x-147
        cross(c,n,y,RIVAL,4)
        tx(c,n+4,y+5,f"F {n} / {y}",3.0,RIVAL)
        c.setStrokeColor(HexColor(RIVAL));c.line(n,y-10,n,y+10)
        c.setDash(2,2);c.line(n,y+11,x,y+11);c.setDash()
        cross(c,x,y,RIVAL,2.5)
        tx(c,x-16,y+14,f"C {x} / {y}",3.0,RIVAL)
    for r in front:
        x,y=int(r["x_forward_mm"]),int(r["y_left_mm"])
        c.setStrokeColor(HexColor(GAUGE));c.setDash(1.5,1)
        c.circle(x,y,33.5)
        c.setDash();cross(c,x,y,GAUGE,6)
        tx(c,x-27,y+13,f'{r["usage"].upper()} {r["marker"]}    {x} / {y}',3.5,GAUGE)

def posters():
    c=page("floor_1to1.pdf",1340,1940)
    start(c);c.saveState();c.translate(150,970);plan(c);c.restoreState()
    tx(c,22,1915,"FRONT  /  plate center = O   |   local +x right, +y up   |   units mm   |   chess fiducials at z=17, rival front edge at z=0",6)
    ruler(c,22,18);c.showPage();c.save()
    c=page("desk_A4.pdf",297,210)
    for j,basey in enumerate((-90,90,-270)):
        for i in range(5):
            x0=-150+268*i
            start(c)
            c.saveState()
            mask=c.beginPath();mask.rect(14.5,15,268,180)
            c.clipPath(mask,stroke=0,fill=0)
            c.translate(14.5-x0,15-basey)
            plan(c);c.restoreState()
            c.setLineWidth(.15);c.rect(14.5,15,268,180)
            for x,y in product((14.5,282.5),(15,195)):cross(c,x,y,GREY,2.5)
            label=["M","N","S"][j]+str(i+1)
            tx(c,14.5,201,f"{label}    x=[{x0}, {x0+268}]    y=[{basey}, {basey+180}]    TRIM TO FRAME    |    +x RIGHT     +y UP     |     GDX   {j*5+i+1}/15",3.2)
            ruler(c,14.5,8)
            c.showPage()
    c.save()

def reference():
    c=page("reference_A4.pdf",210,297)
    start(c)
    tx(c,15,281,"GDX   /   1:1   /   Z CHECK   /   31 deg pitch",4)
    c.rect(20,20,29,250)
    for z in range(251):
        width=17 if z in (140,240) else 9 if z%10==0 else 6 if z%5==0 else 2
        c.line(20,z+20,20+width,z+20)
        if z%10==0:tx(c,39,z+19,z,2.7)
    tx(c,57,260,"Lens nominal 240",3.4,GAUGE)
    tx(c,57,160,"Deck top 140",3.4,GAUGE)
    c.setStrokeColor(HexColor(GAUGE))
    c.line(74,98,174,98);c.line(174,98,174,98+100*math.tan(math.radians(31)))
    c.line(74,98,174,98+100*math.tan(math.radians(31)))
    tx(c,100,80,"100 mm run / 60.086 mm rise",3.2,GAUGE)
    tx(c,100,106,"31 deg",3.5,GAUGE)
    tx(c,62,219,"Reference target cross: fill the groove flush.",3)
    tx(c,62,205,"Use B05 on top of the floor, never on another disc.",3)
    tx(c,62,192,"B06: align the lower end of the stripe to F, not C.",3)
    tx(c,62,177,"The floor marker itself is not a z=17 target.",3,RIVAL)
    ruler(c,14,10);c.showPage()
    start(c)
    c.setStrokeColor(HexColor(DARK))
    c.rect(30,98,147,147)
    c.line(30,171.5,177,171.5);c.line(103.5,98,103.5,245)
    tx(c,30,258,"147 x 147 mm / cut 4 quadrants from card for a 294 mm square",3.7)
    tx(c,30,81,"Join four edges with tape. Mark the midpoint of the front edge.",3.2)
    tx(c,30,69,"B06 lies entirely behind the leading edge. Remove before unmarked trials.",3.2)
    ruler(c,14,10);c.showPage();c.save()

def table():
    with (OUT/"rival_ground.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow("camera,center_x_mm,center_y_mm,near_x_mm,near_y_mm,ground_z_mm,observed_u,observed_v".split(","))
        for name,k in (("front",1),("rear",-1)):
            for x,y in goals:w.writerow([name,k*x,k*y,k*(x-147),k*y,0,"",""])
    for name,ct,w,h in [("desk_A4.pdf",15,297,210),("floor_1to1.pdf",1,1340,1940),("reference_A4.pdf",2,210,297)]:
        pdf=PdfReader(OUT/name)
        assert len(pdf.pages)==ct
        for page in pdf.pages:
            assert abs(float(page.mediabox.width)/mm-w)<.01 and abs(float(page.mediabox.height)/mm-h)<.01
            assert "100 mm" in page.extract_text()
        print(name,ct,w,h)
if __name__=="__main__":
    posters()
    reference()
    table()
