"""Millimetre vector artwork. All centre positions are read from the public matrix."""
from __future__ import annotations
from pathlib import Path
from math import radians,cos,sin,hypot
import json,csv,os
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
from pypdf import PdfReader
from .matrix import ROOT,rows,GAPS,STATIONS,SIDES,HALF,turn

FONT="Desk"
INK="#132d40";GREY="#74818b";TEAL="#006d70";GLASS="#adc4c3";HOT="#b83d23"
COLD="#2163a4";PAPER="#f0f5f6";GOLD="#966514"
PROBES=[("N45",175,100),("D54",165,155),("31",280,250),("T31",265,210)]


def font():
    path=Path(os.environ.get("GAP_FONT","C:/Windows/Fonts/Deng.ttf"))
    pdfmetrics.registerFont(TTFont(FONT,str(path)))


def line(c,x,y,X,Y,col=INK,w=.17):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,y,X,Y)


def label(c,x,y,s,size=3,col=INK,align="left",deg=0):
    c.saveState();c.translate(x,y);c.rotate(deg)
    c.setFont(FONT,size);c.setFillColor(HexColor(col))
    {"left":c.drawString,"right":c.drawRightString,"center":c.drawCentredString}[align](0,0,str(s))
    c.restoreState()


def circle(c,x,y,r,col=INK,fill=False,w=.15):
    c.setLineWidth(w);c.setStrokeColor(HexColor(col));c.setFillColor(HexColor(col))
    c.circle(x,y,r,stroke=1,fill=int(fill))


def mark(c,x,y,angle,g):
    c.saveState()
    c.translate(x,y);c.rotate(angle)
    if g in (99,100,101):
        r=2.6 if g==100 else 1.3
        line(c,0,-r,0,r,HOT if g==100 else INK,.28 if g==100 else .17)
        circle(c,0,0,.2 if g==100 else .14,HOT if g==100 else INK,True,.07)
    else:
        col=TEAL if g in (95,105) else INK
        line(c,-1.4,0,1.4,0,col)
        line(c,0,-1.4,0,1.4,col)
        circle(c,0,0,.64,col)
    c.restoreState()


def scale(c,x,y,vertical=False):
    c.saveState();c.translate(x,y)
    if vertical:c.rotate(90)
    line(c,0,0,100,0,TEAL,.23)
    for j in range(101):
        l=3 if j%10==0 else 2 if j%5==0 else .9
        line(c,j,0,j,l,TEAL,.2 if j%10==0 else .10)
    for j in (0,50,100):label(c,j,4,str(j),2.6,TEAL,"center")
    label(c,74,4,"100 mm",2.7,TEAL,"center")
    c.restoreState()


def add_station(c,points,name,caption=True):
    a,b=points[0],points[-1]
    angle=a[2]
    tx,ty=cos(radians(angle)),sin(radians(angle))
    line(c,a[0]-33.5*tx,a[1]-33.5*ty,b[0]+2*tx,b[1]+2*ty,GLASS,.15)
    for x,y,alpha,g in points:mark(c,x,y,alpha,g)
    if caption:
        # Labelling outside the marks preserves 1 mm tick spacing.
        if angle:
            x,y=a[:2]
            label(c,x+10*tx-3*ty,y+10*ty+3*tx,name,2.85,INK,"center",angle)
        else:label(c,a[0]-16,a[1]+2.5,name,3.3,INK,"center")


def half(c,sign,items):
    page="A" if sign==1 else "B"
    side="正向半面" if sign==1 else "负向半面"
    def yy(v):return (15. if sign==1 else 282.)+sign*v
    def at(x,v,s,size=3,col=INK,align="left"):
        label(c,x,yy(v)-.36*size,s,size,col,align)
    c.scale(mm,mm)
    for g in GAPS:
        if g in (99,101):continue
        x=48.5+g
        for y0,y1 in ((0,4),(69,76),(116,123),(144,147)):
            line(c,x,yy(y0),x,yy(y1),GLASS,.1)
        at(x,8 if g not in (95,105) else 14,g,3,HOT if g==100 else INK,"center")
    line(c,15,yy(0),15,yy(147),INK,.5)
    line(c,15,yy(147),15,yy(269),GREY,.16)
    line(c,15,yy(0),189,yy(0),GREY,.17)
    for v in (0,72,120,147):
        line(c,12.8,yy(v),17.2,yy(v),INK,.33)
        circle(c,15,yy(v),.9)
    for s in STATIONS:
        group=[p for p in items if p["station"]==s and p["sheet"]==page]
        if s=="C" and sign<0:
            line(c,15,yy(0),189,yy(0),TEAL,.2)
            at(25,3,"C 对齐中缝",2.6)
        if not group:continue
        points=[(p["sheet_x_mm"],p["sheet_y_mm"],p["toe_angle_deg"],p["gap_mm"]) for p in group]
        add_station(c,points,s)
    # A4 sheets are independent. Turn the complete sheet without mirroring.
    at(21,31,"M294   /   GAP 100",5.8,INK)
    at(21,40,f"{page}   {side}",4.6,TEAL)
    at(21,49,"面中缝  C    ·    黑粗线  板外缘    ·    向右  远离车体",3.1)
    at(21,57,"每条射线从接触点向外，单位 mm。只转印棋心，拍摄前移除纸张。",3.0)
    at(21,64,"交叉圈为 0、20、35、60、85、95、105、115、140。三短线为 99、100、101。",2.8)
    if sign==1:scale(c,52,yy(87))
    else:scale(c,52,yy(81))
    if sign==1:scale(c,199.5,yy(21),True)
    else:scale(c,199.5,yy(121),True)
    at(47,99,"单点法    01  对中缝与外缘     02  转印目标点     03  复测棋心及半径",3.15)
    at(47,108,"转贴 F、L、B、R 时整张纸分别逆时针转 0°、90°、180°、270°。",3.15)
    for i,(name,x,y) in enumerate(PROBES):
        X,Y=15+x-147,yy(y)
        color=GOLD if name=="T31" else COLD
        c.setLineWidth(.22);c.setStrokeColor(HexColor(color));c.rect(X-1.15,Y-1.15,2.3,2.3)
        line(c,X-2.4,Y,X+2.4,Y,color,.15);line(c,X,Y-2.4,X,Y+2.4,color,.15)
        if name in ("N45","D54"):at(X-4,y+2,name,2.8,color,"right")
        else:at(X+3.6,y+1,name,2.8,color)
    at(21,225,"定位复核",4.3,TEAL)
    at(21,234,"蓝色方框    现装相机近端拟合点",3.0,COLD)
    at(21,241,"金色方框    T31 候选，须另行标定",3.0,GOLD)
    at(21,249,"板边距车心 147   /   棋面标高 17",3.)
    at(21,257,"打印 100%    A4 竖向    不适配页面",3.)
    at(21,265,"角部以板角为圆心，45° 只在 A 面。",2.9)
    at(197,265,"A4    "+page+"    /    1 : 1",3.2,GREY,"right")
    label(c,11,148,"贴齐板外缘",2.8,INK,"center",90)
    c.showPage()


def full(c):
    c.scale(mm,mm)
    middle=370.
    groups={}
    for r in rows():
        groups.setdefault((r["face"],r["station"]),[]).append((middle+r["x_forward_mm"],
            middle+r["y_left_mm"],r["outward_axis_from_body_x_deg"],r["gap_mm"]))
    for (f,s),pts in groups.items():
        add_station(c,pts,s,False)
    c.setLineWidth(.4);c.setStrokeColor(HexColor(INK))
    c.rect(middle-147,middle-147,294,294)
    for j,(f,a) in enumerate(zip(SIDES,("前","左","后","右"))):
        c.saveState();c.translate(middle,middle);c.rotate(j*90)
        line(c,70,0,147,0,INK,.3)
        label(c,104,6,f+"   "+a,9,TEAL,"center")
        for sid,y in (("72",72),("120",120),("147",147)):
            for sign in (1,-1):
                label(c,140,sign*(y-4),("P" if sign>0 else "M")+sid,3.8,INK,"right")
        c.restoreState()
    label(c,middle,417,"M294   /   576",12,INK,"center")
    label(c,middle,399,"机械车心    +X 向前    +Y 向左",5,TEAL,"center")
    line(c,356,370,384,370,INK,.3);line(c,370,356,370,384,INK,.3);circle(c,370,370,6)
    label(c,middle,333,"以棋心为印点    ·    板外缘至棋边 100 mm",4.2,INK,"center")
    label(c,middle,323,"从最近的叉圈向外，三条相邻刻度依次为 99 / 100 / 101",3.9,INK,"center")
    scale(c,26,26);scale(c,28,55,True)
    label(c,714,24,"740 × 740 mm    /    1 : 1    /    100%",5,INK,"right")
    c.showPage()


def build():
    font()
    out={}
    for name,w,h,count in (("halves_A4.pdf",210,297,2),("floor_740mm.pdf",740,740,1)):
        c=Canvas(str(ROOT/name),pagesize=(w*mm,h*mm),invariant=1)
        c.setTitle("Mini 294 / Gap 100 / "+name)
        if count==2:
            for i in (1,-1):half(c,i,[x for x in rows() if x["face"]=="F"])
        else:full(c)
        c.save()
        obj=PdfReader(ROOT/name)
        assert len(obj.pages)==count
        for p in obj.pages:
            assert abs(float(p.mediabox.width)/mm-w)<.001 and abs(float(p.mediabox.height)/mm-h)<.001
            assert "100 mm" in p.extract_text()
        out[name]=dict(page_count=count,width_mm=w,height_mm=h)
    (ROOT/"paper.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":build()
