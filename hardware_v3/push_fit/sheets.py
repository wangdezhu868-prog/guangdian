"""A4 registration, ArUco targets and-scale drawing, all millimetres."""
import os,subprocess
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from pypdf import PdfReader
from ..heading_jig import sheets as g
from ..heading_jig.sheets import text,line,cross,rect,TEAL,NAVY,PALE,BLUE,LIGHT,SAND,WHITE,ORANGE,LINE
from .geometry import ROOT,TAGS,holes

CODES={4:["000000","001010","001000","010010","011100","000000"],
       6:["000000","010010","011100","000100","011100","000000"],
       7:["000000","011000","001000","011110","000100","000000"]}

def circle(x,y,r,c=TEAL,thick=.2):
    a=g.a;a.setLineWidth(thick);a.setStrokeColor(HexColor(c));a.circle(x,y,r,stroke=1,fill=0)

def start(name,w=210,h=297):
    g.a=canvas.Canvas(str(ROOT/name),pagesize=(w*mm,h*mm),invariant=1)
    g.a.setTitle(name)

def ruler():
    for x,y,h in [(47,12,False),(196,94,True)]:
        line(x,y,x+(not h)*100,y+h*100,NAVY,.2)
        for i in range(101):
            t=3 if i%10==0 else 1.8 if i%5==0 else 1.
            xx=x+(not h)*i;yy=y+h*i
            line(xx,yy,xx+h*t,yy+(not h)*t,NAVY,.15)
    text(151,11,"100 mm",3,TEAL,True)
    text(194,145,"100 mm",3,TEAL,True,"mid",90)

def board(second):
    a=g.a;a.scale(mm,mm)
    tx=(41 if second else 196);ty=148.5
    l,r=(-25,130) if second else (-180,-25)
    text(15,284,"PUSH   /   "+("02   前板" if second else "01   后板")+"      拼接线 x = -25    •    底板俯视    •    严格按 100% 打印",3.5,NAVY,True)
    for t in (-130,130):line(tx+l,ty+t,tx+r,ty+t,NAVY,.28)
    for x in [l,r]:
        line(tx+x,ty-130,tx+x,ty+130,ORANGE if x==-25 else NAVY,.26,x==-25)
    for y in [-80,0,80]:cross(tx-25,ty+y,ORANGE)
    line(tx+l,ty,tx+r,ty,LINE,.14,True)
    if second:
        line(tx,ty-130,tx,ty+130,LINE,.17,True);cross(tx,ty)
        text(tx+4,ty+4,"O  (0,0)",3.4,TEAL,True)
    else:
        for tag,(x,y) in TAGS.items():
            rect(tx+x-33.333,ty+y-33.333,66.666,66.666,LIGHT,TEAL)
            cross(tx+x,ty+y,TEAL)
            text(tx+x,ty+y+8,"ID "+str(tag),5,NAVY,True,"mid")
            text(tx+x,ty+y-10,f"({x}, {y})",3.5,NAVY,True,"mid")
    for name,x,y in holes():
        if not l<=x<=r:continue
        circle(tx+x,ty+y,2.3,BLUE)
        cross(tx+x,ty+y,BLUE)
        circle(tx+x,ty+y,4.5,LINE,.12)
    loc=70 if second else 35
    text(loc,171,"+X  前   →      +Y  左   ↑",3.5,TEAL,True)
    text(loc,161,"孔 4.6 穿透    底侧沉口 9",3.3,NAVY)
    text(loc,136,"不要在上表面沉孔",3.5,ORANGE,True)
    text(loc,125,"只钻台架底板，非实车板",3.3,NAVY)
    ruler();a.showPage()

def tags():
    a=g.a;a.scale(mm,mm)
    text(16,279,"03   /   上视相机标记",6,NAVY,True)
    text(16,268,"白边沿细线裁切，纸面右方一律朝前。只用于赛外标定。",3.6,TEAL,True)
    for i,x,y in [(6,56,214),(7,145,214),(4,56,112)]:
        size=(50. if i!=4 else 32.)/6.
        rect(x-4*size,y-4*size,8*size,8*size,WHITE,LINE,.1)
        a.setFillColor(HexColor("#000000"))
        for j,r in enumerate(CODES[i]):
            for k,v in enumerate(r):
                if v=="0":a.rect(x+(k-3)*size,y+(2-j)*size,size,size,fill=1,stroke=0)
        text(x,y-4*size-9,"ID "+str(i)+"    "+("黑边 50" if i!=4 else "黑边 32")+"    +X  →",3.6,NAVY,True,"mid")
    text(99,132,"ID6   固定于台架左侧",3.7,TEAL,True)
    text(99,122,"ID7   固定于台架右侧",3.7,TEAL,True)
    text(99,112,"ID4   单枚棋子顶面居中",3.7,TEAL,True)
    text(99,96,"本试验 ID7 不贴在第二枚棋上",3.4,ORANGE,True)
    text(99,86,"地面五标复用 stop 的标定纸",3.4,NAVY)
    text(15,47,"打印后实量黑边、中心、厚度和标记面高度。贴标后重新称棋重。",3.5,NAVY)
    text(15,37,"两刚体标中心距 144，距台架零位向后 74，分别向左和向右 72。",3.5,NAVY)
    ruler();a.showPage()

def edge(side):
    a=g.a;a.scale(mm,mm)
    x=58;y=40 if side>0 else 251
    text(15,281,("04  左端" if side>0 else "05  右端")+"   /   棋心放样   ·   只对准起点，转印后撤纸",4.5,NAVY,True)
    line(x,y,x,y+side*146.8,NAVY,.6)
    line(x,y+side*146.8,x-31,y+side*146.8,NAVY,.6)
    line(x,y,x+116,y,LINE,.17,True);cross(x,y)
    line(x+73.5,y-10,x+73.5,y+side*190,TEAL,.17,True)
    text(20,y+side*55,"推板前面  n 147",3.8,TEAL,True,"mid",90)
    text(x+6,y+5,"中缝   t 0",3.6,TEAL,True)
    text(x+76,y+5,"棋心距板 73.5",3.3,NAVY,True)
    text(92,y+side*36,"起步净距 40",3.4,NAVY,True)
    circle(x+73.5,y+side*72,33.5,LINE,.15)
    for j,t in enumerate((72,132,145,150,154,158)):
        yp=y+side*t
        line(x+62,yp,x+80,yp,NAVY,.15)
        for drift,col in ((0,NAVY),(-2,ORANGE),(2,TEAL)):
            xx=x+73.5
            line(xx-.8,yp+drift,xx+.8,yp+drift,col,.3)
        lane=y+side*(114+j*12) if j else yp
        line(x+81,yp,x+94,lane,LINE,.18)
        text(x+97,lane-1,("%+d"%(side*t)),3.3,NAVY,True)
    base=234 if side>0 else 34
    text(20,base+20,"横线为直推 Z 档的棋心，俯视 +X 向右，+Y 向上。",3.5,NAVY,True)
    text(20,base+11,"P 档在该横线上方 2 mm，M 档在该横线下方 2 mm。",3.5,TEAL,True)
    text(20,base+2,"密集刻度以横线及实测为准。导边装在待测端对侧。",3.5,NAVY)
    ruler();a.showPage()

def overview():
    start("assembly.pdf",297,210)
    a=g.a;a.scale(mm,mm)
    text(12,195,"M294   /   固定航向斜推台架",6.8,NAVY,True)
    text(285,195,"俯视   ·   左端测试   ·   P 档",4.2,TEAL,True,"right")
    line(12,186,285,186,TEAL,.45)
    scale=.335
    x=lambda v:80+scale*v
    y=lambda v:108+scale*v
    def r(u,v,w,h,c,b=NAVY):
        rect(x(u),y(v),w*scale,h*scale,c,b,.25)
    r(-180,-130,310,260,LIGHT,LINE)
    for i,(u,v) in TAGS.items():
        r(u-33.33,v-33.33,66.66,66.66,WHITE,TEAL)
        text(x(u),y(v)-1,"ID"+str(i),4.5,TEAL,True,"mid")
    for u,v,w,h in [(99,99,45,45),(99,-144,45,45),(92,-14,52,28),(-14,92,28,52),(-14,-144,28,52)]:
        r(u,v,w,h,SAND,ORANGE)
    for u,v,w,h in [(144,-146.8,3,293.6),(.15,144,146.65,3),(.15,-147,146.65,3)]:
        r(u,v,w,h,TEAL,TEAL)
    for name,u,v in holes():
        if name.endswith("_L"):continue
        circle(x(u),y(v),.86,NAVY,.25)
    line(x(-171),y(-174.6),x(-27),y(-167.4),BLUE,.55)
    for u in (-171,-27):line(x(u),y(-108),x(u),y(-171+.05*(u+99)),BLUE,.4)
    line(x(-171),y(-108),x(-27),y(-108),BLUE,.4)
    line(x(-208),y(-183),x(260),y(-159.6),NAVY,2.6)
    circle(x(220.5),y(156),33.5*scale,ORANGE,.5)
    text(x(220.5),y(156)-1.2,"ID4",4.2,ORANGE,True,"mid")
    cross(x(0),y(0));line(x(-200),y(0),x(255),y(0),LINE,.15,True)
    text(20,115,"手推  →",3.8,TEAL,True)
    text(39,56,"P03P  /  导向边",3.3,BLUE,True)
    text(20,33,"外侧直尺沿斜边放置，移动 400，横移 +20。",3.6,NAVY,True)
    for j,(label,desc) in enumerate([
       ("01    复用原固定面","正前两片，左右各加前半片。距台面 3。"),
       ("02    P01 角座 × 2","最高孔改从座顶放入 M3 方螺母。"),
       ("03    P02 中座 × 3","角座、中座均以两颗 M4 底部沉头固定。"),
       ("04    P03 导边 × 1","装在测试端对侧。Z 直行，P 左移，M 右移。"),
       ("05    双标记测姿","顶标间距 144。比较棋心移动、旋转和板端偏移。")]):
        text(178,171-30*j,label,4.2,NAVY,True)
        text(178,161-30*j,desc,3.4)
    line(12,22,285,22,TEAL,.4)
    text(12,12,"无底盘手动试验   /   电机隔离   /   仅为装配示意，尺寸以 STEP 和实测为准",3.6,TEAL,True)
    a.showPage();a.save()
    subprocess.run(["pdftoppm","-png","-singlefile","-scale-to","1300",str(ROOT/"assembly.pdf"),str(ROOT/"assembly")],check=True)

def main():
    folder=os.environ.get("HEADING_FONT_DIR","C:/Windows/Fonts")
    for k,f in [("Regular","Deng.ttf"),("Demi","Dengb.ttf")]:
        pdfmetrics.registerFont(TTFont(k,os.path.join(folder,f)))
    start("check_A4.pdf");board(False);board(True);tags();edge(1);edge(-1);g.a.save()
    o=PdfReader(str(ROOT/"check_A4.pdf"))
    assert len(o.pages)==5
    for p in o.pages:
        assert abs(float(p.mediabox.width)/mm-210)<.001 and abs(float(p.mediabox.height)/mm-297)<.001
    overview()
if __name__=="__main__":main()
