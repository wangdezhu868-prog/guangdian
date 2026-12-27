"""Vector-only metric jig drawings. The paper is a layout guide, not a calibration standard."""
import math,subprocess,os
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader
from .reconcile import ROOT, SIGN, HALF, DATUM, BLOCK, STATION

NAVY="#143347"; TEAL="#007971"; BLUE="#2458A1"; ORANGE="#B44715"; LINE="#748B91"
LIGHT="#EAF3F3"; SAND="#FBF3E8"; WHITE="#FFFFFF"; PALE="#D4E2EA"

def page(path,w=210,h=297):
    global a,W,H
    W,H=w,h
    a=canvas.Canvas(str(ROOT/path),pagesize=(W*mm,H*mm),invariant=1)
    a.setTitle("M294 | " + path.stem if hasattr(path,"stem") else "M294 | "+path)
    a.scale(mm,mm)

def line(x,y,u,v,c=LINE,b=.2,dash=False):
    a.setStrokeColor(HexColor(c));a.setLineWidth(b)
    if dash:a.setDash(.95,.85)
    a.line(x,y,u,v);a.setDash()

def rect(x,y,w,h,fill=LIGHT,stroke=NAVY,b=.18):
    a.setLineWidth(b);a.setFillColor(HexColor(fill));a.setStrokeColor(HexColor(stroke))
    a.rect(x,y,w,h,stroke=1,fill=1)

def text(x,y,s,size=3,c=NAVY,bold=False,pos="left",rotate=0):
    a.saveState();a.setFillColor(HexColor(c));a.setFont("Demi" if bold else "Regular",size)
    a.translate(x,y);a.rotate(rotate)
    {"left":a.drawString,"right":a.drawRightString,"mid":a.drawCentredString}[pos](0,0,s.replace("−","-"))
    a.restoreState()

def cross(x,y,c=TEAL):
    line(x-2,y,x+2,y,c,.16);line(x,y-2,x,y+2,c,.16)

def finish():
    a.showPage();a.save()

def assembly():
    page("assembly.pdf",297,210)
    text(12,195,"双点测深治具   /   M294",7,NAVY,True)
    text(12,186,"固定板外侧测量    ·    断电静置    ·    无底盘改孔",3.7,TEAL,True)
    text(285,195,"H  /  01",6,TEAL,True,"right")
    text(285,186,"装配示意   |   尺寸 mm   |   不按图量取",3.4,LINE,False,"right")
    line(12,181,285,181,TEAL,.5)
    text(12,172,"01     校零时的俯视图",4.4,NAVY,True)
    x=lambda u:18+.45*(u-130)
    y=lambda v:97+.45*v
    def r(u,v,n,t,f=LIGHT,c=NAVY):
        rect(x(u),y(v),.45*n,.45*t,f,c)
    r(130,-150,20,300,LIGHT,TEAL);r(190,-150,15,300,PALE)
    for sign in SIGN:
        t=STATION*sign
        r(150,BLOCK*sign-6,40,12,SAND,ORANGE)
        r(181,t-14,65,28,"#F9D2AD",ORANGE)
        r(174,t-3.5,7,7,NAVY)
        r(210,t-8,150,16,PALE)
        r(150,t-1.5,60,3,BLUE)
        r(205,t+4,5,10,ORANGE,ORANGE)
        r(205,t-14,5,10,ORANGE,ORANGE)
        line(x(150),y(t),x(360),y(t),NAVY,.12,True)
        text(x(270),y(t)+6,("左点  +110" if sign>0 else "右点  −110"),3.3,BLUE,True)
        text(x(214),y(BLOCK*sign)-1.2,"H02   垫块中心  "+("+" if sign>0 else "−")+"135",3.2,ORANGE,True)
    line(13,y(-110),13,y(110),TEAL,.22)
    for s in SIGN:line(11,y(s*110),16,y(s*110),TEAL,.22)
    text(11,97,"220   测量基线",3.3,TEAL,True,"mid",90)
    text(x(143),97,"平直校零靠尺   300 × 20 × 30",3.7,TEAL,True,"mid",90)
    text(x(200),97,"15 × 15 方管   长 300",3.7,NAVY,True,"mid",90)
    text(62,122,"方管两端各向内 40 装测座。",3.5,NAVY,True)
    text(62,114,"两面共用同一把卡尺，依次测量。",3.3)
    text(62,106,"橙色垫块仅校零使用。",3.3,ORANGE,True)
    text(62,95,"测车时移走靠尺和两垫块。",3.3)
    text(62,87,"蓝色深度杆轻触上部固定板。",3.3)
    text(62,79,"换面时整体旋转 90°，沿用正负端。",3.3)
    text(62,68,"+n  向外  →       +t  向左  ↑",3.4,TEAL,True)
    line(134,25,134,173,PALE,.35)
    text(143,172,"02     测量状态的侧视图",4.4,NAVY,True)
    text(285,172,"挡肩沿深度杆分列两侧",3.1,ORANGE,True,"right")
    x=lambda n:n+9
    y0=112
    def q(n,z,d,h,f,c):
        rect(x(n),y0+z,d,h,f,c)
    q(144,3,3,46,LIGHT,TEAL)
    q(190,0,15,15,PALE,NAVY)
    q(191.5,1.5,12,12,WHITE,NAVY)
    q(181,15,65,6,"#F9D2AD",ORANGE)
    for n,d in [(181,8.3),(205,9)]:q(n,.8,d,14.2,"#F9D2AD",ORANGE)
    q(205,21,5,6,SAND,ORANGE)
    q(178,5.5,12,4,NAVY,NAVY);q(174,4,4,7,NAVY,NAVY)
    q(210,21,61,3.5,PALE,NAVY);q(147,21.2,63,1.3,BLUE,BLUE)
    line(141,y0,285,y0,NAVY,.32)
    line(156,134,169,148,BLUE)
    text(159,151,"深度杆 z 21.2 至 22.5",3.2,BLUE,True)
    line(242,132,255,150,ORANGE)
    text(256,151,"H01   测座",3.4,ORANGE,True)
    text(221,139,"尺端靠 n 210",3.1)
    text(221,117,"紧定到位，避免方管变形",3.1)
    text(160,115,"M4 × 12",3.1)
    text(143,105,"实心板  n 147      /      触板固定上缘  n 145.8      /      内侧方管面  n 190",3.45,TEAL,True)
    line(143,99,285,99,PALE,.35)
    text(143,90,"03     先校零，再读两点",4.4,NAVY,True)
    for i,(title,desc) in enumerate([
        ("装夹","螺母压入六角窝。卡尺深度杆居中穿过 8 宽槽。"),
        ("校零","实量两块长度 L−、L+。读 Z−、Z+ 后撤去靠尺和垫块。"),
        ("对位","站位相对轮轴中心放样。先核查板厚、平行度及测高。"),
        ("读数","轻触一次即退，记录 D−、D+。重装复测并检查回零。"),
        ("撤具","清点测座、方管和量具。实车上电前全部撤离。")]):
        text(144,80-i*10,title,3.7,TEAL,True)
        text(159,80-i*10,desc,3.55)
    text(143,26,"差动近似值     0.5°  /  1.92 mm       1°  /  3.84 mm       2°  /  7.68 mm",3.75,BLUE,True)
    line(12,19,285,19,TEAL,.4)
    text(12,11,"仅用于静置标定，双卡尺为两个测点的包络示意。量角需独立测轮轴与固定板的安装偏差。",3.4,NAVY)
    text(285,11,"M294   /   HEADING JIG",3.2,LINE,True,"right")
    finish()
    subprocess.run(["pdftoppm","-singlefile","-png","-scale-to","1450",str(ROOT/"assembly.pdf"),str(ROOT/"assembly")],check=True)

def layout(zero):
    a.scale(mm,mm)
    m=148.5
    x=lambda n:n-70
    if zero:
        for sign in SIGN:
            c=m+sign*BLOCK
            rect(x(150),c-6,40,12,SAND,ORANGE)
            line(53,c,161,c,ORANGE,.15,True)
            text(49,c-1,"H02  "+("%+d"%int(sign*BLOCK)),3.1,ORANGE,True,"right")
            cross(x(170),c,ORANGE)
        rect(x(130),9,20,279,LIGHT,TEAL)
        text(x(141),m,"校零靠尺工作面  n 150   /   长边压在右线",3.7,TEAL,True,"mid",90)
    else:
        for theta,colour in [(2,ORANGE),(1,BLUE),(.5,TEAL),(0,NAVY)]:
            for s in ([1] if theta==0 else SIGN):
                r=math.radians(theta*s)
                u=lambda t:x(HALF/math.cos(r)-t*math.tan(r))
                line(u(-123),m-123,u(123),m+123,colour,.14 if theta else .28)
                t=123
                xe=u(t);zl=77-{0:0,.5:11,1:22,2:33}[theta]*s
                line(xe,m+t,zl,m+t+6,colour,.16)
                text(zl,m+t+7.6,("%+g°"%(theta*s)) if theta else "0°",3,colour,True,"mid")
        text(16,266,"+t  左",3.4,NAVY,True)
        text(16,27,"−t  右",3.4,NAVY,True)
        text(34,215,"轮轴零位时",3.3,NAVY,True,"mid")
        text(34,208,"固定板外平面",3.3,NAVY,True,"mid")
        text(34,201,"n 147",3.3,TEAL,True,"mid")
        line(50,207,77,207,LINE,.15,True)
        text(34,99,"正角逆时针",3.3,NAVY,True,"mid")
        text(34,92,"左侧深度增加",3.3,NAVY,True,"mid")
        text(34,85,"沿 +n 观察",3.3,NAVY,True,"mid")
        text(16,14,"先用直角尺和钢尺转印基准，撤掉纸后再测量。细线只供摆位。",3.3,NAVY)
    rect(x(DATUM),9,15,279,LIGHT,NAVY)
    text(x(199),m,"方管 15 × 15   /   内面与左线重合   /   两端各超出本纸 1.5",3.25,NAVY,True,"mid",90)
    for s in SIGN:
        v=m+s*STATION
        line(15,v,190,v,TEAL,.18,True)
        text(16,v+2.4,"t  "+("%+d"%int(s*STATION)),3.2,TEAL,True)
        for u in [x(147),x(190),x(205),x(210),x(246)]:
            cross(u,v,TEAL)
        for d in (-14,14):line(x(181),v+d,x(246),v+d,ORANGE,.18)
        for n in (181,246):line(x(n),v-14,x(n),v+14,ORANGE,.18)
        text(141,v+5,"H01  宽 28",3.1,ORANGE,True)
    line(10,m,192,m,LINE,.2,True)
    text(15,m+2,"中心线  t 0",3.2,TEAL,True)
    text(142,218,"M294   "+("01 校零" if zero else "02 放样"),4.1,NAVY,True)
    text(142,208,"1 : 1     A4     100%",3.4,TEAL,True)
    text(142,200,"右方  +n   /   上方  +t",3.2)
    text(142,190,"基线 220    测点 ±110",3.2)
    text(142,182,"内面 n 190    尺端 n 210",3.2)
    text(142,172,"方管长 300  超出纸面",3.2)
    text(142,163,"实测读数按表格填写",3.2)
    text(142,127,"垂直校尺   100 mm",3.2,TEAL,True)
    text(142,118,"确认纵横等比后再转印",3.2)
    text(142,108,"仅适用于静置台架",3.2)
    text(142,98,"装夹前隔离动力",3.2)
    text(142,88,"移动前全部撤除",3.2)
    for vertical in [True,False]:
        p,q=(197,98.5) if vertical else (87,67)
        line(p,q,p+(not vertical)*100,q+vertical*100,NAVY,.23)
        for k in range(101):
            h=3 if k%10==0 else 1.8 if k%5==0 else 1
            u=p+(not vertical)*k;v=q+vertical*k
            line(u,v,u+vertical*h,v+(not vertical)*h,NAVY,.14)
    text(142,73,"水平校尺   100 mm",3.2,TEAL,True)
    a.showPage()

def main():
    d=os.environ.get("HEADING_FONT_DIR","C:/Windows/Fonts")
    for name,file in [("Regular","Deng.ttf"),("Demi","Dengb.ttf")]:
        pdfmetrics.registerFont(TTFont(name,os.path.join(d,file)))
    assembly()
    global a
    a=canvas.Canvas(str(ROOT/"layout_A4.pdf"),pagesize=(210*mm,297*mm),invariant=1)
    a.setTitle("M294 - 1:1")
    layout(True);layout(False)
    a.save()
    for f,count,w,h in [("assembly.pdf",1,297,210),("layout_A4.pdf",2,210,297)]:
        pdf=PdfReader(str(ROOT/f))
        assert len(pdf.pages)==count
        for page_ in pdf.pages:
            assert abs(float(page_.mediabox.width)/mm-w)<.001
            assert abs(float(page_.mediabox.height)/mm-h)<.001
            assert "M294" in page_.extract_text()
        print(f,count,w,h)

if __name__=="__main__":main()
