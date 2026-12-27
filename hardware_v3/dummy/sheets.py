"""One seven-page fabrication packet. No device calls."""
from pathlib import Path
import os,sys
sys.dont_write_bytecode=True
from design import HERE,CUTS,CARD
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader

INK="#112d40"
BODY="#3f5f72"
ACC="#006e6a"
WARN="#b14c15"
MUTE="#d0dee4"
LIGHT="#eff5f6"
PATH=HERE/"output"/"pdf"/"dummy_A4.pdf"
PATH.parent.mkdir(parents=True,exist_ok=True)


def text(c,x,y,line,sz=3.7,color=INK,center=False):
    c.setFont("CN",sz)
    c.setFillColor(HexColor(color))
    (c.drawCentredString if center else c.drawString)(x,y,line)


def ln(c,a,b,u,v,w=.20,col=INK):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(w)
    c.line(a,b,u,v)


def rect(c,x,y,w,h,color=INK,thick=.2,fill=None):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(thick)
    if fill:c.setFillColor(HexColor(fill))
    c.rect(x,y,w,h,stroke=1,fill=int(fill is not None))


def start(c,i,title,horiz=True):
    w,h=(297,210) if horiz else (210,297)
    c.setPageSize((w*mm,h*mm))
    c.scale(mm,mm)
    text(c,12,h-14,title,6.3,INK)
    text(c,w-60,h-13,"MINI   /   D06     %d / 7"%i,4,ACC)
    ln(c,12,h-18,w-12,h-18,.55,ACC)


def scale(c,x,y):
    ln(c,x,y,x+100,y)
    for u in range(0,101,10):
        ln(c,x+u,y-1.7,x+u,y+1.7)
    text(c,x+104,y-1,"100 mm",3.4,ACC)


def cover(c):
    start(c,1,"一张 A1 板材  /  排料与切割尺寸")
    x,y=12,15
    s=.2
    rect(c,x,y,594*s,841*s,INK,.2)
    for k,u,v,w,h in CUTS:
        left=x+u*s
        bottom=y+(841-v-h)*s
        rect(c,left,bottom,w*s,h*s,BODY,.13,LIGHT)
        if k=="G2":
            ln(c,left,bottom,left+w*s,bottom+h*s,.2,WARN)
        else:
            if k in ("T2","T3","T4","T5"):
                ln(c,left,bottom+25*s,left+w*s,bottom+25*s,.20,WARN)
                text(c,left+w*s/2,bottom+1.2,k,3,ACC,True)
            else:
                text(c,left+w*s/2,bottom+h*s/2-1,k,3.3 if h<110 else 5.6,ACC,True)
    text(c,140,178,"排料示意为 1:5，按下表实数裁切",5.7,WARN)
    text(c,140,166,"部件             数量      宽 × 高        安装方向",3.9,BODY)
    entries=[("F1 / F2","2","294 × 207","近端 / 远端"),
             ("S1 / S2","2","284 × 207","左右，夹在 F 之间"),
             ("B1 / B2","2","284 × 284","底 / 顶，嵌在四壁内"),
             ("T1","1","100 × 100","ID 6 台面"),
             ("T2 / T3","2","100 × 45","台座前后壁"),
             ("T4 / T5","2","90 × 45","台座侧壁"),
             ("G1","1","110 × 35","手推板"),
             ("G2","1","23 × 30","沿对角分成两片撑板"),
             ("I4","1","80 × 80","本车 ID 4 台面")]
    for j,row in enumerate(entries):
        b=155-10.0*j
        ln(c,140,b+6,284,b+6,.15,MUTE)
        for p,value in zip((140,176,199,229),row):
            text(c,p,b,value,3.8,INK)
    text(c,140,62,"另备 4 块 30 × 30 × 3 mm 平整软垫。",3.9,ACC)
    text(c,140,52,"板材用 5 mm 哑光纸面泡沫板。尺寸以 mm 计。",3.9)
    text(c,140,42,"顶标及地标另取 stop/markers_A4.svg。",3.9)
    text(c,140,32,"第 2 至 7 页用 A4 原尺寸打印，关闭适配与缩放。",3.9)
    text(c,140,21,"T2 至 T5 沿红线分成 25 和 20 mm 高两段。",4,WARN)
    text(c,12,9,"G2 为 G1 下方斜分小格。DXF 文件按 1:1 输出。",3.2,BODY)
    c.showPage()


def strip(c,axis,start,u,v,num,flip):
    # Trim to 250 mm. Ticks touch one edge. Print a mirror pair of ruler
    # strips, with the same increasing axis and opposite reading edges.
    rect(c,u,v,250,24,BODY,.15)
    sign=-1 if flip else 1
    z=v+24 if flip else v
    for t in range(251):
        n=start+t
        h=8 if n%25==0 else 5 if n%10==0 else 3.6 if n%5==0 else 1.8
        b=n%5==0
        ln(c,u+t,z,u+t,z+h*sign,.21 if b else .13,INK if b else BODY)
        if n%25==0:
            x=u+min(245,max(5,t))
            text(c,x,z+sign*11-1.1,str(n),3.3,INK,True)
    spots=(0,100,200,276,300,500,626) if axis=="X" else (260,500,740)
    for p in spots:
        if start<=p<=start+250:
            ln(c,u+p-start,z,u+p-start,z+sign*8,.4,WARN)
            if p%25:
                text(c,u+p-start,z+sign*16-1,str(p),3,WARN,True)
    label=axis+str(num)+("B" if flip else "A")
    text(c,u+4,z+sign*19-1.1,label+"    >",3.2,ACC)
    text(c,u+118,z+sign*19-1.1,
             ("gap" if axis=="X" else "Y world")+"    /    mm",3,ACC)


def marks(c):
    for i in (0,1):
        start(c,i+2,"纵向间隙尺  /  从本车前缘量到靶近面")
        text(c,14,182,"X1 至 X4 顺次端对端拼接，两把尺平行。增大方向朝场地右侧。初始车心 X=230，零刻度 X=377。",4)
        for j in range(2):
            k=i*2+j
            for b in (0,1):
                strip(c,"X",-50+250*k,23.5,143-67*j-b*29,k+1,b)
        text(c,14,31,"将刻度边贴近目标下沿的地面投影。红线标出四个静态间隙和两处往返点。",3.8,ACC)
        text(c,14,22,"移动本车后须同时读两车相对边的刻度并相减。偏航或横向错开时改用俯拍几何。",3.8,BODY)
        scale(c,14,12)
        text(c,168,11,"仅在固定或禁驱台架使用，先验证比例尺。",3.6,WARN)
        c.showPage()
    start(c,4,"横向位置尺  /  场地 Y 坐标")
    text(c,14,182,"Y1 至 Y3 端对端拼接，刻度增大方向朝俯视图下方。读前后侧面中线转印点，红线标出 260、500 与 740。",3.8)
    for j in range(3):
        for b in (0,1):
            strip(c,"Y",125+250*j,23.5,150-j*54-b*26.5,j+1,b)
    scale(c,14,10)
    text(c,152,9,"X 尺与 Y 尺分次摆放，换向前撤掉另一组。",3.7,WARN)
    c.showPage()


def top(c):
    start(c,5,"顶标对中  /  仅用于转印",False)
    text(c,13,269,"先量 100 mm。将外框与板边对齐，转印中心和纸标四角。",3.8,BODY)
    for cy,s,name in ((206,100,"ID 6"),(93,80,"ID 4")):
        x=74
        rect(c,x-s/2,cy-s/2,s,s)
        rect(c,x-CARD/2,cy-CARD/2,CARD,CARD,ACC,.3)
        for sign in (-1,1):
            ln(c,x+sign*46,cy,x+sign*3,cy,.13,BODY)
            ln(c,x,cy+sign*40,x,cy+sign*3,.13,BODY)
        text(c,x,cy-1.2,"+",4.8,WARN,True)
        text(c,133,cy+17,name+"    +X  >",5.3,ACC)
        text(c,133,cy+6,str(s)+" mm 正方形",4)
        text(c,133,cy-5,"内框 66.67 mm",4)
        text(c,133,cy-16,"正中心贴纸标",4)
    text(c,14,42,"不要直接把此页贴到靶上。黑边 50 mm，外围白边完整保留。",3.8,WARN)
    text(c,14,31,"检查相机、急停和线束。拍摄前拿走未使用的编码标。",3.8,BODY)
    scale(c,14,17)
    c.showPage()


def dress(c):
    for j in range(2):
        start(c,j+6,"可换外观纸  /  "+("正视图左半" if not j else "正视图右半"),False)
        text(c,14,267,"裁到 147 × 207 mm。两半拼成一张正面。使用哑光纸。",3.8,BODY)
        c.saveState()
        c.translate(31.5,49)
        p=c.beginPath()
        p.rect(0,0,147,207)
        c.clipPath(p,stroke=0,fill=0)
        c.translate(-j*147,0)
        def fill(x,y,w,h,col,r=0):
            c.setFillColor(HexColor(col))
            if r:c.roundRect(x,y,w,h,r,fill=1,stroke=0)
            else:c.rect(x,y,w,h,stroke=0,fill=1)
        fill(0,0,294,207,"#d5dfe0")
        fill(0,0,294,52,"#136c71")
        fill(17,53,260,66,"#405162",4)
        for x in (18,201):
            fill(x,35,75,59,"#233544",12)
            for p in range(8):fill(x+6+p*8,42,3,41,"#394d5e",1)
        for x in (2,135,279):fill(x,35,13,104,"#284458")
        fill(0,122,294,14,"#193445")
        fill(2,134,290,6,"#568b99")
        fill(7,142,280,48,"#b3c6cc",2)
        fill(94,139,106,57,"#394e63",3)
        fill(6,181,60,20,"#467884",2)
        fill(0,0,294,46,"#15827c")
        for x in (40,75,110,184,219,254):fill(x-14,23,28,17,"#294354",3)
        c.restoreState()
        rect(c,31.5,49,147,207,INK,.12)
        text(c,13,36,"此页只模拟颜色块，不代表真实底盘的孔洞或声学特性。",3.7,WARN)
        scale(c,14,17)
        c.showPage()


def main():
    pdfmetrics.registerFont(TTFont("CN",os.environ.get("DUMMY_CJK",r"C:\Windows\Fonts\simhei.ttf")))
    c=Canvas(str(PATH),pageCompression=1,invariant=1)
    c.setTitle("Mini D06 / fabrication and measurements")
    cover(c);marks(c);top(c);dress(c);c.save()
    pages=PdfReader(PATH).pages
    assert len(pages)==7
    for i,p in enumerate(pages):
        w,h=(297,210) if i<4 else (210,297)
        assert abs(float(p.mediabox.width)/mm-w)<.01 and abs(float(p.mediabox.height)/mm-h)<.01
        assert f"{i+1} / 7" in p.extract_text()
    print(PATH,len(pages))


if __name__=="__main__":main()
