"""Print-ready, two A4 leaves per family. Origins are physical paper corners."""
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from pathlib import Path
import os,json
from .layout import ROOT,SETS,records,BLACK,DOT


def draw(c,kind,leaf,codes):
    c.saveState()
    c.scale(mm,mm)
    a=leaf=="A"
    bottom,top=(14,285) if a else (12,283)
    c.setLineWidth(.15)
    for x,sx in ((14,-1),(144,1)):
        for y,sy in ((bottom,-1),(top,1)):
            c.line(x+sx*.3,y,x+sx*4,y)
            c.line(x,y+sy*.3,x,y+sy*4)
    # All marks inside the cropped target are machine-readable.
    for item in records(kind):
        if item["leaf"]!=leaf:continue
        x,y=item["paper_from_left_mm"],item["paper_from_bottom_mm"]
        if item["role"]!="anchor":
            c.circle(x,y,DOT,fill=1,stroke=0)
            continue
        path=c.beginPath()
        b=BLACK/6.
        for r,row in enumerate(codes[str(item["id"])]):
            for j,color in enumerate(row):
                if not color:path.rect(x+b*(j-3),y+b*(2-r),b,b)
        c.drawPath(path,stroke=0,fill=1)
    def txt(x,y,label,size=3.1):
        c.setFont("Desk",size)
        c.drawString(x,y,label)
    h=7 if a else 290
    c.line(23,h,123,h)
    c.line(153,26,153,126)
    for t in range(0,101):
        l=4 if t%10==0 else 2 if t%5==0 else 1
        c.line(23+t,h,23+t,h+(1 if a else -1)*l)
        c.line(153,26+t,153+l,26+t)
        if t%10==0:txt(159,25+t,str(t))
    txt(126,h-.8,"100 mm")
    txt(151,275,"Q31   /   "+kind+"   "+leaf,5.5)
    txt(151,264,"前、后共用" if kind=="FB" else "左、右共用",4)
    txt(151,255,"A 正切向   左半" if a else "B 负切向   右半",4)
    txt(151,244,"半张   130 × 271 mm")
    txt(151,237,"无缩放   单面   两轴验尺")
    txt(151,226,"只沿外围八条短线裁切")
    txt(151,219,"下边对接 B 上边" if a else "上边对接 A 下边")
    txt(151,212,"背贴固定   不能重叠")
    txt(151,205,"接缝对齐面板中心线")
    txt(151,194,"左裁边距车心 216 mm")
    txt(151,187,"与该面外平面间距 69 mm")
    txt(151,180,"靶表面距地 17 mm")
    txt(151,173,"含纸张和胶层   检查平面")
    txt(151,161,"纸面向右   从车向外")
    txt(151,154,"纸面向上   此摄像头左手侧")
    txt(151,143,"先印一套   请勿反转镜像")
    txt(151,136,"纵向验尺 100 mm")
    txt(151,14,"Q31-grid 01   /   仅供台架")
    c.restoreState()
    c.showPage()


def build():
    pdfmetrics.registerFont(TTFont("Desk",os.environ.get("GAP100_FONT","C:/Windows/Fonts/Deng.ttf")))
    c=Canvas(str(ROOT/"net_A4.pdf"),pagesize=A4,invariant=1)
    c.setTitle("Q31 | two-leaf chess-top calibration / 1:1 mm")
    codes=json.loads((ROOT/"codes.json").read_text())
    for k in SETS:
        for leaf in "AB":draw(c,k,leaf,codes)
    c.save()

if __name__=="__main__":build()
