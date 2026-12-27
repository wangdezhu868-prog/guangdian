"""Render STEP using the same orthographic projection as the main kit."""
from pathlib import Path
import sys
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"mechanical"))
from preview import body,FONT,BOLD,ImageFont

canvas=Image.new("RGB",(1860,1150),"white")
d=ImageDraw.Draw(canvas)
def txt(x,y,t,n=24,col="#163551",bold=False):
    d.text((x,y),t,font=ImageFont.truetype(BOLD if bold else FONT,n),fill=col,anchor="lm")
d.rectangle((0,0,1860,115),fill="#102b46")
txt(48,54,"无车标定台   /   原相机桥与顶板复用",40,"white",True)
txt(1276,57,"294 × 294   ·   台面 z = 0",28,"#6bebda",True)
canvas.paste(body(ROOT/"bench.step",1880,1450).resize((940,725),Image.Resampling.LANCZOS),(45,161))
txt(45,935,"B01 × 4    双腹板支脚",27,"#163551",True)
txt(45,988,"共用前后相机桥的 8 个螺钉孔，顶板不加孔。",23)
txt(45,1034,"支脚展开 240 × 242 mm，车架四周推板离桌面 3 mm。",23)
txt(45,1080,"灰黑为支脚，青色为接触面，橙色为光心定位桥。",23)
d.rounded_rectangle((1032,150,1812,1106),22,fill="#f1f6f9")
cards=[("B02_height_base","B02   高度规下座","120 mm 接合面"),("B03_height_tip","B03   高度规上段","长槽 140 / 240 mm"),
       ("B04_31deg","B04   俯角规","31° 斜面核验"),("B05_17mm_target","B05   棋面基准","直径 67 mm，高 17 mm"),
       ("B06_rival_edge","B06   对手前沿标","竖槽落点对准地面十字")]
for (name,label,cap),(left,top) in zip(cards,[(1056,175),(1440,175),(1056,485),(1440,485),(1056,795)]):
    d.rounded_rectangle((left,top,left+346,top+286),16,fill="white")
    pic=body(ROOT/"step"/(name+".step"),476,326).resize((238,163),Image.Resampling.LANCZOS)
    canvas.paste(pic,(left+54,top+15))
    txt(left+20,top+207,label,23,"#163551",True)
    txt(left+20,top+250,cap,20,"#52697a")
txt(1458,855,"使用顺序",26,"#0c696c",True)
for i,t in enumerate(["量台面与光心高度","核验镜头俯角","再测近端盲区与地面点"]):
    txt(1458,920+i*48,str(i+1)+"   "+t,21)
canvas.save(ROOT/"overview.png")
