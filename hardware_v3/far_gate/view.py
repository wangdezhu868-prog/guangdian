"""Bench and projected top dimensions using the original STEP viewer."""
import sys,math
from PIL import Image,ImageDraw,ImageFont
from optics import HERE,extents
sys.path.insert(0,str(HERE.parent/"mechanical"))
from preview import body,FONT,BOLD

img=Image.new("RGB",(1800,1080),"#ffffff")
d=ImageDraw.Draw(img)
def label(x,y,t,size=24,color="#15394b",bold=False):
    d.text((x,y),t,font=ImageFont.truetype(BOLD if bold else FONT,size),anchor="lm",fill=color)

d.rectangle((0,0,1800,110),fill="#103348")
label(42,54,"对门远视台架     /     先量棋顶，再测真实棋种",41,"white",True)
label(1330,58,"Mini 294    ·    赛外专用",29,"#84ded2")
img.paste(body(HERE/"bench.step",1570,1140).resize((785,570)),(43,130))
label(53,735,"水平靶间距 72 mm，竖靶在其左侧 200 mm。",25)
label(53,777,"挡片距后靶 420 mm，先取下，最后测遮挡。",25)
for k,(name,caption) in enumerate([("F01","双棋靶 × 2"),("F02","竖直对照"),("F03","6° 角度规"),("F04","挡片脚 × 2")]):
    l=45+201*k
    img.paste(body(HERE/"step"/(name+".step"),320,244).resize((160,122)),(l,840))
    label(l+12,1004,name+"  "+caption,21)
d.rounded_rectangle((870,153,1750,1035),24,fill="#eff5f6")
label(916,213,"相机看到的棋顶有多扁？",34,bold=True)
label(916,269,"光心高 240 mm，水平深度 2.4 m，顶面高 17 mm。",25)
label(916,312,"各椭圆按同宽显示，保留原始投影宽高比。",24)
for j,(key,caption) in enumerate([("W31_HD","广角 1080p"),("W31_full","广角全幅"),("Std6_full","标准全幅"),("HQ16","HQ 16 mm 全幅")]):
    y=415+j*125
    value=extents(key,2400)
    w,h=value["width_px"],value["height_px"]
    a=h/w*142
    d.ellipse((910,y-a,1194,y+a),fill="#22868a" if j<3 else "#d4842d")
    label(1240,y-24,caption,27,bold=True)
    label(1240,y+20,f"{w:.1f} × {h:.1f} px",26)
label(915,916,"整幅等比缩至 640 宽，长焦棋顶也只剩 4.2 行。",26,"#923d2f",True)
label(915,972,"印字、抖动和反光均需另测。",24)
img.save(HERE/"overview.png")
