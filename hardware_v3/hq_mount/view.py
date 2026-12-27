"""CPU orthographic render of the actual STEP files and reference dimensions."""
from settings import *
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"mechanical"))
from preview import body,FONT,BOLD

p=setting()
img=Image.new("RGB",(2000,1390),"white")
d=ImageDraw.Draw(img)
def txt(x,y,t,size=25,c="#14384b",bold=False):
    d.text((x,y),t,font=ImageFont.truetype(BOLD if bold else FONT,size),fill=c,anchor="lm")
def render(name,x,y,w,h):
    a=body(HERE/(name+".step"),int(1.45*w),int(1.45*h)).resize((w,h),Image.Resampling.LANCZOS)
    img.paste(a,(x,y))
d.rectangle((0,0,2000,111),fill="#0d3042")
txt(50,55,"HQ 16 mm    /    对门低角度标定架",40,"white",True)
txt(1420,57,"桌面使用       240 mm   ·   6°",29,"#8ce3d5")
render("mount",42,155,880,838)
render("head",1068,140,810,553)
txt(74,1034,"A   四根 M8 调平、调高，上下板夹紧",29,bold=True)
txt(74,1095,"脚座用 1/4-20 UNC 固定。镜筒托垫只触固定段。",24)
txt(74,1140,"底板 244 × 220，调平台 202 × 180，单位 mm。",24)
txt(74,1185,"实机镜筒、旋钮、线缆和入口瞳位置需要实测。",24)
txt(74,1265,"按 35 mm 入口瞳前移量初排",25,"#996127",True)
txt(74,1313,"上板顶面 %.2f mm，枢轴 %.2f mm。"%(p["upper_board_z"],p["pivot_z"]),24)
txt(1035,730,"B   后轴支撑，前槽锁紧，顶丝调角",29,bold=True)
txt(1035,786,"调节前轻松两侧锁钉，始终从同一方向顶到目标。",24)
txt(1035,835,"M5 粗牙顶丝转 30°，理论俯角改变量约 0.035°。",24)
txt(1035,884,"锁紧后复测前后高度与竖靶，排除机身回弹。",24)
for i,(part,caption) in enumerate((("H01","俯仰板"),("H02L","左支座"),("H03","软垫托座"),("H04","顶丝螺母座"))):
    x=1013+i*235
    render("step/"+part,x,978,211,169)
    txt(x+10,1190,part+"   "+caption,21,bold=True)
txt(1035,1285,"首印 H05 孔径试片，右支座与左支座镜像。",24,"#996127",True)
img.save(HERE/"overview.png")
