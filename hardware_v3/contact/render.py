"""Render exported STEP geometry with the mechanical package CPU z-buffer."""
from fixtures import *
from build import paint
from PIL import Image,ImageDraw,ImageFont
from tempfile import TemporaryDirectory
sys.path.insert(0,str(ROOT.parent/"mechanical"))
import preview

def view(mode,order,rot=0):
    path=ROOT/(mode+".step")
    s=read(path)
    assert len(s)==len(order)
    colors=iter(order)
    original=preview.color
    def color(b):
        k=next(colors)
        return paint(k) if k!="car" else original(b)
    preview.color=color
    try:
        with TemporaryDirectory() as temp:
            if rot:
                path=Path(temp)/"angle.step"
                cq.Compound.makeCompound([turn(t,rot) for t in s]).exportStep(str(path))
            pic=preview.body(path,1680,1020)
            pic.resize((840,510),Image.Resampling.LANCZOS).save(ROOT/(mode+".png"))
    finally:preview.color=original

def geometry():
    p=parts()
    a={**horizontal(p),**bolts()}
    fixed=list(a)+["mount"]*4
    view("fixed_stop",fixed,2)
    view("hand_sled",list(a)+["foot"]*4+["chess"])
    view("calibration",list(vertical(a,p)))
    view("D54_contact",fixed+["chess"]+["car"]*41)

def overview():
    bg=Image.new("RGB",(1910,1565),"#edf4f6")
    d=ImageDraw.Draw(bg)
    def put(x,y,s,size=24,c=preview.BLACK,b=False):
        font=ImageFont.truetype(preview.BOLD if b else preview.FONT,size)
        d.text((x,y),s,font=font,fill=c,anchor="lm")
    d.rectangle((0,0,1910,134),fill=preview.BLACK)
    put(45,43,"前挡板接触实验   /   同一只传感器，两种测量",40,"white",True)
    put(47,100,"TAL220B  5 kg    ·    桌面测力，车上零增重    ·    只做手动准静态实验    ·    绿色块为采集板预留区",23,"#bee7ee")
    rows=[("fixed_stop","01    固定止挡","量末端反力","C03 红面朝来棋方向。左右限位螺钉与受力板各留 0.5 mm。"),
          ("D54_contact","02    正中接触","断电比对遮挡","前板 x=147，棋心 x=180.5，止挡 x=214。车与工装保持分离。"),
          ("hand_sled","03    滑动测量","不接车","整套旋转 180°，底面贴滑片，从底座后缘轻推。另拍棋子位移。"),
          ("calibration","04    砝码校核","转回水平后重新清零","C04 竖座固定两孔，C05 托盘居中放稳。先空盘去皮。")]
    for i,(key,label,hint,note) in enumerate(rows):
        x=34+932*(i%2); y=155+662*(i//2)
        d.rounded_rectangle((x,y,x+908,y+642),18,fill="white")
        put(x+29,y+46,label,30,preview.BLACK,True)
        put(x+588,y+46,hint,24,preview.TEAL,True)
        im=Image.open(ROOT/(key+".png"))
        bg.paste(im,(x+34,y+73))
        put(x+29,y+606,note,22,preview.MUTED)
    put(43,1520,"标定上限约 3.92 N。传感器额定量程不等于工装承载力。限位一旦接触，立即卸力，废弃该段读数。",24,preview.ORANGE,True)
    bg.save(ROOT/"overview.png")

if __name__=="__main__":geometry();overview()
