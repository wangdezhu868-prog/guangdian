"""Bench assembly and 100 mm station map from exported solids and raw visibility rows."""
import csv,json,os,sys
from PIL import Image,ImageDraw,ImageFont
from .matrix import ROOT,rows
sys.path.insert(0,str(ROOT.parent/"mechanical"))
import preview
sys.path.pop(0)
INK="#163547";MUTE="#506779";TEAL="#007869";AQUA="#a0e7dc";PEARL="#dfe8ed"
BROWN="#924925";ORANGE="#cf5a23";SILVER="#a2b5c1"


def render():
    data=json.loads((ROOT/"coverage.json").read_text(encoding="utf8"))["summary"]
    with (ROOT/"rays.csv").open(encoding="utf8",newline="") as stream:
        rays=list(csv.DictReader(stream))
    base=Image.new("RGB",(1800,1220),"#f4f6f4")
    g=ImageDraw.Draw(base)
    def text(x,y,t,size=20,color=INK,bold=False,anchor="lm"):
        face=ImageFont.truetype(preview.BOLD if bold else preview.FONT,size)
        g.text((x,y),t,fill=color,font=face,anchor=anchor)
    g.rectangle((0,0,1800,154),fill=INK)
    text(54,54,"Mini 294    /    异色棋离挡板 100 mm",44,"white",True)
    text(55,114,"静态工装    ·    前方朝右，车左向上    ·    用棋缘到车身方框的最短距离    ·    仅供场外标定",24,AQUA)
    text(1742,65,"4 面   ×   12 站   ×   12 档",31,"white",True,"rm")
    text(1742,112,"576 个独立位置    /    每次放一枚",23,AQUA,False,"rm")
    def palette(b):
        if b.zlen>30:return "#456985"
        if b.zlen>13:return "#d66a39"
        if b.zlen>9:return "#e49734"
        if b.zlen>7:return "#099b95"
        return "#118b8a"
    old=preview.color
    preview.color=palette
    try:
        demos=[("align","01    定中心","开口朝车，中心孔对准待测点。"),
               ("lower_disc","02    放入棋子","取下三爪，放棋，再竖直提走外圈。"),
               ("gauge_100","03    独立量距","量条沿最短方向轻比，不推棋。")]
        for j,(stem,title,tip) in enumerate(demos):
            x=42+j*579
            g.rounded_rectangle((x,179,x+555,573),radius=18,fill="white")
            text(x+26,220,title,28,TEAL,True)
            img=preview.body(ROOT/(stem+".step"),972,482).resize((486,241),Image.Resampling.LANCZOS)
            base.paste(img,(x+29,253))
            text(x+25,533,tip,22,MUTE)
    finally:preview.color=old
    text(52,632,"同一圈 48 个临界点    /    棋面中心是否在标定范围内",30,INK,True)
    for j,(color,label) in enumerate(((TEAL,"现有覆盖"),(ORANGE,"候选新增"),(SILVER,"两者以外"))):
        x=1240+178*j
        g.ellipse((x-8,623,x+8,639),fill=color)
        text(x+18,632,label,20,MUTE)
    rigs=(("FR","前后 31°"),("N45","前 45° 与后 31°"),("D54","前双摄 31° 与 54°"),("Q31","四面 31°"))
    for j,(rig,name) in enumerate(rigs):
        x=42+j*435
        cx=x+201
        cy=890
        g.rounded_rectangle((x,678,x+408,1112),radius=17,fill="white")
        text(cx,717,name,25,INK,True,"mm")
        scale=.47
        b=147*scale
        g.rectangle((cx-b,cy-b,cx+b,cy+b),fill="#edf2f5",outline=INK,width=3)
        markers=data[rig]["cameras"]
        for cam in markers.values():
            u,v,_=cam["body_xyz_mm"]
            a,b=cx+scale*u,cy-scale*v
            g.ellipse((a-5,b-5,a+5,b+5),fill=INK)
        text(cx,cy-12,"+X →",24,INK,True,"mm")
        text(cx,cy+19,"方车",18,MUTE,False,"mm")
        for p in rows():
            if p["gap_mm"]!=100:continue
            raw=[r for r in rays if r["case_id"]==p["case_id"] and r["rig"]==rig]
            col=TEAL if any(r["within"]=="1" for r in raw) else ORANGE if any(r["candidate"]=="1" for r in raw) else SILVER
            a,b=cx+scale*p["x_forward_mm"],cy-scale*p["y_left_mm"]
            g.ellipse((a-4.7,b-4.7,a+4.7,b+4.7),fill=col)
        report=data[rig]["counts"]["100"]
        text(cx,1071,f'现有 {report["within"]}    /    候选 {report["candidate"]}',23,TEAL,True,"mm")
    text(51,1150,"T31 候选将 31° 近端两点由 (280, ±250) 改到 (265, ±210) mm。需重新实测去畸变图。",22,MUTE)
    text(51,1190,"图示采用原装配 STEP、超声占位和名义视场，点亮仅表示中心有几何支持。识别、跟踪、决策须用实物复核。",21,MUTE)
    base.save(ROOT/"overview.png")


if __name__=="__main__":render()
