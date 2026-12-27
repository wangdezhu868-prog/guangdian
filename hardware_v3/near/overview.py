"""Assemble the CAD comparison and mounting guide using the saved measurements."""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import json,os
R=Path(__file__).resolve().parent
navy="#0e2940";muted="#466277";jade="#067771";orange="#b84f17"
def load(key):return json.loads((R/(key+".json")).read_text("utf8"))
def sheet(w,h,title,subtitle):
    global page,draw
    page=Image.new("RGB",(w,h),"#edf3f6")
    draw=ImageDraw.Draw(page)
    draw.rectangle((0,0,w,134),fill=navy)
    text(48,47,title,42,"white",True)
    text(49,101,subtitle,23,"#bee7ed")

def text(x,y,s,size=24,color=navy,bold=False):
    font=ImageFont.truetype(os.environ.get("GD_CJK_BOLD" if bold else "GD_CJK_FONT",r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc"),size)
    draw.text((x,y),s,anchor="lm",font=font,fill=color)
def paste(key,x,y,w,h):
    im=Image.open(R/(key+".png"))
    im.thumbnail((w,h),Image.Resampling.LANCZOS)
    page.paste(im,(int(x+(w-im.width)/2),int(y+(h-im.height)/2)))

def compare():
    sheet(2060,1320,"Mini 麦轮车   /   接触带相机桥","底盘坐标  +X 朝前、+Y 朝左，单位 mm     ·     前桥共用 4 个安装孔     ·     后摄沿用 31°，原车底盘孔待实测")
    data=load("optics")["results"]
    for i,key in enumerate(("N45","D54")):
        r=data[key]
        x=35+i*1008
        draw.rounded_rectangle((x,157,x+982,966),20,fill="white")
        text(x+26,207,("N45    只换前桥" if not i else "D54    主摄与近摄并排"),33,navy,True)
        text(x+657,208,("原前摄改俯 45°" if not i else "保留 31° 加 54°"),26,orange,True)
        paste(key+"_body",x+17,262,664,489)
        paste(key+"_detail",x+685,262,277,481)
        text(x+34,772,"贴板棋面可见",22,muted)
        text(x+30,836,f'{r["touch_visible_pct"]:.1f}%',55,jade,True)
        text(x+310,777,"正中整面最近棋心",22,muted)
        text(x+310,832,f'x = {r["near_whole_disc_axis_mm"]:.1f}',34,navy,True)
        text(x+663,777,"新增打印件净增",22,muted)
        text(x+662,832,f'+{load("inspection")["assembly"][key]["delta_print_g"]:.2f} g',34,navy,True)
        text(x+30,909,("原前摄移到 (124, 0, 240)，远处对手上半部会被截断。" if not i else "近摄 (137, −47, 240)，第三路采集和线束另计。"),25,muted)
    draw.rounded_rectangle((35,985,2025,1268),18,fill="white")
    text(65,1025,"正中棋心的几何可见区间",27,navy,True)
    text(480,1025,"棋面 z = 17，含超声占位。虚线对应贴板 x = 180.5，未计镜头畸变或识别成功率。",23,muted)
    for j,(key,title,c) in enumerate((("M31","原 31°",muted),("N45","N45",orange),("D54","D54 近摄",jade))):
        y=1087+63*j
        a=data[key]["near_axis_after_solids_mm"];b=data[key]["chess_fov_center_mm"][1]
        text(67,y,title,24,navy,True)
        draw.rounded_rectangle((237,y-11,1650,y+11),11,fill="#dbe7ec")
        draw.rounded_rectangle((int(237+a),y-11,int(237+(b or 1413)),y+11),11,fill=c)
        text(1683,y,f"{a:.1f} – "+(f"{b:.1f}" if b else "超出图示"),23,navy,True)
    for y in range(1066,1239,13):draw.line((417,y,417,y+7),fill=navy,width=3)
    text(50,1293,"几何评估    /    截图中相机与底盘为简化包络。贴板可见比例按 Ø67 棋面、y = 0 计算。质量取 PETG 实心体积差，不含电子件。",21,muted)
    page.save(R/"overview.png")

def clamp():
    sheet(1580,840,"D54   /   夹片怎么装","车体右侧  y = −45 处的 XZ 剖面    ·    不要在原 G10 顶板上开新孔    ·    下图仅示装配关系")
    draw.rounded_rectangle((30,160,1550,790),20,fill="white")
    def rect(x1,z1,x2,z2,c):
        draw.rectangle((73+(x1-100)*26,687-(z2-128)*21,73+(x2-100)*26,687-(z1-128)*21),fill=c,outline=navy,width=2)
    rect(116,138.5,134,140,"#8abeca")
    rect(106,140,122,144,"#e68b37")
    rect(128,140,132,144,"#e68b37")
    rect(104,134.5,128,138.5,"#219b92")
    rect(105,138.5,114,139.65,"#219b92")
    rect(108.25,134.5,111.75,144,"white")
    rect(108.5,130,111.5,144,"#68788e")
    rect(107,144,113,146.6,"#68788e")
    rect(106.8,131.5,113.2,134.5,"#68788e")
    text(152,236,"M3 × 14，头朝上",27,navy,True)
    text(612,302,"D54 橙色底脚",23,orange,True)
    text(586,392,"1.5 mm G10",22,navy,True)
    text(508,508,"夹片向 +X 搭接 12 mm",22,"white",True)
    text(166,706,"螺栓轴 x = 110",23,muted)
    text(530,706,"窗口边 x = 116",23,muted)
    text(995,245,"凸台朝上",29,jade,True)
    text(995,299,"凸台跨入原窗口，顶面留 0.35 mm",23)
    text(995,340,"名义间隙。先确认两侧实际接触。",23)
    text(995,427,"穿过开窗",29,jade,True)
    text(995,480,"螺栓只穿桥底与夹片。薄螺母在下，",23)
    text(995,521,"手工交替锁紧，避免把玻纤板压弯。",23)
    text(995,607,"桌面 B01 支脚占用此处",26,orange,True)
    text(995,656,"静态标定不装夹片及第五颗螺栓，",23)
    text(995,697,"上车前拆脚，补齐夹片并检查松动。",23)
    page.save(R/"keeper.png")
if __name__=="__main__":compare();clamp()
