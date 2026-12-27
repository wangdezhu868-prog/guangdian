"""Generate a visual report from the CAD and two A3 transfer templates."""
import os,sys,json,math
from pathlib import Path
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/"mechanical"))
from preview import body
from PIL import Image, ImageDraw, ImageFont
import numpy as np

navy="#112f43"
gray="#52687a"
teal="#00766e"
orange="#c15522"


def overview():
    page=Image.new("RGB",(1900,1300),"#eaf1f4")
    d=ImageDraw.Draw(page)
    def txt(x,y,s,size=24,c=navy,bold=False,anc="lm"):
        font=ImageFont.truetype(os.environ.get("GD_CJK_BOLD" if bold else "GD_CJK_FONT",
                 r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc"),size)
        d.text((x,y),s,fill=c,font=font,anchor=anc)
    def panel(x1,y1,x2,y2):
        d.rounded_rectangle((x1,y1,x2,y2),radius=19,fill="white")
    def paste(path,x,y,w,h):
        im=body(path,int(w*1.55),int(h*1.55))
        page.paste(im.resize((w,h),Image.Resampling.LANCZOS),(x,y))
    a=json.loads((R/"inspection.json").read_text("utf8"))
    d.rectangle((0,0,1900,130),fill=navy)
    txt(50,46,"Mini 麦轮车    /    四角一体推板",43,"white",True)
    txt(52,101,"候选 L297   ·   每角一件，共四件，拼缝移到各面中点   ·   D54 近摄与主摄保留   ·   车底通孔仍须实测",24,"#bfe2ea")
    panel(35,153,934,709)
    panel(962,153,1865,709)
    txt(62,191,"装配核验",30,navy,True)
    txt(890,191,"297 × 297 × 257.68 mm",25,gray,True,"rm")
    paste(R/"L297_D54.step",122,231,712,450)
    txt(989,191,"先试角柱，再打印整块",30,navy,True)
    txt(1836,191,"孔位沿用 light",24,gray,False,"rm")
    paste(R/"step"/"L297.step",983,248,613,320)
    paste(R/"step"/"L297_sample.step",1601,245,227,334)
    txt(1013,607,"单角板  × 4",27,teal,True)
    txt(1013,653,f'每件 {a["parts"]["L297"]["solid_g"]:.2f} g     /     R0.6 圆角',24,gray)
    txt(1592,607,"试片  × 1",27,teal,True)
    txt(1592,653,"仅测孔位与沉头",24,gray)
    panel(35,731,1136,1220)
    panel(1161,731,1865,1220)
    txt(63,774,"外列三枚的平均前移距离",29,navy,True)
    txt(1103,774,"同一指令  ·  三排五列  ·  mm",22,gray,False,"rm")
    traces=[("M294",gray),("L296","#3e72b2"),("L297",teal),("L298",orange)]
    rows=[json.loads(s) for s in (R/"results.jsonl").read_text("utf8").splitlines()]
    def x(y):return 142+(y-150)*88
    def y(s):return 1132-s*.77
    for tick in (0,100,200,300):
        d.line([x(150),y(tick),x(160),y(tick)],fill="#b5c8d2" if tick==200 else "#e2edf0",width=2)
        txt(115,y(tick),str(tick),20,gray,False,"rm")
    for i in range(150,161):
        txt(x(i),1161,str(i),20,gray,False,"mm")
    txt(1092,1161,"横偏",20,gray,False,"rm")
    for i,(key,col) in enumerate(traces):
        pts=[(x(r["outer_y"]),y(np.mean(r["outer_dx_mm"]))) for r in rows if r["variant"]==key and
             r["kind"]=="pack" and r["band"]=="nominal" and 150<=r["outer_y"]<=160]
        d.line(pts,fill=col,width=5)
        for p,q in pts:d.ellipse((p-5,q-5,p+5,q+5),fill=col)
        d.line((155+i*226,829,195+i*226,829),fill=col,width=6)
        txt(205+i*226,829,key,23,col,True)
    txt(1192,774,"横偏 154 mm 时的取舍",29,navy,True)
    txt(1192,829,"型号",23,gray)
    txt(1400,829,"平均前移",23,gray)
    txt(1608,829,"四块净增加",23,gray)
    b=json.loads((R/"summary.json").read_text("utf8"))["summary"]
    for i,(key,col) in enumerate(traces):
        v=np.mean(b[key]["pack154"]["nominal"])
        g=a["assembly"].get(key,{}).get("change_g",0)
        txt(1192,886+57*i,key,26,col,True)
        txt(1400,886+57*i,f"{v:.1f} mm",26,navy,True)
        txt(1608,886+57*i,f"{g:+.2f} g" if i else "原板",25,gray)
    txt(1192,1124,"297 mm 居中发车，每侧名义只余 1.5 mm。",24,orange,True)
    txt(1192,1170,"偏航、尺寸误差与摆放偏差都会吃掉余量。",23,gray)
    txt(48,1261,"MuJoCo CPU 平面仿真    /    CAD 实心 PETG 估重，未计紧固件    /    位移取外列平均值，进球另按静止后整棋入区判断",22,gray)
    page.save(R/"overview.png")


def template(both):
    pitch=77 if both else 71
    name="both" if both else "one"
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="420mm" viewBox="0 0 297 420">',
         '<rect width="297" height="420" fill="white"/>',
         '<g font-family="Arial" font-size="4" fill="#182e44">',
         f'<text x="15" y="15">Mini / {name.upper()} / 3 x 5 / column pitch {pitch} mm / A3 100% / remove before pushing</text>',
         '<text x="15" y="23">+X forward (right) / +Y left (up) / origin of axis is 300 mm left of first row</text>',
         '<path d="M14 216H283 M277 213L283 216L277 219" stroke="#c25225" fill="none" stroke-width=".25"/>',
         '<text x="14" y="212">Y=0</text>',
         '<text x="260" y="212">+X</text>',
         '<path d="M268 270V370 M265 270H271 M265 370H271" stroke="#182e44" stroke-width=".25"/>',
         '<text x="274" y="322" transform="rotate(-90 274 322)">100 mm</text>']
    for row in range(3):
        x=72+69*row
        for j in range(5):
            y=216-154+pitch*j
            label=154-pitch*j
            out.extend([f'<g transform="translate({x},{y})">',
                     '<circle r="33.5" stroke="#638497" stroke-width=".16" fill="none"/>',
                     '<circle r="1.5" stroke="#067369" stroke-width=".22" fill="none"/>',
                     '<path d="M-6 0H6 M0 -6V6" stroke="#067369" stroke-width=".25"/>',
                     f'<text x="0" y="13" text-anchor="middle">({300+69*row}, {label:+d})</text></g>'])
    out.append('</g></svg>')
    (R/("layout_"+name+"_A3.svg")).write_text("\n".join(out),"utf8")


if __name__=="__main__":
    template(False)
    template(True)
    overview()
