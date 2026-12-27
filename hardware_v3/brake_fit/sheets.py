"""A4 paper scale and assembly. Drawn at 1:1 in millimetres except the overall plan."""
from pathlib import Path
import os,subprocess
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader
from ..heading_jig import sheets as g
from ..heading_jig.sheets import line,text,cross,rect,NAVY,TEAL,BLUE,LINE,ORANGE,WHITE,PALE,SAND
ROOT=Path(__file__).resolve().parent

def header(title,sub,n):
    g.a.scale(mm,mm)
    text(15,194,title,6,NAVY,True)
    text(15,185,sub,3.45,TEAL,True)
    text(282,194,'M294   /   B01     0'+str(n),4,BLUE,True,'right')
    line(15,181,282,181,NAVY,.45)

def ruler():
    header('停车后量板缘    /    1 : 1 双轨刻度',
           '此页原尺寸印两份。每份沿外框裁成六条，按 X 从左至右对接。只在车辆完全静止且动力已隔离后使用。',1)
    for r in range(6):
        x=22.5
        y=166-25.8*r
        rect(x,y-9,250,18,WHITE,LINE,.16)
        line(x,y,x+250,y,TEAL,.2)
        for k in range(251):
            h=3 if k%10==0 else 2 if k%5==0 else 1.05
            line(x+k,y-h,x+k,y+h,NAVY,.2 if k%5==0 else .12)
            if k%10==0:
                align='left' if k==0 else 'right' if k==250 else 'mid'
                text(x+k+(.6 if k==0 else -.6 if k==250 else 0),y+4.55,str(k+r*250),2.55,
                     NAVY if k%50 else TEAL,k%50==0,align)
        text(x+3,y-7,'B01   /   '+str(r+1)+'    X  +     mm',2.5,TEAL,True)
        text(x+247,y-7,f'{r*250}    -    {(r+1)*250}',2.6,ORANGE,True,'right')
        for u in (x-3,x+253):cross(u,y)
    line(17,16,117,16,NAVY,.22)
    line(283,53,283,153,NAVY,.22)
    for k in (0,100):
        line(17+k,13,17+k,19,NAVY,.22)
        line(280,53+k,286,53+k,NAVY,.22)
    text(67,20,'100 mm',3.2,TEAL,True,'mid')
    text(288,103,'100 mm',3.2,TEAL,True,'mid',90)
    text(128,17,'复核两条 100 mm 校线和每段 250 mm。请勿选择适应纸张。',3.35,NAVY,True)
    g.a.showPage()

def layout():
    header('转尺与纸尺怎样摆    /    俯视示意',
           '台架 X 向右、Y 向下。把待测面朝 +X。图中上下各演示一次，同一把尺翻面复用即可。',2)
    x=lambda a:16+.15*a
    y=lambda a:172-.15*a
    def block(x1,y1,x2,y2,f=WHITE,c=LINE):rect(x(x1),y(y2),.15*(x2-x1),.15*(y2-y1),f,c)
    block(0,0,1500,1000)
    for k,(a,b) in enumerate(((0,0),(1500,0),(1500,1000),(0,1000),(750,0))):
        cross(x(a),y(b))
        text(x(a)+(-4 if a==1500 else 4),y(b)+(3 if b else -6),f'ID {5 if k==4 else k}',3,TEAL,True,
             'right' if a==1500 else 'left')
    line(x(80),y(500),x(1420),y(500),LINE,.2,True)
    block(603,353,897,647,PALE,NAVY)
    text(x(750),y(480),'ID 4',4,NAVY,True,'mid')
    text(x(750),y(540),'294 × 294',3.2,NAVY,False,'mid')
    text(x(100),y(475),'X +     行进方向',3.5,BLUE,True)
    line(x(100),y(500),x(440),y(500),BLUE,.45)
    line(x(410),y(480),x(440),y(500),BLUE,.45)
    line(x(410),y(520),x(440),y(500),BLUE,.45)
    line(x(455),y(290),x(455),y(710),ORANGE,.45,True)
    text(x(465),y(330),'虚拟让线',3,ORANGE,True)
    for v,sgn in ((240,1),(760,-1)):
        block(0,v-9,1500,v+9,PALE,TEAL)
        a=v-sgn*24
        b=v+sgn*140
        block(780,min(a,a-15*sgn),1140,max(a,a-15*sgn),SAND,ORANGE)
        block(903,min(a,b),920,max(a,b),NAVY,NAVY)
        block(903,min(a,a+9*sgn),983,max(a,a+9*sgn),NAVY,NAVY)
        for q in (v,b):line(x(897),y(q),x(919),y(q),NAVY,.65)
        text(x(85),y(v)+4,'纸尺中线   Y = '+str(v),3.3,TEAL,True)
        text(x(1090),y(a)+sgn*5,'直边   Y = '+str(a),3,ORANGE,True,'mid')
        line(x(935),y(b),x(1110),y(b),BLUE,.2,True)
        text(x(1125),y(b)-1,'探头   Y = '+str(b),3.3,BLUE,True)
    for j,(label,val) in enumerate((('前板 F','0°'),('左板 L','+90°'),('后板 B','180°'),('右板 R','-90°'))):
        text(246,144-j*10,label,3.3,NAVY,True)
        text(282,144-j*10,val,3.3,BLUE,True,'right')
    text(246,162,'车头角',4.1,NAVY,True)
    text(246,154,'顺时针为正',3.2,TEAL,True)
    text(246,91,'正面量上轨',3.5,TEAL,True)
    text(246,81,'翻面量下轨',3.5,TEAL,True)
    text(246,67,'上下分别校零',3.2,LINE)
    text(246,57,'标记不改位置',3.2,LINE)
    text(16,11,'单位 mm。示意图不按比例量取。通电或运动前撤走所有尺、量片和临时标纸。测量范围不代表制动空间。',3.2,ORANGE,True)
    g.a.showPage()

def main():
    for name,file in [('Regular','Deng.ttf'),('Demi','Dengb.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(Path(os.environ.get('HEADING_FONT_DIR','C:/Windows/Fonts'))/file)))
    target=ROOT/'output/pdf/transfer_A4.pdf'
    target.parent.mkdir(exist_ok=True,parents=True)
    g.a=canvas.Canvas(str(target),pagesize=(297*mm,210*mm),invariant=1)
    g.a.setTitle('Mini M294 - B01')
    ruler();layout();g.a.save()
    pdf=PdfReader(target)
    assert len(pdf.pages)==2
    for page in pdf.pages:
        assert abs(float(page.mediabox.width)/mm-297)<.001 and abs(float(page.mediabox.height)/mm-210)<.001
        assert 'M294' in page.extract_text()
    # Measure centre lines and both check lines from the final PDF's vector coordinates.
    ops=pdf.pages[0].get_contents().operations
    dist=[]
    for a,b in ops:
        if b==b'm':x,y=map(float,a)
        if b==b'l':dist.append(((float(a[0])-x)**2+(float(a[1])-y)**2)**.5)
    assert dist.count(250.)==6 and dist.count(100.)==2
    subprocess.run(['pdftoppm','-r','112','-png',str(target),str(ROOT/'guide')],check=True)
    print('Checked 2 A4, two 100 mm controls, six 250 mm strips')

if __name__=='__main__':main()
