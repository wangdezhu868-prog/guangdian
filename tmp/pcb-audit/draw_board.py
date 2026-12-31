from pathlib import Path
import json,sys,zipfile
sys.path.insert(0,'hardware_v3/electronics/h750')
import check_cam as c
from shapely import box,Point
from PIL import Image,ImageDraw,ImageFont
d=Path("output/H750-DM/裸板打样")
p=Path("tmp/pcb-audit")
r=json.loads((p/'cam_board.json').read_text(encoding='utf8'))
z=zipfile.ZipFile(d/'H750-DM-Gerber.zip')
def read(s):return z.read(next(f for f in z.namelist() if f.endswith(s)))
assert c.digest(d/'H750-DM-Gerber.zip')==r['sha256']
vias=c.drill(read('Drill_PTH_Through_Via.DRL'))
npth=c.drill(read('Drill_NPTH_Through.DRL'))
holes=[l for a,b,t in npth for l in c.sweep([a,b],t/2)]
parts=r['pad_results']
w=1980;h=1090
im=Image.new('RGB',(w,h),'#F3F6F9')
pen=ImageDraw.Draw(im)
def ft(n,b=False):return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',n)
ink='#14293B';muted='#425971';blue='#016078'
def txt(x,y,s,n=24,b=False,col=ink,anchor='lm'):
 pen.text((x,y),s,font=ft(n,b),fill=col,anchor=anchor)
txt(54,62,'H750-DM    |    电源与回流定位图',44,True)
txt(1922,66,'CAM    /    6 层    /    100 × 80 mm',26,True,blue,'rm')
txt(56,131,'由打样包实际铜层与钻孔生成，沿用 PCB 正向坐标。底层未镜像。白圈标出新增过孔，各图比例独立。',25,False,muted)
clrs={'+3.3V':'#F4AE36','VDDA_3V3':'#BD94F2','GND':'#299E91','$1N21613':'#E77872'}
for px,(key,col)in zip([1195,1358,1595,1740],clrs.items()):
 pen.rounded_rectangle((px,120,px+24,144),radius=5,fill=col)
 txt(px+34,132,'VCAP' if key[0]=='$'else key,22,True)
datas=[
 ('01    C83 / C84','底层  GBL',2,(42.95,62.58,8.25),['C84_2','C84_1','C83_2','C83_1'],(41.42686,62.32144),
 ['C84.2  →  e7104  →  G4 模拟支路  →  U1.20','C83.1  →  e7095  →  U1.21','C83.2 与 C84.1 共用近端地孔，回到 U1.19。'],'GND     X 41.427    Y 62.321'),
 ('02    C85','底层  GBL',2,(61.32,66.97,8.05),['C85_1','C85_2'],(60.071,69.89318),
 ['C85.2  →  e10444  →  G4  →  e10446  →  U1.100','C85.1  →  新增地孔  →  顶层地铜  →  U1.99','10 µF，1206 封装。装配时核查底部净空。'],'GND     X 60.071    Y 69.893'),
 ('03    U1.75 / C52','顶层  GTL',1,(56.35,45.72,6.7),['C52_1','C52_2','C55_2','C55_1','U1_73','U1_74','U1_75'],(56.28132,46.3169),
 ['U1.75  →  e935 / e934  →  新孔  →  G4 电源面','经 e10549 接 C52.1，保留原地线 e13629。','U1.74 单独回地。U1.73 仍只接 C55.1。'],'+3.3V    X 56.281    Y 46.317')]
layers={}
for side in [1,2]:
 suffix=c.LAYERS[side]
 shapes=list(c.polygons(c.union(c.gerber(read('.'+suffix)),tree=True,strict=True,negatives=holes)))
 assert len(shapes)==r['layers'][suffix]['islands']
 nets={x['local'][1]:x['source_net'] for x in parts.values() if x['layer']==side}
 layers[side]=shapes,nets
for ix,(title,face,side,(x,y,width),pins,v,notes,coord)in enumerate(datas):
 X=50+635*ix
 pen.rounded_rectangle((X,185,X+610,995),radius=22,fill='white',outline='#D4DFE6',width=2)
 txt(X+21,229,title,29,True);txt(X+587,229,face,22,True,blue,'rm')
 W,H=570,471
 S=3;work=Image.new('RGB',(W*S,H*S),'#101D2A')
 pd=ImageDraw.Draw(work)
 scale=W/width
 def tr(px,py):return (round((W/2+(px-x)*scale)*S),round((H/2-(py-y)*scale)*S))
 def points(poly):return [tr(i/1e5,j/1e5) for i,j in poly.coords]
 rect=box((x-width/2)*1e5,(y-H/scale/2)*1e5,(x+width/2)*1e5,(y+H/scale/2)*1e5)
 shapes,nets=layers[side]
 local=sorted(((i,q.intersection(rect))for i,q in enumerate(shapes)if q.intersects(rect)),key=lambda item:-item[1].area)
 for k,q in local:
  for part in getattr(q,'geoms',[q]):
   if part.geom_type!='Polygon':continue
   pd.polygon(points(part.exterior),fill=clrs.get(nets.get(k),'#435668'))
   for h0 in part.interiors:pd.polygon(points(h0),fill='#101D2A')
 for (vx,vy),_,dia in vias:
  px,py=tr(vx/1e5,vy/1e5)
  radius=dia/2e5*scale*S
  if -100<px<W*S+100 and -100<py<H*S+100:
   pd.ellipse((px-radius,py-radius,px+radius,py+radius),fill='#09111C')
 px,py=tr(*v);a=.30*scale*S
 pd.ellipse((px-a,py-a,px+a,py+a),outline='#FFFFFF',width=3*S)
 for pin in pins:
  b=parts[pin];px,py=tr(*b['mm'])
  label=pin.replace('_','.') if not pin.startswith('U1') else pin[3:]
  sz=19 if side==1 else (22 if ix==1 else 17)
  pd.text((px,py),label,fill='white',font=ft(sz*S,True),anchor='mm',stroke_width=2*S,stroke_fill='#0B2136')
 pd.rounded_rectangle((S*9,S*(H-35),S*(29+scale+60),S*(H-6)),radius=5*S,fill='#0B1928')
 pd.line((S*19,S*(H-20),S*(19+scale),S*(H-20)),fill='white',width=S*3)
 pd.text((S*(27+scale),S*(H-21)),'1 mm',font=ft(14*S),fill='white',anchor='lm')
 im.paste(work.resize((W,H),Image.Resampling.LANCZOS),(X+20,269))
 txt(X+22,781,'○  '+coord+'   mm',22,True,blue)
 pen.line((X+21,821,X+589,821),fill='#D6E2E8',width=2)
 for j,nt in enumerate(notes):txt(X+22,857+j*47,nt,22,False,ink)
txt(52,1042,'图中只显示所标单层，跨层通路见下方说明。灰色为未着色的铜区。',22,False,muted)
txt(1925,1042,'H750-DM-Gerber.zip    /    SHA256    '+r['sha256'][:16],21,False,muted,'rm')
im.save(d/'供电回路.png')

