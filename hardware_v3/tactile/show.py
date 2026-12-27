"""CPU-only CAD sheet. Same orthographic z-buffer as ../mechanical/preview.py."""
import sys
sys.dont_write_bytecode=True
from incline import *
from PIL import Image,ImageDraw,ImageFont
from response import k_mm,loss
sys.path.insert(0,str(HERE.parent/"mechanical"))
import preview
from preview import BLACK,TEAL,ORANGE,MUTED,FONT,BOLD

def render(solids,W,H,view):
    V=np.array(view,dtype=float)
    V/=np.linalg.norm(V)
    R=np.cross([0.,0.,1.],V)
    R/=np.linalg.norm(R)
    U=np.cross(V,R)
    map3=np.array([R,-U,V]).T
    entries=[]
    for key,s in solids.items():
        col=np.asarray(clr(key))*255
        pts,inds=s.tessellate(.09,.22)
        arr=np.array([p.toTuple() for p in pts])@map3
        entries.append([arr,inds,col])
    pts=np.concatenate([v[0] for v in entries],0)
    low,high=np.min(pts,axis=0),np.max(pts,axis=0)
    sc=min((W-10)/(high[0]-low[0]),(H-10)/(high[1]-low[1]))
    off=np.array([W/2,H/2,0])-(high+low)*sc/2
    buf=np.full((H,W),-np.inf)
    paint=np.full((H,W,3),255,dtype=np.uint8)
    for p,inds,col in entries:
        base=col
        tri=(p*sc+off)[np.asarray(inds)]
        norms=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        norms/=np.maximum(1.e-10,np.linalg.norm(norms,axis=1,keepdims=True))
        for (A,B,C),n in zip(tri,norms):
            if n[2]>=0: continue
            xlo=int(min(A[0],B[0],C[0]))+1
            xhi=int(max(A[0],B[0],C[0]))+1
            ylo=int(min(A[1],B[1],C[1]))+1
            yhi=int(max(A[1],B[1],C[1]))+1
            if xhi<=xlo or yhi<=ylo: continue
            dy,dx=np.ogrid[ylo:yhi,xlo:xhi]
            b,c=B-A,C-A
            den=b[0]*c[1]-b[1]*c[0]
            if abs(den)<1e-9: continue
            u=((dx-A[0])*c[1]-(dy-A[1])*c[0])/den
            v=((dy-A[1])*b[0]-(dx-A[0])*b[1])/den
            depth=A[2]+u*b[2]+v*c[2]
            z=buf[ylo:yhi,xlo:xhi]
            mask=(u>=0)&(v>=0)&(u+v<=1)&(depth>z)
            z[mask]=depth[mask]
            gain=.74+.37*float(np.dot(n,[.43,.78,-.46]))
            paint[ylo:yhi,xlo:xhi][mask]=np.clip(base*gain,0,255).astype(np.uint8)
    edge=(np.max(np.abs(np.gradient(np.where(np.isfinite(buf),buf,-900))),axis=0)>2.2)&np.isfinite(buf)
    paint[edge]=(paint[edge]*.69).astype(np.uint8)
    return Image.fromarray(paint)



def show():
    plate=printed()
    m=module(plate,"A",True)
    canvas=Image.new("RGB",(1920,1210),"#eef3f7")
    draw=ImageDraw.Draw(canvas)
    def text(x,y,s,size=24,col=BLACK,b=False):
        draw.text((x,y),s,fill=col,font=ImageFont.truetype(BOLD if b else FONT,size),anchor="lm")
    def cad(objects,view,x,y,w,h):
        canvas.paste(render(objects,w*2,h*2,view).resize((w,h),Image.Resampling.LANCZOS),(x,y))
    draw.rectangle((0,0,1920,126),fill=BLACK)
    text(42,45,"M294    /    四面八区接触感应板",41,"white",True)
    text(45,96,"Mini 麦轮底盘  ·  D54 前桥  ·  贴地推棋  ·  先验证一个半面，再决定是否做整车",23,"#cce8ef")
    text(1460,65,"机械样件   /   单位 mm",26,"#86ede2",True)
    for x,y,r,b in [(32,150,1113,653),(1135,150,1888,653),(32,675,674,1174),(696,675,1268,1174),(1290,675,1888,1174)]:
        draw.rounded_rectangle((x,y,r,b),17,fill="white")
    text(62,190,"01    前 A 半板内侧",30,BLACK,True)
    text(495,191,"+Y 侧    /    传感器中心 (131.5, 72, 13)",22,MUTED)
    cad(m,[-1.,-.36,.25],55,220,1035,343)
    for i,(label,c) in enumerate([("固定上板","#2b527a"),("活动下板","#0a9c91"),("PET 弹片","#de541f"),("光电槽头板","#148357")]):
        x=80+i*249
        draw.rounded_rectangle((x,583,x+27,610),3,fill=c)
        text(x+38,596,label,22)
    text(1165,190,"02    半面试架与 30° 斜座",30,BLACK,True)
    m["T05"]=plate["T05"]
    cad(station(m,30),[.9,-.95,.61],1152,230,719,320)
    text(1166,581,"两个同角斜座固定后再采样，电机隔离。",22,MUTED)
    text(1166,617,"下板朝上倾，自重沿板法向加载。",22,MUTED)
    text(59,715,"03    八块装车位置",28,BLACK,True)
    r=original()
    for i in (0,1,4,5,8,9,12,13,26):r.pop(f"light_{i:02d}")
    r.update({f"stack_{i}":v for i,v in enumerate(read(ELEC/"stack_placed.step"))})
    for i in range(4):
        for k in "AB":
            r.update({f"{i}_{k}_{n}":turn(s,i) for n,s in module(plate,k).items()})
    cad(r,[.81,-.68,.46],50,755,600,346)
    text(58,1132,"静态外廓 294 × 294    ·    底缘离地 3",22,MUTED)
    text(721,715,"04    斜遮片通过光电槽",28,BLACK,True)
    text(723,759,"沿 Y 看   /   黑框为接收孔投影",21,MUTED)
    def pt(x,z):return (round(744+(x-128)*56),round(1060-(z-10)*38))
    def rect(x,X,z,Z,c,edge=None):
        draw.rectangle((*pt(x,Z),*pt(X,z)),fill=c,outline=edge,width=2)
    rect(127.8,136.8,9.5,10,"#168564")
    rect(129.5,133.5,10,14,"#e8eef2","#8c9fac")
    rect(129.5,133.5,10,11.2,"#bdcad3")
    p=[(132.575,12),(136,12),(136,15),(130.175,15)]
    draw.polygon([pt(x,z) for x,z in p],fill="#52ccbe")
    rect(131.35,131.65,12.5,13.5,None,BLACK)
    draw.line([pt(132.025,12),pt(129.625,15)],fill=ORANGE,width=4)
    text(724,819,"满行程 0.55",20,ORANGE,True)
    text(1069,819,"卸载",20,TEAL,True)
    text(723,1129,"槽底名义留 0.8，每侧留 0.6。",22,MUTED)
    text(1317,715,"05    自重载荷筛查",28,BLACK,True)
    text(1317,761,"按活动件 11.697 g 估算，不含胶和弹片",20,MUTED)
    for i,col in enumerate(("斜角","等效法向力","理想位移")):
        text(1324+172*i,817,col,21,TEAL,True)
    for i,t in enumerate(ANGLES):
        F=.011697*9.80665*math.sin(math.radians(t))
        for j,s in enumerate((str(t)+"°",f"{F:.3f} N",f"{F/k_mm():.3f} mm")):
            text(1324+172*j,860+44*i,s,22)
    text(1317,1129,"仅作设计估算，实际按原始光量验收。",21,ORANGE)
    canvas.save(HERE/"assembly.png")

if __name__=="__main__":show()
