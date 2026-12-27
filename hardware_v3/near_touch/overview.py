"""CPU-only rendering from released CAD solids, using the mechanical preview z-buffer."""
import sys
sys.dont_write_bytecode=True
from fixture import *
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,str(OUT.parent/"mechanical"))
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
        col=np.asarray(color(key))*255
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



def overview():
    p=printed()
    anchor=stock()
    complete=populate(p,anchor)
    one=populate(p,anchor,False,False,False)
    gauge=read(g.BENCH/"step"/"B05_17mm_target.step")[0].translate((180.5,72,0))
    ref={**{k:v for k,v in one.items() if k.startswith(("A_","N05"))},"N06":p["N06"],"piece_ref":gauge}
    near={"piece1":cyl(180.5,30,0,67,17),"piece2":cyl(180.5,110,0,67,17)}
    canvas=Image.new("RGB",(1920,1392),"#eff4f7")
    d=ImageDraw.Draw(canvas)
    def text(x,y,m,size=22,col=BLACK,b=False):
        d.text((x,y),m,fill=col,font=ImageFont.truetype(BOLD if b else FONT,size),anchor="lm")
    def cad(parts,view,x,y,w,h):
        canvas.paste(render(parts,2*w,2*h,view).resize((w,h),Image.Resampling.LANCZOS),(x,y))
    d.rectangle((0,0,1920,132),fill=BLACK)
    text(44,47,"D54    /    近摄与触板手推试架",44,"white",True)
    text(45,100,"无底盘试验    ·    单枚、双枚与接缝分载    ·    运动部件均由手推动",24,"#bde4e7")
    text(1470,64,"名义位置    /    单位 mm",24,"#7ee8d6",True)
    for rc in ((32,156,948,948),(974,156,1888,531),(974,557,1888,948),(32,975,1888,1354)):
        d.rounded_rectangle(rc,16,fill="white")
    text(64,195,"01    双半面与侧导向鞋",29,BLACK,True)
    text(497,197,"前向 +X    /    左侧 +Y",21,MUTED)
    cad({**complete,**near},[.92,-.83,.69],54,238,870,585)
    for i,(label,c) in enumerate([("活动下板","#079a91"),("支撑框架","#38698d"),("D54 桥","#ed7c1e"),("试验棋","#c59447")]):
        x=80+i*204
        d.rounded_rectangle((x,843,x+26,869),3,fill=c)
        text(x+37,855,label,21)
    text(63,903,"镜头中心 (137, −47, 240)    ·    俯角 54°    ·    下板底缘高 3",21,MUTED)
    text(1005,196,"02    单面首样",28,BLACK,True)
    cad(one,[-.58,-.86,.4],990,226,405,278)
    text(1410,268,"先装 A 面与近摄",24,TEAL,True)
    text(1410,326,"复用 D54、T01、T03a。",21)
    text(1410,369,"T05 底孔下沉，螺钉不擦地。",21)
    text(1410,412,"B 面、主摄、导向鞋可后装。",21)
    text(1410,468,"掌握后部握持处，勿推相机。",20,MUTED)
    text(1005,599,"03    N06 静态靠模",28,BLACK,True)
    cad(ref,[.92,-.45,.82],994,638,412,278)
    text(1420,665,"橙色肩部贴固定板",24,ORANGE,True)
    text(1420,720,"下部塞尺间隙",22)
    text(1420,764,"卸载 1.00    /    压满 1.55",23,TEAL,True)
    text(1420,823,"图示 B05 仅作静态检查。",21)
    text(1420,875,"手推前移走靠模，换真棋。",21,ORANGE)
    text(64,1015,"04    直线行程",28,BLACK,True)
    text(382,1018,"从指针零位计量，单棋初始中心距推板 333.5。先接近，再沿桌面推动。",21,MUTED)
    def xpos(x):return 99+4*x
    for i in range(43):
        x=xpos(10*i)
        d.line((x,1096,x,1114 if i%5==0 else 1105),fill=BLACK,width=2)
    for a,b,c in [(0,300,"#507793"),(300,420,"#079b90")]:
        d.rounded_rectangle((xpos(a),1118,xpos(b),1168),5,fill=c)
    text(527,1142,"接近约 300",23,"white",True)
    text(1447,1142,"推送约 120",23,"white",True)
    for x in (0,100,200,300,420):
        text(xpos(x)-14,1070,str(x),21,BLACK,True)
    for x,msg in ((0,"起点"),(300,"理论初触"),(420,"终点")):
        d.line((xpos(x),1118,xpos(x),1182),fill=ORANGE,width=3)
        text(xpos(x)-(28 if x==420 else 10),1207,msg,21,ORANGE,True)
    text(69,1270,"两列并排    (480.5, 30) 与 (480.5, 110)        /        前后串列    (480.5, 72) 与 (555, 72)",22,BLACK)
    text(69,1314,"坐标相对起点。行程是夹具位移，棋子实际位移需独立观察。",21,MUTED)
    canvas.save(OUT/"assembly.png")
if __name__=="__main__":overview()
