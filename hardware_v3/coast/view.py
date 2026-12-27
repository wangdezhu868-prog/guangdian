"""Original CAD views and dimension map. Orthographic CPU z-buffer from mechanical/preview.py."""
from design import *
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,str(ROOT/"mechanical"))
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
        col=np.asarray(hue(key))*255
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



def draw():
    canvas=Image.new("RGB",(1920,1310),"#ecf2f6")
    d=ImageDraw.Draw(canvas)
    def text(x,y,msg,size=22,c=BLACK,bold=False):
        d.text((x,y),msg,font=ImageFont.truetype(BOLD if bold else FONT,size),fill=c,anchor="lm")
    def art(parts,view,x,y,w,h):
        canvas.paste(render(parts,w*2,h*2,view).resize((w,h),Image.Resampling.LANCZOS),(x,y))
    d.rectangle((0,0,1920,126),fill=BLACK)
    text(45,46,"停表后    /    单棋滑行与末端碰撞",43,"white",True)
    text(48,96,"D54 手推架复用  ·  真实棋与试验垫  ·  独立俯拍验证松板、碰撞和静止位置",23,"#cce9ee")
    text(1475,67,"赛外工装    /    单位 mm",26,"#8ee8db",True)
    for rect in ((32,150,1103,814),(1128,150,1888,814),(32,840,1888,1278)):
        d.rounded_rectangle(rect,16,fill="white")
    text(63,193,"01    试验布置",29,BLACK,True)
    text(485,193,"高挡板    600 × 300 × 6",23,MUTED)
    stock=models()
    scene={**slide_ref(),**guide(PARAM,stock),**wall(PARAM,stock,1240,300),"piece":cyl(950.5,428,0,67,17)}
    art(scene,[-.55,-.96,.78],54,222,1020,466)
    text(62,723,"橙色挡块只接触侧导向鞋，棋子继续自由滑动。",22,TEAL,True)
    text(62,767,"图示挡面 x = 1240。近墙短档 x = 1020，拆去围挡可做自由滑行。",21,MUTED)
    text(1158,193,"02    组件与定位",29,BLACK,True)
    art({"C01":stock["C01"]},[-1,-.75,.58],1155,248,292,180)
    art({"C02":stock["C02"]},[.55,-.9,.61],1520,241,330,190)
    art({"C03":stock["C03"]},[.6,-1,.8],1155,509,292,164)
    art({"C04":stock["C04"]},[-.9,-.56,.57],1524,496,308,184)
    for x,y,n in [(1168,447,"C01   导尺挡块  ×1"),(1535,447,"C02   背撑  ×3"),(1168,705,"C03   贴标环  ×1"),(1535,705,"C04   查线角规  ×1")]:
        text(x,y,n,22,BLACK,True)
    text(1159,771,"贴完取走 C03。完全静止后才可使用 C04。",21,ORANGE)
    text(62,884,"03    停点附近的布置",28,BLACK,True)
    text(540,884,"分开跑三组    ·    可变墙位    /    双棋碰撞    /    无墙、无第二枚",22,MUTED)
    def xx(x):return 98+3.35*(x-885)
    y=1058
    d.line((xx(885),y,xx(1380),y),fill="#acbdc7",width=2)
    for x in (1020,1050,1120,1240,1320,1360):
        X=xx(x)
        d.rectangle((X,y-99,X+8,y+99),fill="#65849a")
        text(X-24,945,str(x),20)
    for x,c in ((950.5,"#e59943"),(1110,"#11636f")):
        X=xx(x)
        d.ellipse((X-85,y-85,X+85,y+85),fill=c)
        text(X-35,y,"ID 4" if x<1000 else "ID 7",27,"white",True)
    d.rectangle((xx(917)-15,y-89,xx(917),y+89),fill="#173751")
    text(106,1189,"推板 x917",21)
    text(320,1189,"棋心 x950.5",21,ORANGE)
    text(682,1189,"第二枚 x1110",21,TEAL)
    text(1142,1189,"竖线代表六个可选挡面",21,MUTED)
    text(65,1241,"沿 X 标位置，圆片为缩小示意。实际松板时刻和坐标由俯拍核对，不能把撞到挡块的时刻直接当成分离。",21,MUTED)
    canvas.save(HERE/"layout.png")
if __name__=="__main__":draw()
