"""CPU orthographic CAD and scaled plan. Uses the exported solids and tables."""
import json,os,sys
from pathlib import Path
sys.dont_write_bytecode=True
from design import HERE
sys.path.insert(0,str(HERE.parent/"near"))
sys.path.insert(0,str(HERE.parent/"mechanical"))
import geometry as g
import preview
from PIL import Image,ImageDraw,ImageFont
import numpy as np

INK="#122f45";TEAL="#007b76";ORANGE="#bd541b";DIM="#52687b";BLUE="#3569a6"


def render(file,w,h,dummy):
    solids=g.read(file)
    view=np.array([-.74,-.80,.62]) if dummy else np.array([.71,-.79,.68])
    view/=np.linalg.norm(view)
    u=np.cross([0,0,1],view)
    u/=np.linalg.norm(u)
    transform=np.array([u,-np.cross(view,u),view]).T
    entries=[]
    for s in solids:
        b=s.BoundingBox()
        col=preview.color(b)
        if dummy:
            col="#5babb5" if b.zlen>180 else "#cbdbdd" if b.xlen>260 else "#88a5ad"
            if b.zmin>205:col="#377e86"
            if b.zmin>=254:col="#f0da99"
            if b.xmin>100 and b.zmin>205:col="#f38437"
            if b.zmin<1:col="#2a4355"
        elif b.xlen>172 and b.xlen<180 and b.zmax>250:col="#f98b3e"
        elif b.zmin>254 and b.xlen>79:col="#f0da99"
        p,faces=g.tess(s)
        entries.append((p@transform,faces,col))
    xy=np.concatenate([v for v,_,_ in entries])
    low=xy.min(0);high=xy.max(0)
    scale=min((w-8)/(high[0]-low[0]),(h-8)/(high[1]-low[1]))
    off=np.array([w/2,h/2,0])-(high+low)*scale/2
    depth=np.full((h,w),-1.e5)
    rgb=np.full((h,w,3),255,np.uint8)
    for p,f,col in entries:
        triangles=(p*scale+off)[f]
        n=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1.e-9)
        base=preview.rgb(col)
        for (a,b,c),normal in zip(triangles,n):
            if normal[2]>=0:continue
            x0,x1=int(min(a[0],b[0],c[0]))+1,int(max(a[0],b[0],c[0]))+1
            y0,y1=int(min(a[1],b[1],c[1]))+1,int(max(a[1],b[1],c[1]))+1
            if x1<=x0 or y1<=y0:continue
            yy,xx=np.ogrid[y0:y1,x0:x1]
            b=b-a;c=c-a
            den=b[0]*c[1]-b[1]*c[0]
            if abs(den)<1.e-9:continue
            du=((xx-a[0])*c[1]-(yy-a[1])*c[0])/den
            dv=((yy-a[1])*b[0]-(xx-a[0])*b[1])/den
            z=depth[y0:y1,x0:x1]
            sampled=a[2]+du*b[2]+dv*c[2]
            keep=(du>=0)&(dv>=0)&(du+dv<=1)&(sampled>z)
            z[keep]=sampled[keep]
            rgb[y0:y1,x0:x1][keep]=(base*(.76+.34*normal@[.55,.68,-.6])).clip(0,255).astype(np.uint8)
    edge=(np.max(np.abs(np.gradient(depth)),axis=0)>3)&(depth>-1e4)
    rgb[edge]=(rgb[edge]*.68).astype(np.uint8)
    return Image.fromarray(rgb)


def main():
    p=Image.new("RGB",(1900,1370),"#eff4f5")
    d=ImageDraw.Draw(p)
    def text(x,y,label,sz=25,col=INK,b=False,anchor="lm"):
        font=ImageFont.truetype(os.environ.get("GD_CJK_BOLD" if b else "GD_CJK_FONT",
                 r"C:\Windows\Fonts\msyhbd.ttc" if b else r"C:\Windows\Fonts\msyh.ttc"),sz)
        d.text((x,y),label,font=font,fill=col,anchor=anchor)
    def card(a,b,c,e):
        d.rounded_rectangle((a,b,c,e),radius=18,fill="white")
    d.rectangle((0,0,1900,132),fill=INK)
    text(46,48,"近距反应台架   /   手推假对手与顶标",43,"white",True)
    text(48,102,"D06  ·  两车正方向均朝 +X     /     名义板宽 294 mm     /     俯视标记只供实验，场外数据不进入控制",24,"#c0e9ed")
    card(32,154,926,745);card(954,154,1868,745)
    text(60,201,"假对手   /   ID 6",30,INK,True)
    text(895,201,"一张 A1 泡沫板",23,TEAL,True,"rm")
    text(981,201,"本车   /   ID 4",30,INK,True)
    text(1838,201,"保留 D54 和四个原桥孔",23,TEAL,True,"rm")
    target=render(HERE/"D06_target.step",1000,733,True).resize((563,413),Image.Resampling.LANCZOS)
    carrier=render(HERE/"D54_ID4.step",1100,830,False).resize((580,438),Image.Resampling.LANCZOS)
    p.paste(target,(52,242));p.paste(carrier,(965,224))
    for x,y,label in [(620,285,"顶标可换高度"),(620,430,"后侧手推板"),(620,575,"平面连续反射面"),
                      (1558,285,"ID 4 台面"),(1558,430,"两根相同拱架"),(1558,575,"测试前确认急停")]:
        text(x,y,label,25,TEAL,True)
    for x,y,label in [(620,341,"260 / 240 mm"),(620,486,"仅在本车禁驱时用"),(620,631,"294 × 207 mm"),
                      (1558,341,"中心高 260 mm"),(1558,486,"实心共约 32.54 g"),(1558,631,"保留上方操作空间")]:
        text(x,y,label,23,DIM)
    text(59,701,"白靶与外观纸分次测试，近距主摄先用矮靶。",24,DIM)
    text(979,701,"ID 4 和 ID 6 分别按实测纸标高度解算，换配置重录。",24,DIM)
    card(32,769,926,1305);card(954,769,1868,1305)
    text(60,813,"手推路径   /   俯视坐标，单位 mm",29,INK,True)
    def point(x,y):return (106+x*.414,857+y*.414)
    d.rectangle((*point(0,0),*point(1500,1000)),fill="#edf4f5",outline="#57748a",width=2)
    for q in ((0,0),(1500,0),(1500,1000),(0,1000),(750,0)):
        x,y=point(*q)
        d.rectangle((x-5,y-5,x+5,y+5),fill=INK)
    d.rectangle((*point(83,353),*point(377,647)),outline=TEAL,fill="#ceeae6",width=3)
    text(*point(230,500),"本车",23,TEAL,True,"mm")
    def path(x1,y1,x2,y2,color,letter):
        d.line((*point(x1,y1),*point(x2,y2)),fill=color,width=6)
        for x,y in (point(x1,y1),point(x2,y2)):
            d.ellipse((x-8,y-8,x+8,y+8),fill=color)
        if x1==x2:text(*point(x1,y1-83),letter,24,color,True,"mm")
        else:text(*point(x2+74,y2),letter,24,color,True,"mm")
    path(800,260,800,740,ORANGE,"B")
    path(1030,260,1030,740,BLUE,"C")
    path(800,500,1150,500,TEAL,"A")
    text(123,889,"+X  →",21,DIM)
    text(124,922,"+Y  ↓",21,DIM)
    for i,(name,q,col) in enumerate((("A  纵移","1150 - 800",TEAL),("B  横移","X = 800",ORANGE),("C  横移","X = 1030",BLUE))):
        text(748,934+108*i,name,24,col,True)
        text(748,975+108*i,q,20,DIM)
    text(981,814,"正中目标的几何通过范围",29,INK,True)
    text(983,866,"31° 主摄  ·  横轴为两车前缘间隙，单位 mm",24,DIM)
    out=json.loads((HERE/"projection.json").read_text("utf8"))["intervals"]
    for i,(key,col) in enumerate((("260",ORANGE),("240",TEAL))):
        v=out[key]
        y=942+109*i
        text(986,y,f"标高 {key}",23,col,True)
        d.rounded_rectangle((1125,y-12,1825,y+12),radius=8,fill="#e4edf0")
        a,b=v["first_centered_gap_mm"],v["last_centered_gap_mm"]
        d.rounded_rectangle((1125+a,y-12,1125+b,y+12),radius=8,fill=col)
        text(1125+(a+b)/2,y+39,f"{a} - {b}",22,col,True,"mm")
    text(984,1157,"用理想外框和原标定点，经解码与地面投影筛选。",23,DIM)
    text(984,1201,"不代表真实网络检出率或车辆可用制动距离。",23,DIM)
    text(984,1254,"实车刹停先做空跑，固定靶测试时人员退出。",25,ORANGE,True)
    text(47,1338,"台架专用    /    本车禁驱时才手推目标。假车不作缓冲器，独立停距和场地余量必须实测。",23,DIM)
    p.save(HERE/"overview.png")


if __name__=="__main__":main()
