"""Orthographic, CPU-only z-buffer for the actual assembly and DXF cutting plan."""
import csv, json, argparse, os
from pathlib import Path
import cadquery as cq
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import ezdxf

ROOT=Path(__file__).resolve().parent
BLACK="#0e2940"; MUTED="#425d72"; TEAL="#078782"; ORANGE="#b54b0d"
FONT=os.environ.get("GD_CJK_FONT",r"C:\Windows\Fonts\msyh.ttc")
BOLD=os.environ.get("GD_CJK_BOLD",r"C:\Windows\Fonts\msyhbd.ttc")


def rgb(c):
    return np.array([int(c[k:k+2],16) for k in (1,3,5)])


def color(b):
    if b.xlen>280: return "#99bacb"
    if b.xlen>225: return "#667589"
    if b.zmin<1: return "#243345"
    if b.zmax<56: return "#14b1aa"
    if b.zmin<20: return "#436a78"
    if b.zlen>100: return "#ee8326"
    if b.zmin>210: return "#252f45"
    if b.ymax < -95 and b.xmax < -50: return "#e15249"
    if b.xlen>100: return "#219879"
    if b.xlen>80: return "#495875"
    if b.zmin>=139: return "#956dc9"
    return "#566575"


def body(file,W=1000,H=870):
    obj=cq.importers.importStep(str(file))
    solids=[s for v in obj.vals() for s in v.Solids()]
    print(file.name,len(solids))
    V=np.array([.62,-.84,.59])
    V/=np.linalg.norm(V)
    R=np.cross([0.,0.,1.],V)
    R/=np.linalg.norm(R)
    U=np.cross(V,R)
    map3=np.array([R,-U,V]).T
    entries=[]
    for s in solids:
        col=color(s.BoundingBox())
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
        base=rgb(col)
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


def build(folder):
    info=json.loads((folder/"inspection.json").read_text())
    canvas=Image.new("RGB",(1920,1160),"#f0f4f8")
    d=ImageDraw.Draw(canvas)
    def text(x,y,msg,size=24,color=BLACK,bold=False):
        d.text((x,y),msg,fill=color,font=ImageFont.truetype(BOLD if bold else FONT,size),anchor="lm")
    d.rectangle([0,0,1920,132],fill=BLACK)
    text(50,49,"四面推棋车  /  机械装配与加工基准",43,"white",True)
    typ="轻量版" if info["config"].get("lightweight") else "整面版"
    if info["config"].get("four_cameras"): typ="四相机扩展版"
    text(52,103,"WHEELTEC Mini 麦轮包络   ·   "+typ+"   ·   挡板固定，棋子始终在车外贴地滑动",23,"#bde4e7")
    text(1440,63," × ".join(str(round(x)) for x in info["max_occupied_mm"])+" mm",36,"#74ded4",True)
    d.rounded_rectangle((35,158,1080,1030),radius=18,fill="white")
    d.rounded_rectangle((1104,158,1885,1030),radius=18,fill="white")
    text(69,206,"01    三维装配",29,BLACK,True)
    text(1136,206,"02    顶板俯视图",29,BLACK,True)
    text(1546,206,"+X  向前      +Y  向左",20,MUTED)
    rendered=body(folder/"mounted.step",1970,1330).resize((985,665),Image.Resampling.LANCZOS)
    canvas.paste(rendered,(68,248))
    for ix,(k,c) in enumerate((("固定挡板","#14b1aa"),("相机桥","#ee8326"),("外设打印件","#956dc9"),("主机占位","#219879"),("底盘占位","#667589"))):
        x=74+ix*197
        d.rounded_rectangle((x,950,x+26,976),5,fill=c)
        text(x+35,963,k,21,MUTED)
    ox,oy=1496,560
    def view(x,y):return (ox+2.11*x,oy-2.11*y)
    doc=ezdxf.readfile(folder/"cut"/"deck_cut_mm.dxf")
    for i,p in enumerate(doc.modelspace().query("LWPOLYLINE")):
        coords=[view(x,y) for x,y in p.get_points("xy")]
        d.polygon(coords,fill="#d7e5ee" if i==0 else "white",outline="#416175",width=2)
    with (folder/"cut"/"interfaces.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            x,y=view(float(row["x_mm"]),float(row["y_mm"]))
            r=max(4,1.055*float(row["diameter_mm"]))
            c=TEAL if row["cut"]=="True" else "#d8561c"
            d.ellipse((x-r,y-r,x+r,y+r),fill="white",outline=c,width=3)
    text(1443,555,"副机预留" if info["config"].get("four_cameras") else "雷达 / MCU",20,BLACK,True)
    text(1442,391,"主机预留",21,MUTED)
    text(1175,907,"●   已开孔位     "+str(info["drill_count"])+" 孔     /     板厚 "+str(info["config"]["deck_thickness_mm"])+" mm",23,TEAL,True)
    if info["complete_stock_interface"]:
        text(1175,953,"●   已包含用户实测的四个底盘孔",23,TEAL,True)
    else:
        text(1175,953,"●   原车四孔仅作示例，实测前不下钻",23,ORANGE,True)
    text(55,1079,f'结构实心质量估算   {info["FDM_if_solid_g"]:.2f} g   PETG     +     {info["deck_solid_g"]:.2f} g   G10',27,BLACK,True)
    text(55,1125,"质量不含外设打印件、紧固件及整车。图中电气体块与底盘只表示占位，实际器件、插头和线束须复核。",22,MUTED)
    text(1511,1096,f'防钻下缘  {info["config"]["skirt_gap_mm"]:g} mm',28,TEAL,True)
    canvas.save(folder/"views"/"layout.png")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path,nargs="?",default=ROOT/"light")
    build(p.parse_args().folder)
