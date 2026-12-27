"""Bench cradle model. Coordinates x forward, y left, z up. CPU only."""
import csv,json,hashlib,zipfile,itertools,math
from unittest.mock import patch
import cadquery as cq
import numpy as np
import trimesh,ezdxf
from ..tactile_fit import plate
from .geometry import ROOT,X,Y,STATIONS,ORIENTATION,TAGS,SLOPES,STROKE,GAP,CENTRE,TIP,R,MID,RAIL,BASE,MIDDLE,holes,matrix
S=ROOT/"step"
P=ROOT/"stl"
O=(0,0,0)
Z=(0,0,1)
A=(1,0,0)
B=(0,1,0)
def box(x,X,y,Y,z,H):
    return cq.Solid.makeBox(X-x,Y-y,H-z,(x,y,z))
def tube(d,origin,h,axis=Z):
    return cq.Solid.makeCylinder(d/2,h,origin,axis)
def rot(s,j):
    return s if not j else s.rotate(O,Z,j*90)
def poly(pts,z,h):
    return cq.Workplane("XY",origin=(0,0,z)).polyline(pts).close().extrude(h).val()
def load(name):
    return cq.importers.importStep(str(ROOT.parent/"mechanical/light/step"/(name+".step"))).val()
def tray():
    part=box(*X,*Y,0,6)
    tools=[]
    for name,x,y in holes():
        tools.extend([tube(4.6,(x,y,-1),8),cq.Solid.makeCone(4.6,2.3,2.3,(x,y,-.1),Z)])
    return part.cut(*tools).clean()
def foot(corner):
    if corner:
        part=box(99,137,99,137,6,12).fuse(box(118,137,118,137,12,19),box(128,144,128,144,19,49))
        voids=[tube(3.6,(123,136,h),24,A) for h in (24,38)]
        voids.extend([tube(3.6,(136,120,h),26,B) for h in (31,45)])
        voids.append(box(133,139,131.6,134.5,42,50))
    else:
        part=box(92,137,-14,14,6,12).fuse(box(119,137,-14,14,12,19),box(128,144,-14,14,19,47))
        voids=[tube(3.6,(123,t,h),24,A) for t in (-8,8) for h in (24,39)]
    voids.extend([tube(4.6,(x,y,5),10) for x,y in (BASE if corner else MIDDLE)])
    return part.cut(*voids).clean()
def guide(key):
    slope=SLOPES[key]
    x0,x1=MID-72,MID+72
    t=lambda x:RAIL+slope*(x-MID)
    shape=poly([(x0,108),(x1,108),(x1,t(x1)),(x0,t(x0))],6,6)
    voids=[tube(4.6,(x,119,5),9) for x in (-154,-44)]
    voids.extend([box(x,x+47,129,158,5,14) for x in (-153,-92)])
    # Identification, never on the guiding datum.
    for i in range(list(SLOPES).index(key)+1):voids.append(tube(4,(MID+8*(i-1),117,5),9))
    return shape.cut(*voids).clean()
def mounted(s,side):
    return s if side==1 else rot(s.translate((-MID,0,0)),2).translate((MID,0,0))
def fastener4(x,y):
    core=tube(4,(x,y,2.15),14.1).fuse(cq.Solid.makeCone(4,2,2,(x,y,.25),Z))
    return core,tube(8.2,(x,y,12),3.2).cut(tube(4.1,(x,y,11),7))
def fastener3(y,z):
    e=-9 if z==45 else 0
    core=tube(2.98,(122-e,y,z),23.5+e,A).fuse(cq.Solid.makeCone(1.5,3.05,1.55,(145.28,y,z),A))
    nut=tube(6.4,(125.6-e,y,z),2.4,A).cut(tube(3.1,(124-e,y,z),5,A))
    if z==45:nut=box(132.1,134.5,y-2.75,y+2.75,z-2.75,z+2.75).cut(tube(3.1,(131,y,z),5,A))
    return core,nut
def parts(key,sign):
    d={}
    def add(n,s):d[n]=s
    add("Tray",tray())
    for key0,k in ORIENTATION:
        add(key0+"_"+str(k),rot(load(key0),k))
        m=1 if key0.startswith("01") else -1
        for t,z in [(8,24),(8,39),(136,24 if m==1 else 31),(136,38 if m==1 else 45)]:
            for j,f in enumerate(fastener3(m*t,z)):
                add(f"S3_{m}_{k}_{t}_{z}_{j}",rot(f,k))
    for key0,k in STATIONS:add(key0+"_"+str(k),rot(foot(key0=="P01"),k))
    add(key,mounted(guide(key),sign))
    for name,x,y in holes():
        if name.startswith("guide") and y*sign<0:continue
        for j,s in enumerate(fastener4(x,y)):add(f"S4_{x}_{y}_{j}",s)
    for i,(x,y) in TAGS.items():add("ID"+str(i),box(x-33.334,x+33.334,y-33.334,y+33.334,6,6.1))
    return d
def export(name,s):
    assert s.isValid() and len(s.Solids())==1
    cq.exporters.export(s,str(S/(name+".step")))
    b=s.BoundingBox()
    obj=s.translate((-b.xmin,-b.ymin,-b.zmin))
    path=P/(name+".stl")
    obj.exportStl(str(path),tolerance=.025,angularTolerance=.16,relative=False)
    m=trimesh.load_mesh(path)
    assert m.is_volume and m.is_watertight and len(m.split())==1
    assert abs(m.volume/s.Volume()-1)<.001
    return dict(box_mm=m.extents.round(4).tolist(),mass_solid_g=1.27e-3*s.Volume(),triangles=len(m.faces))
def pack(name,layout):
    import lib3mf
    dst=ROOT/(name+".3mf")
    with patch.multiple(plate,OUT=dst,SOURCES=P,LAYOUT=layout):data=plate.build()
    with zipfile.ZipFile(dst) as f:
        blobs={k:f.read(k).replace(b"Mini 294 front A sensor fixture",b"M294 off-board push-fit "+name.encode()) for k in f.namelist()}
    with zipfile.ZipFile(dst,"w") as f:
        for k,raw in blobs.items():f.writestr(zipfile.ZipInfo(k,(2026,1,1,0,0,0)),raw,zipfile.ZIP_DEFLATED)
    w=lib3mf.get_wrapper()
    m=w.CreateModel()
    reader=m.QueryReader("3mf")
    reader.SetStrictModeActive(True)
    reader.ReadFromFile(str(dst))
    assert reader.GetWarningCount()==0
    it=m.GetMeshObjects();n=0
    while it.MoveNext():
        mesh=it.GetCurrentMeshObject()
        assert mesh.IsValid() and mesh.IsManifoldAndOriented()
        n+=1
    it=m.GetBuildItems();bounds=[];gaps=[]
    while it.MoveNext():
        item=it.GetCurrent();b=item.GetOutbox()
        u,v=np.array(b.MinCoordinate),np.array(b.MaxCoordinate)
        assert min(u[:2])>=9.99 and max(v[:2])<=180.01 and abs(u[2])<1e-5
        for a,b in bounds:gaps.append(float(np.maximum(u[:2]-b[:2],a[:2]-v[:2]).max()))
        data["parts"][str(item.GetObjectResourceID())]["outbox_mm"]=[u.tolist(),v.tolist()]
        bounds.append((u,v))
    assert n==len(bounds)==len(layout) and min(gaps)>7.99
    data.update(sha=hashlib.sha256(dst.read_bytes()).hexdigest(),lib3mf_warnings=0,min_xy_gap_mm=min(gaps),bed_mm=[190,190])
    return data
def collision(a,b):
    u,v=a.BoundingBox(),b.BoundingBox()
    if any(min(getattr(u,j+"max"),getattr(v,j+"max"))<=max(getattr(u,j+"min"),getattr(v,j+"min"))+1e-7 for j in "xyz"):return 0.
    return a.intersect(b).Volume()
def colors(name):
    if name.startswith("ID"):return (.97,.95,.93)
    if name.startswith("P03"):return (.28,.55,.68)
    if name.startswith("P0"):return (.98,.55,.18)
    if name=="Tray":return (.86,.84,.76)
    if name.startswith("0"):return (.04,.54,.5)
    if name.startswith("S"):return (.28,.35,.38)
    return (.2,.35,.73)
def check():
    d=parts("P03P",-1)
    bad=[]
    for a,b in itertools.combinations(d,2):
        v=collision(d[a],d[b])
        if v>.00001:bad.append((a,b,v))
    assert not bad,bad[:6]
    guide_cases=[]
    slope=SLOPES["P03P"]
    for sign in (-1,1):
        for key,m in SLOPES.items():
            gp=mounted(guide(key),sign)
            line=lambda x:sign*RAIL+m*(x-MID)
            rail=poly([(x,line(x)+w*sign) for x,w in [(-210,0),(420,0),(420,20),(-210,20)]],0,20)
            assert gp.distance(rail)<1.e-6 and collision(gp,rail)<1e-6
            for v in (0,STROKE*.5,STROKE):
                assert gp.translate((v,v*m,0)).distance(rail)<1e-6
                assert max(collision(rail,s.translate((v,v*m,0))) for name,s in d.items() if name.startswith("0") or name=="Tray")<1e-6
            assert max(collision(gp,s) for name,s in d.items() if not name.startswith(("P03","S4","Datum")))<1.e-6
            guide_cases.append(dict(guide=key,side=sign,end_t_mm=STROKE*m))
            if key=="P03P" and sign==-1:d["Datum_rail"]=rail
    # Test the face and true last point with the actual CAD, including the diagonal seam.
    touches=[]
    for sign in (-1,1):
        for t in (72.,145.,150.,154.,158.):
            dx=(R**2-max(0,t-TIP)**2)**.5
            disc=tube(2*R,(CENTRE+dx,sign*t,0),17)
            fixed=[v for k,v in d.items() if k.startswith("0")]
            assert min(disc.distance(f) for f in fixed)<.00001
            assert max(collision(disc,f) for f in fixed)<.0001
            touches.append((sign*t,dx+CENTRE))
    d["Chess_target"]=tube(2*R,(CENTRE+R+GAP,154+GAP*slope,0),17)
    assembly=cq.Assembly(name="M294_Push")
    for k,v in d.items():assembly.add(v,name=k,color=cq.Color(*colors(k)))
    path=S/"sled.step"
    assembly.save(str(path))
    restored=cq.importers.importStep(str(path)).val()
    assert restored.isValid() and len(restored.Solids())==len(d)
    return dict(assembly_solids=len(d),checked_initial_pairs=math.comb(len(d)-2,2),guide_contacts=guide_cases,
                nominal_first_contact_local_t_n_mm=touches,marker_spacing_mm=TAGS[6][1]-TAGS[7][1])
def main():
    P.mkdir(exist_ok=True);S.mkdir(exist_ok=True)
    record=dict()
    for k,v in [("P01",foot(True)),("P02",foot(False)),*((k,guide(k)) for k in SLOPES)]:record[k]=export(k,v)
    record["carrier"]=pack("carrier",[("P01",10,10),("P01",64,10),("P02",118,10),("P02",10,66),("P02",72,66),("P03Z",10,106)])
    record["drift"]=pack("drift",[("P03P",10,10),("P03M",10,88)])
    doc=ezdxf.new("R2010",units=ezdxf.units.MM);m=doc.modelspace()
    m.add_lwpolyline([(x,y) for x,y in [(X[0],Y[0]),(X[1],Y[0]),(X[1],Y[1]),(X[0],Y[1])]],close=True)
    for _,x,y in holes():m.add_circle((x,y),2.3)
    doc.saveas(ROOT/"tray.dxf")
    cq.exporters.export(tray(),str(S/"tray.step"))
    with (ROOT/"holes.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["name","x","y","diameter","countersink_ground_side_d"])
        for row in holes():w.writerow([*row,4.6,9.0])
    with (ROOT/"cases.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,list(next(matrix())));w.writeheader();w.writerows(matrix())
    record["fixture"]=check()
    (ROOT/"inspection.json").write_text(json.dumps(record,indent=2)+"\n","utf8")
    print(record["fixture"])
if __name__=="__main__":main()
