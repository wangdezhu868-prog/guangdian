"""Build the off-board datum bridge. All CAD coordinates are n,t,z in millimetres."""
import json, math, hashlib, itertools, zipfile, contextlib
import cadquery as cq
import numpy as np
import trimesh
from .reconcile import ROOT, HALF, STATION, BLOCK, SIGN, DATUM
from ..tactile_fit import plate

S=ROOT/"step"
P=ROOT/"stl"
M=ROOT/"heading.3mf"
X=(1,0,0)
def box(x,X,y,Y,z,Z):
    return cq.Solid.makeBox(X-x,Y-y,Z-z,(x,y,z))

def rod(x,X,d):
    return cq.Solid.makeCylinder(d/2,X-x,(x,0,7.5),(1,0,0))

def hex_prism(x,X,af):
    d=af/math.sqrt(3)
    pts=[(d*math.cos(i*math.pi/3),d*math.sin(i*math.pi/3)) for i in range(6)]
    return cq.Workplane("YZ",origin=(x,0,7.5)).polyline(pts).close().extrude(X-x).val()

def shoe():
    # Inside datum vertical on n=205 seats against the outside of the rail.
    w=box(181,246,-14,14,15,21).fuse(box(181,189.3,-14,14,.8,15),
          box(205,214,-14,14,.8,15),box(205,210,-14,-4,21,27),box(205,210,4,14,21,27))
    mark=cq.Workplane("XY",origin=(0,0,14)).polyline([(243,0),(247,-2),(247,2)]).close().extrude(8).val()
    return w.cut(rod(179,191,4.5),hex_prism(179,184.6,7.4),mark).clean()

def spacer():
    return box(150,190,-6,6,0,12).cut(box(155,185,-3,3,-1,13)).clean()

def rail():
    return box(DATUM,DATUM+15,-150,150,0,15).cut(box(DATUM+1.5,DATUM+13.5,-151,151,1.5,13.5))

def print_part(s,k):
    assert s.isValid() and len(s.Solids())==1
    cq.exporters.export(s,str(S/f"{k}.step"))
    p=s.rotate((0,0,0),X,90) if k=="H01" else s
    b=p.BoundingBox()
    p=p.translate((-b.xmin,-b.ymin,-b.zmin))
    path=P/f"{k}.stl"
    cq.exporters.export(p,str(path),tolerance=.014,angularTolerance=.12)
    mesh=trimesh.load(path)
    assert mesh.is_watertight and mesh.is_volume and len(mesh.split())==1
    assert abs(mesh.volume/s.Volume()-1)<1e-4
    return dict(mm=mesh.extents.round(4).tolist(),volume_mm3=s.Volume(),
                solid_petg_g=1.27e-3*s.Volume(),watertight=True)

def pack3mf():
    import lib3mf
    from unittest.mock import patch
    layout=[("H01",10,10),("H01",10,45),("H02",10,80),("H02",58,80)]
    with patch.multiple(plate,OUT=M,SOURCES=P,LAYOUT=layout):
        info=plate.build()
    with zipfile.ZipFile(M) as z:
        parts=[(key,z.read(key).replace(b'Mini 294 front A sensor fixture',b'M294 external heading gauge - H01 and H02')) for key in z.namelist()]
    with zipfile.ZipFile(M,"w") as z:
        for key,data in parts:
            z.writestr(zipfile.ZipInfo(key,(2026,1,1,0,0,0)),data,zipfile.ZIP_DEFLATED)
    info["sha"]=hashlib.sha256(M.read_bytes()).hexdigest()
    w=lib3mf.get_wrapper()
    m=w.CreateModel()
    r=m.QueryReader("3mf")
    r.SetStrictModeActive(True)
    r.ReadFromFile(str(M))
    assert r.GetWarningCount()==0
    meshes=m.GetMeshObjects()
    count=0
    while meshes.MoveNext():
        obj=meshes.GetCurrentMeshObject()
        assert obj.IsValid() and obj.IsManifoldAndOriented()
        assert obj.GetTriangleCount()==info["parts"][str(obj.GetResourceID())]["triangles"]
        count+=1
    it=m.GetBuildItems()
    bounds=[];gaps=[]
    while it.MoveNext():
        obj=it.GetCurrent()
        b=obj.GetOutbox()
        p,q=np.array(b.MinCoordinate),np.array(b.MaxCoordinate)
        assert abs(p[2])<1e-4 and min(p[:2])>=9.999 and max(q[:2])<=100.001
        for a,b in bounds:gaps.append(float(np.maximum(p[:2]-b[:2],a[:2]-q[:2]).max()))
        bounds.append((p,q))
        info["parts"][str(obj.GetObjectResourceID())]["bounds_mm"]=[p.tolist(),q.tolist()]
    assert count==len(bounds)==4 and min(gaps)>7.999
    info.update(lib3mf_strict=True,warnings=0,bed_mm=[110,105],min_xy_gap_mm=min(gaps))
    return info

def check_pair(a,b):
    c,d=a.BoundingBox(),b.BoundingBox()
    if min(min(getattr(c,k+"max"),getattr(d,k+"max"))-
           max(getattr(c,k+"min"),getattr(d,k+"min")) for k in "xyz")<1e-7:return 0.
    return a.intersect(b).Volume()

def fixture(kind,panels,post):
    rail_blue=(.15,.32,.44)
    orange=(.92,.48,.1)
    steel=(.64,.68,.7)
    cyan=(.09,.56,.58)
    scene=cq.Assembly(name=kind)
    pieces={}
    def insert(name,obj,fill,y=0):
        placed=obj.translate((0,y,0))
        assert placed.isValid()
        scene.add(placed,name=name,color=cq.Color(*fill))
        pieces[name]=placed
    insert("Rail",rail(),rail_blue)
    if kind=="zero":
        insert("Master",box(130,150,-150,150,0,30),cyan)
        for side,sgn in zip("MP",SIGN):
            insert("H02_"+side,spacer(),orange,BLOCK*sgn)
    else:
        for i,s in enumerate(panels):
            insert("Fixed_"+str(i),s,cyan)
    for side,sgn in zip("MP",SIGN):
        t=STATION*sgn
        insert("H01_"+side,shoe(),orange,t)
        insert("Nut_"+side,hex_prism(181.4,184.6,7).cut(rod(179,186,4.01)),steel,t)
        insert("Screw_"+side,rod(178,190,4).fuse(rod(174,178,7)),steel,t)
        insert("Depth_tip_"+side,box(post,210,-1.5,1.5,21.2,22.5),(.7,.23,.12),t)
        insert("Beam_end_"+side,box(210,360,-8,8,21,24.5),steel,t)
        target=pieces["Master"] if kind=="zero" else panels[int(sgn<0)]
        assert pieces["Depth_tip_"+side].distance(target)<1e-6
    volumes=[]
    for k,l in itertools.combinations(pieces,2):
        v=check_pair(pieces[k],pieces[l]);volumes.append(v)
        assert v<1e-5,(k,l,v)
    scene.save(str(S/(kind+".step")))
    restored=cq.importers.importStep(str(S/(kind+".step"))).val()
    assert restored.isValid() and len(restored.Solids())==len(pieces)
    return dict(solids=len(pieces),pairs=len(volumes),max_intersection_mm3=max(volumes),both_tips_touch=True)

def main():
    S.mkdir(exist_ok=True)
    P.mkdir(exist_ok=True)
    data={k:print_part(fn(),k) for k,fn in [("H01",shoe),("H02",spacer)]}
    data["pack"]=pack3mf()
    data["zero"]=fixture("zero",[],150.)
    for key,dist,files in [
        ("measure",HALF,["mechanical/light/step/01_flank_A.step","mechanical/light/step/02_flank_B.step"]),
        ("measure_T",145.8,["tactile/step/T01.step","tactile/step/T02.step"])]:
        panels=[cq.importers.importStep(str(ROOT.parent/p)).val() for p in files]
        data[key]=fixture(key,panels,dist)
        # Entire blade envelope including +/-5 mm axle registration and +/-3 deg yaw.
        # t_body = (t - cy - h sin(theta)) / cos(theta), on the face.
        a=math.radians(3.)
        limit=5+2+2
        low=(STATION-limit-dist*math.sin(a))
        high=(STATION+limit+dist*math.sin(a))/math.cos(a)
        for i,p in enumerate(panels):
            u,v=(low,high) if i==0 else (-high,-low)
            target=box(dist-.4,dist,u,v,20.5,23.5)
            loss=target.cut(p).Volume()
            assert loss<1e-6,(loss,key,i)
        data[key].update(upper_solid_range_abs_t_mm=[low,high],tested_z_mm=[20.5,23.5],
            min_rail_to_corner_mm=180-5-dist*(math.cos(a)+math.sin(a)),
            min_screw_to_corner_mm=180-16-5-147*(math.cos(a)+math.sin(a)))
    (ROOT/"inspection.json").write_text(json.dumps(data,indent=2)+"\n","utf8")
    print(data["pack"]["solid_1p27_g"],data["measure"],data["measure_T"])

if __name__=="__main__":main()
