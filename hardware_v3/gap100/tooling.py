"""G01 lift-off cradle, G02 registration spider and five opt-in caliper check bars."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile,ZIP_DEFLATED
import math,json,sys
import numpy as np
import cadquery as cq
import trimesh
from .matrix import ROOT,rows
XYZ=(0.,0.,0.)
Z=(0.,0.,1.)
LENGTHS=(95,99,100,101,105)
INNER=33.9


def box(x,X,y,Y,z,Z):
    return cq.Solid.makeBox(X-x,Y-y,Z-z,(x,y,z))


def cyl(r,h,x=0.,y=0.,z=0.):
    return cq.Solid.makeCylinder(r,h,(x,y,z))


def cradle():
    # Opening faces the nearest supporting plane of the square. Orient the
    # radial index notch away from the car. Full vertical lift after placement.
    base=cyl(38.,2.4).cut(cyl(INNER,4.,z=-.5),box(-45.,-25.,-44.,44.,-1.,4.))
    for s in (-1,1):
        tab=box(-8.,8.,35.,45.,0.,2.4).fuse(box(-8.,8.,42.,45.,0.,8.))
        tab=tab.cut(box(-.55,.55,43.,46.,-1.,9.))
        if s<0:tab=tab.mirror("XZ")
        base=base.fuse(tab)
    arrow=box(36.,43.,-5.,5.,0.,2.4).cut(box(41.,44.,-.55,.55,-1.,4.))
    return base.fuse(arrow).clean()


def spider():
    # Three flats and cylindrical tips at nominal radius 33.5. Large tapered
    # viewing well, thin floor, no pin through the ground or through the chess.
    base=cyl(8.,10.)
    for a in (0,120,240):
        beam=box(3.,34.,-2.5,2.5,0.,2.4).fuse(box(30.,34.,-4.,4.,0.,2.4))
        beam=beam.intersect(cyl(33.5,2.4))
        base=base.fuse(beam.rotate(XYZ,Z,a))
    return base.cut(cyl(.85,12.,z=-1.),cq.Solid.makeCone(.85,6.,9.,(0.,0.,1.))).clean()


def gauge(n,j):
    bar=box(0.,n,-4.,4.,0.,6.)
    bar=bar.cut(box(5.,n-23.,-2.3,2.3,-1.,7.))
    for k in range(j):bar=bar.cut(cyl(1.25,8.,x=n-4.-k*4.,z=-1.))
    return bar.clean()


def save(name,s):
    assert s.isValid() and len(s.Solids())==1
    b=s.BoundingBox()
    assert b.zmin>=-.001
    step=ROOT/"step"/(name+".step")
    stl=ROOT/"stl"/(name+".stl")
    cq.exporters.export(s,str(step))
    reread=cq.importers.importStep(str(step)).val()
    assert reread.isValid() and abs(reread.Volume()-s.Volume())<.005
    shifted=s.translate((-b.xmin,-b.ymin,-b.zmin))
    cq.exporters.export(shifted,str(stl),tolerance=.015,angularTolerance=.08)
    m=trimesh.load_mesh(stl,process=True)
    assert m.is_watertight and m.is_volume and len(m.split())==1
    assert np.max(abs(m.bounds[0]))<.002 and abs(m.volume/s.Volume()-1.)<.001
    return dict(size_mm=[round(x,4) for x in (b.xlen,b.ylen,b.zlen)],volume_mm3=s.Volume(),
       petg_full_g=s.Volume()*.00127,minimum_x=b.xmin,
       stl_sha256=sha256(stl.read_bytes()).hexdigest(),step_sha256=sha256(step.read_bytes()).hexdigest())


def build():
    for sub in ("step","stl"):(ROOT/sub).mkdir(exist_ok=True)
    parts={"G01":cradle(),"G02":spider()}
    for j,n in enumerate(LENGTHS,1):parts["G03_"+str(n)]=gauge(n,j)
    c,w=parts["G01"],parts["G02"]
    info={name:save(name,obj) for name,obj in parts.items()}
    assert abs(w.distance(c)-.4)<.001
    assert abs(c.distance(cyl(33.5,17.))-.4)<.001
    for angle in (-10,0,10):
        assert abs(c.distance(w.rotate(XYZ,Z,angle))-.4)<.001
    # Analytic supporting plane proof. At every sample the entire square lies
    # at least (radius+gap) behind the centre, along the tool's local +X.
    worst=1000.
    for r in rows():
        angle=math.radians(r["outward_axis_from_body_x_deg"])
        dots=[(r["x_forward_mm"]-x)*math.cos(angle)+(r["y_left_mm"]-y)*math.sin(angle)
              for x in (-147,147) for y in (-147,147)]
        assert abs(min(dots)-r["gap_mm"]-33.5)<1.e-6
        worst=min(worst,min(dots)+min(info[name]["minimum_x"] for name in ("G01","G02")))
    assert worst>=8.4999
    # Exact CAD check at minimum contact for each distinct local corner normal.
    for a in (0,15,30,45):
        t=math.radians(a)
        origin=(147.+33.5*math.cos(t),147.+33.5*math.sin(t),0.)
        car=box(-147.,147.,-147.,147.,3.,49.)
        for part in (c,w):
            placed=part.rotate(XYZ,Z,a).translate(origin)
            assert car.distance(placed)>8.4999
    for name,second in [("align",w),("lower_disc",cyl(33.5,17.))]:
        assembly=cq.Assembly(name=name)
        assembly.add(c,name="G01",color=cq.Color(.11,.48,.53))
        assembly.add(second,name="insert" if name=="align" else "disc",color=cq.Color(.95,.52,.18))
        assembly.save(str(ROOT/(name+".step")))
    # Distinct assembly shows the gauge alone at the nominal radial gap.
    s=cq.Assembly(name="straight_check")
    for key,part in [("plate",box(-1.75,0.,-100.,100.,3.,49.)),
                     ("disc",cyl(33.5,17.,x=133.5)),("G03",parts["G03_100"])]:
        s.add(part,name=key)
    s.save(str(ROOT/"gauge_100.step"))
    meta=dict(bench_only=True,parts=info,centred_clearance_mm=.4,
        ideal_car_margin_mm=worst,poses_checked=len(rows()),check_plane_z_mm=[3.,6.],
        all_parts_g=sum(v["petg_full_g"] for v in info.values()),
        placement_pair_g=info["G01"]["petg_full_g"]+info["G02"]["petg_full_g"])
    (ROOT/"inspection.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
    print(meta["all_parts_g"],meta["placement_pair_g"],worst)
    return meta


def plate_file():
    sys.path.insert(0,str(ROOT.parent/"tactile_fit"))
    import plate
    sys.path.pop(0)
    # Reuse the repository's validated binary STL -> unit-aware triangle packer.
    path=ROOT/"gap100.3mf"
    plate.OUT=path
    plate.SOURCES=ROOT/"stl"
    plate.LAYOUT=[("G01",12,12),("G02",95,12)]
    plate.LAYOUT.extend([("G03_"+str(n),12,113+17*j) for j,n in enumerate(LENGTHS)])
    record=plate.build()
    with ZipFile(path) as archive:files={k:archive.read(k) for k in archive.namelist()}
    key="3D/3dmodel.model"
    files[key]=files[key].replace(b"Mini 294 front A sensor fixture",b"Mini 294 gap 100 tabletop gauges")
    with ZipFile(path,"w",ZIP_DEFLATED) as archive:
        for name,b in files.items():archive.writestr(name,b)
    record["sha"]=sha256(path.read_bytes()).hexdigest()
    sys.path.append(str(ROOT.parents[1]/"tmp"/"pulse_3mf_check"))
    import lib3mf
    model=lib3mf.get_wrapper().CreateModel()
    reader=model.QueryReader("3mf")
    reader.SetStrictModeActive(True)
    reader.ReadFromFile(str(path))
    assert reader.GetWarningCount()==0
    it=model.GetBuildItems()
    bounds=[]
    gaps=[]
    while it.MoveNext():
        item=it.GetCurrent()
        obj=item.GetObjectResource()
        assert obj.IsValid() and obj.IsManifoldAndOriented()
        b=item.GetOutbox()
        p,q=np.array(b.MinCoordinate),np.array(b.MaxCoordinate)
        assert abs(p[2])<.001 and min(p[:2])>=9.999 and max(q[:2])<=210.
        for a,c in bounds:gaps.append(float(np.max(np.maximum(p[:2]-c[:2],a[:2]-q[:2]))))
        bounds.append((p,q))
        record["parts"][str(obj.GetResourceID())]["bounds_mm"]=[p.tolist(),q.tolist()]
    assert len(bounds)==7 and min(gaps)>=8.
    record.update(bed_mm=[220,220],min_xy_gap_mm=min(gaps),lib3mf_strict=True,warnings=0)
    (ROOT/"plate.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
    print(len(bounds),min(gaps))


if __name__=="__main__":
    build()
    plate_file()
