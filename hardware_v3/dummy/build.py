"""Build the passive hand target, transferable carrier and clearance records."""
from pathlib import Path
import sys,os,itertools,json,math
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"near"))
from design import (shell_at,BOARD,FEET,T,CUTS,CARD,check_cuts,LIDAR)
import geometry as g
from geometry import np,cq,box,turn,cyl,overlap,read,tess
import aperture
import trimesh
import manifold3d as mf
import ezdxf
PETG=.00127


def cad_parts(tag_mm=260):
    items={k:box(*v) for k,v in shell_at(tag_mm).items()}
    for k,y in (("G2a",47.5),("G2b",-42.5)):
        items[k]=cq.Workplane("XZ",origin=(0,y,0)).polyline([(110,210),(133,210),(110,240)]).close().extrude(5).val()
    for i,pos in enumerate(FEET):
        items[f"P{i}"]=box(*pos)
    return items


def rail():
    # Cutout follows the cable passage, behind both camera supports.
    # Feet clamp to the former inner four camera bolts without touching PCBs.
    half=[(88.5,144),(88.5,147),(79.8,147),(78,149),(78,255)]
    inner=[(74.5,144),(74.5,238),(61.5,251)]
    pts=half+[(-x,z) for x,z in half[::-1]]+[(-x,z) for x,z in inner]+inner[::-1]
    solid=cq.Workplane("XZ",origin=(0,20,0)).polyline(pts).close().extrude(8).val()
    for x in (-84,84):
        solid=solid.cut(cyl(x,16,143,3.5,6))
    return solid.clean()


def jig():
    # Apex A to end 149 mm. B is the nominal 147 mm face. C checks 100 mm.
    p=[(0,0),(5,0),(7,4),(9,0),(105,0),(107,4),(109,0),(156,0),
       (156,23),(155.5,23),(154,19),(152.5,23),(9,23),(7,19),(5,23),(0,23)]
    s=cq.Workplane("XY").polyline(p).close().extrude(2.4).val()
    for x in (12,47,82,117):
        s=s.cut(box(x,x+29,6,17,-1,4))
    return s.clean()


def stl(key,obj,flip):
    assert obj.isValid() and len(obj.Solids())==1
    out=HERE/"step"/(key+".step")
    obj.exportStep(str(out))
    parts=read(out)
    assert len(parts)==1 and abs(parts[0].Volume()-obj.Volume())<.01
    s=parts[0].rotate((0,0,0),(1,0,0),90) if flip else parts[0]
    b=s.BoundingBox()
    path=HERE/"stl"/(key+".stl")
    s.translate((-b.xmin,-b.ymin,-b.zmin)).exportStl(str(path),tolerance=.015,
                angularTolerance=.09,relative=False,parallel=False)
    t=trimesh.load_mesh(path)
    assert t.is_volume and t.is_watertight and t.is_winding_consistent
    assert abs(t.volume-obj.Volume())/obj.Volume()<.001 and len(t.split(only_watertight=False))==1
    assert max(t.extents)<180 and np.max(np.abs(t.bounds[0]))<.001
    shape=mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices,np.float32),tri_verts=np.asarray(t.faces,np.uint32)))
    assert shape.status()==mf.Error.NoError
    area=[shape.slice(float(z)).area() for z in np.arange(.10,t.extents[2],.20)]
    assert min(area)>0
    return dict(STL_mm=np.round(t.extents,3).tolist(),PETG_g=round(obj.Volume()*PETG,3),
                wt=True,connected=True,slices_at_0_2_mm=len(area),minimum_mm2=round(min(area),3))


def export(path,parts):
    a=cq.Assembly(name="hand_target")
    for name,s in parts.items():
        col=(.15,.32,.46)
        if name.startswith("P"):col=(.33,.38,.47)
        if name.startswith(("G","I4_rail")):col=(.97,.52,.16)
        if name.startswith(("F","S")):col=(.12,.58,.56)
        if name.startswith("T") or name=="I4":col=(.87,.88,.82)
        a.add(s,name=name,color=cq.Color(*col))
    a.export(str(path))
    s=read(path)
    assert len(s)==len(parts) and all(v.isValid() for v in s)
    assert abs(sum(v.Volume() for v in s)-sum(v.Volume() for v in parts.values()))<.05
    b=cq.Compound.makeCompound(s).BoundingBox()
    return dict(solids=len(s),envelope_mm=np.round([b.xlen,b.ylen,b.zmax],4).tolist())


def check_interference(parts,old=()):
    count=0
    for (i,a),(j,b) in itertools.combinations(parts.items(),2):
        if i in old and j in old:continue
        assert overlap(a,b)<1.e-5,(i,j)
        count+=1
    return count


def mass_budget(parts,ref_area):
    solids=[s for k,s in parts.items() if not k.startswith("P")]
    feet=[s for k,s in parts.items() if k.startswith("P")]
    area=sum(s.Volume() for s in solids)/T/1e6
    assert abs(area-ref_area)<1.e-8
    mass_table=[]
    for density in (300,500,700):
        # Illustrative sheet mass. Assume feet and glue/tape/marker near center.
        area_g=area*density
        masses=np.array([s.Volume()*density/T/1e6 for s in solids])
        cm=masses@np.array([s.Center().toTuple() for s in solids])/sum(masses)
        assert max(np.abs(cm[:2]))<100
        mass_table.append(dict(surface_g_m2=density,sheet_g=round(area_g,2),
                                I4_top_g=round(.0064*density,2),board_only_com_mm=cm.round(2).tolist()))
    return dict(dummy_sheet_m2=round(area,6),cases=mass_table,
             feet_mm3=round(sum(s.Volume() for s in feet),3),foot_center_half_span_mm=118)


def robot_reference():
    near={k:read(g.ROOT/"step"/(k+".step"))[0] for k in ("D54","D54_keeper")}
    return g.components("D54",near,g.original())


def carrier_fit(frame,report):
    items=robot_reference()
    known=set(items)
    added={"I4_rail_A":frame,"I4_rail_B":frame.mirror("XZ"),"I4":box(*BOARD)}
    reserved=g.envelopes()
    reserved.update(radar=box(-42.5,42.5,-48.5,36.5,140,195),
                    emergency_hand=box(-112,-48,-148,-84,172,300))
    for v in added.values():
        for key,q in reserved.items():
            assert overlap(q,v)<1.e-5,key
    checks=check_interference({**items,**added},known)
    n=0
    bolts={}
    foot=read(g.BENCH/"step"/"B01_foot.step")[0]
    for x,y in itertools.product((-84,84),(-16,16)):
        new=added["I4_rail_A" if y>0 else "I4_rail_B"]
        old=items["bridge" if x>0 else "light_18"]
        deck=items["light_31"]
        leg=foot if x>0 else turn(foot,2)
        if y*x<0:leg=leg.mirror("XZ")
        probe=cyl(x,y,130,3.3,18)
        fat=cyl(x,y,130,4.,18)
        head=cyl(x,y,147,7.,3.7)
        rod=cyl(x,y,135,3.,12)
        nut=cyl(x,y,136,6.4,2.5).cut(cyl(x,y,135,3.2,4))
        for s in (new,old,deck,leg):
            assert overlap(probe,s)<1.e-5 and overlap(fat,s)>1,(x,y,s.BoundingBox().zmin)
        for key,pos in {**items,**added}.items():
            assert max(overlap(head,pos),overlap(rod,pos),overlap(nut,pos))<1.e-5,(x,y,key)
        # Alternate B01 paper bench, no D54 lower clip.
        bnut=cyl(x,y,130.,6.4,2.5)
        assert overlap(bnut,leg)<1.e-5
        for label,obj in (("screw",head.fuse(rod).clean()),("nut",nut)):
            bolts[f"{label}_{n}"]=obj
        n+=1
    verts=[]
    for shape in [*added.values(),*bolts.values()]:
        v,f=tess(shape)
        verts.append(v[f])
    mask=np.concatenate(verts)
    opt={}
    for key in ("M31","D54","rear"):
        triangles=mask if key!="rear" else mask*np.array([-1,-1,1])
        camera=g.ANG["M31" if key=="rear" else key]
        occlusion=aperture.project_surface(triangles,camera)
        assert occlusion.area<.001
        opt[key]=round(occlusion.area,5)
    # Approximate polar mask of new frame only, with hypothetical lidar pose.
    a=[]
    for x,y in itertools.product((-1,1),repeat=2):
        angles=[math.degrees(math.atan2(yy*y-LIDAR[1],xx*x-LIDAR[0])) for xx in (74.5,78) for yy in (12,20)]
        a.append([round(min(angles),3),round(max(angles),3)])
    build=export(HERE/"D54_ID4.step",{**items,**added,**bolts})
    build.update(changed_pairs=checks,extra_reserved_checks=len(added)*len(reserved),
                 camera_bolt_axes=n,new_fov_occlusion_px2=opt,added_posts_bearing_deg_left_positive=a,
                 ID4_mm=[0,0,260],stock_holes_measured=False)
    assert np.allclose(build["envelope_mm"],[294,294,260])
    report["owner"]=build
    return {**items,**added,**bolts}


def cuts():
    drawing=ezdxf.new("R2010",units=ezdxf.units.MM)
    drawing.layers.add("CUT",color=7)
    m=drawing.modelspace()
    for key,x,y,w,h in CUTS:
        y=841-y-h
        m.add_lwpolyline([(x,y),(x+w,y),(x+w,y+h),(x,y+h)],close=True,dxfattribs={"layer":"CUT"})
        if key=="G2":m.add_line((x,y),(x+w,y+h),dxfattribs={"layer":"CUT"})
        if key in ("T2","T3","T4","T5"):
            m.add_line((x,y+25),(x+w,y+25),dxfattribs={"layer":"CUT"})
    out=HERE/"cut"/"parts_5mm_A1.dxf"
    drawing.saveas(out)
    doc=ezdxf.readfile(out)
    assert doc.units==ezdxf.units.MM
    assert len(doc.modelspace().query("LWPOLYLINE"))==len(CUTS) and len(doc.modelspace().query("LINE"))==5


def main():
    for k in ("step","stl","cut"):(HERE/k).mkdir(exist_ok=True)
    check_cuts()
    cuts()
    parts=cad_parts()
    report=dict(target=export(HERE/"D06_target.step",parts))
    target=report["target"]
    assert np.allclose(target["envelope_mm"],[294,294,260])
    target.update(pairs=check_interference(parts),ID6_mm=[0,0,260],
                  frontal_mm=[294,207],bottom_mm=3,top_mm=210,
                  card_side_mm=round(CARD,4),budget=mass_budget(parts,check_cuts()))
    low=cad_parts(240)
    report["low"]=export(HERE/"D06_low.step",low)
    assert np.allclose(report["low"]["envelope_mm"],[294,294,245])
    report["low"].update(pairs=check_interference(low),ID6_mm=[0,0,240],
                         budget=mass_budget(low,check_cuts()-.02*.38))
    frame=rail()
    coupon=frame.intersect(box(65,95,10,22,143,159)).clean()
    report["prints"]={name:stl(name,obj,rotate) for name,obj,rotate in
                      [("D01_ID4_arch",frame,True),("D01_sample",coupon,True),("D02_guide",jig(),False)]}
    print(report["prints"],flush=True)
    carrier_fit(frame,report)
    (HERE/"inspection.json").write_text(json.dumps(report,indent=2)+"\n","utf8")
    print(report["owner"],flush=True)


if __name__=="__main__":main()
