"""Build the two alternatives independently. CAD and layer checks only."""
from geometry import *
import hashlib,json
import trimesh,manifold3d as mf
from itertools import combinations

def export(key,s):
    assert s.isValid() and len(s.Solids())==1,key
    stp=ROOT/"step"/(key+".step")
    s.exportStep(str(stp))
    a=read(stp)
    assert len(a)==1 and a[0].isValid() and abs(a[0].Volume()-s.Volume())<.002
    path=ROOT/"stl"/(key+".stl")
    bb=s.BoundingBox()
    a[0].translate((-bb.xmin,-bb.ymin,-bb.zmin)).exportStl(str(path),tolerance=.02,angularTolerance=.09,relative=False)
    t=trimesh.load_mesh(path)
    assert t.is_volume and t.is_watertight and t.is_winding_consistent and len(t.split(only_watertight=False))==1,key
    assert np.max(t.extents)<172 and np.max(np.abs(t.bounds[0]))<.002
    assert abs(t.volume-s.Volume())<max(2,.001*s.Volume()),key
    m=mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices,np.float32),tri_verts=np.asarray(t.faces,np.uint32)))
    assert m.status()==mf.Error.NoError
    areas=[m.slice(float(z)).area() for z in np.arange(.10,t.extents[2],.20)]
    assert min(areas)>0
    return dict(print_mm=t.extents.round(3).tolist(),g_PETG=round(s.Volume()*.00127,3),watertight=True,
                triangles=len(t.faces),layers=len(areas),min_section_mm2=round(min(areas),3),empty_layers=0)

def check_axial(s,key,items):
    screws=[]
    for name in VARIANTS[key]:
        cam=items["camera_"+name]
        for y,z in PCB:
            rod=pose(cyl(-21,y,z,2.06,16,X),name)
            fat=pose(cyl(-20,y,z,3.5,15,X),name)
            head=pose(cyl(-8.29,y,z,4.4,2.4,X),name)
            nut=pose(cyl(-20,y,z,5.1,2.98,X),name)
            assert overlap(s,fat)>.01 and overlap(cam,fat)>.01
            for k,v in items.items():
                assert max(overlap(v,q) for q in (rod,nut,head))<1.e-4,(name,y,z,k)
            screws.extend([head,nut])
        # Clearance behind PCB before the ribbon turns inward.
        fpc=pose(box(-11.5,-10,-8.1,8.1,-40,-3),name)
        assert all(overlap(solid,fpc)<1.e-4 for solid in items.values())
    for x,y in HOLES+([(110,-45)] if key=="D54" else []):
        keep=(y==-45)
        bolt=cyl(x,y,129 if keep else 133.5,3.15,15)
        head=cyl(x,y,144.01,7.1,3.6)
        nut=cyl(x,y,130 if keep else 134.5,7,3.95)
        fat=cyl(x,y,130,6,15)
        assert overlap(fat,s)>1 and overlap(fat,items["clip" if keep else "light_31"])>1
        for k,v in items.items():
            assert max(overlap(v,q) for q in (bolt,nut,head))<1.e-4,(x,y,k)
        screws.extend([head,nut])
    assert all(overlap(a,b)<1.e-4 for a,b in combinations(screws,2))
    return screws

def main():
    for k in ("step","stl"): (ROOT/k).mkdir(exist_ok=True)
    base=original()
    foot=read(BENCH/"step"/"B01_foot.step")[0]
    stp=LIGHT/"mounted.step"
    baseline=read(LIGHT/"step"/"05_cam_bridge.step")[0].Volume()*.00127
    report=dict(reference=str(stp.relative_to(ROOT.parents[1])),sha256=hashlib.sha256(stp.read_bytes()).hexdigest(),
                stock_holes_measured=False,existing_bridge_g=round(baseline,3),parts={},assembly={})
    parts=dict(N45=n45(),D54=d54(),D54_keeper=clip(),N45_gauge=gauge(45),D54_gauge=gauge(54),N32_mark=small_mark())
    for k,s in parts.items():
        report["parts"][k]=export(k,s)
        print(k,report["parts"][k],flush=True)
    meshes={}
    for k,s in {**base,**envelopes()}.items():
        if s.BoundingBox().xmax>114 and s.BoundingBox().zmax>17:
            v,f=tess(s)
            meshes[k]=v[f].astype(np.float32)
    for key in VARIANTS:
        items=components(key,parts,base)
        if key=="M31":
            fixed=items["bridge"]
            meshes["M31_bridge"]=tess_as_array(fixed)
            meshes["M31_camera_M31"]=tess_as_array(items["camera_M31"])
            continue
        count=0
        for (i,s),(j,t) in combinations(items.items(),2):
            if i in base and j in base: continue
            count+=1
            vol=overlap(s,t)
            assert vol<1.e-4,(i,j,vol)
        extra={i:s for i,s in items.items() if i not in base}
        for i,s in extra.items():
            for k,t in envelopes().items():assert overlap(s,t)<1.e-4,(i,k)
            if i!="clip":
                for q in [foot,foot.mirror("XZ")]: assert overlap(s,q)<1.e-4,(i,"foot")
            meshes[key+"_"+i]=tess_as_array(s)
        screws=check_axial(items["bridge"],key,items)
        meshes[key+"_fasteners"]=np.concatenate([tess_as_array(s) for s in screws])
        asm=cq.Assembly(name=key+"_Mini")
        for i,s in items.items():
            col=(.94,.51,.12) if i in ("clip","bridge") else (.21,.29,.37) if i.startswith("camera") else (.5,.66,.74)
            asm.add(s,name=i,color=cq.Color(*col))
        file=ROOT/(key+"_mounted.step")
        asm.export(str(file))
        restored=read(file)
        assert len(restored)==len(items) and all(s.isValid() for s in restored)
        assert abs(sum(s.Volume() for s in restored)-sum(s.Volume() for s in items.values()))<.02
        bb=cq.Compound.makeCompound(restored+screws+list(envelopes().values())).BoundingBox()
        assert max(bb.xlen,bb.ylen,bb.zmax)<300 and bb.zmin>=-.001
        delta=sum(s.Volume()*.00127 for i,s in extra.items() if i in ("clip","bridge"))-baseline
        mass=586.02+delta
        a=dict(bbox_ground_mm=[round(x,3) for x in (bb.xlen,bb.ylen,bb.zmax)],solids=len(items),
               pairs_with_changes=count,extra_envelope_pairs=5*len(extra),max_overlap_limit_mm3=.0001,
               pcb_pin_axes=4*len(VARIANTS[key]),deck_pin_axes=4,keeper_screw_axes=int(key=="D54"),
               delta_print_g=round(delta,3),structure_plus_holders_g=round(mass,3),
               other_items_strictly_below_g=round(2500-mass,3))
        report["assembly"][key]=a
        print(key,a,flush=True)
    np.savez_compressed(ROOT/"sight_mesh.npz",**meshes)
    (ROOT/"inspection.json").write_text(json.dumps(report,indent=2),"utf8")

def tess_as_array(obj):
    v,f=tess(obj)
    return v[f].astype(np.float32)

if __name__=="__main__":main()
