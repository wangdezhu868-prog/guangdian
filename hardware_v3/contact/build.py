"""Build and verify reaction head, free slider, calibration cradle, and contact datum."""
from fixtures import *
import hashlib,json,csv
import trimesh,manifold3d as mf
from pathlib import Path

def part(key,s):
    assert s.isValid() and len(s.Solids())==1,key
    path=ROOT/"step"/(key+".step")
    s.exportStep(str(path))
    check=read(path)
    assert len(check)==1 and check[0].isValid() and abs(check[0].Volume()-s.Volume())<.002
    q=check[0].rotate(O,Y,-90) if key in ("C02_plate","C03_skin") else check[0]
    if key=="C06_marker":q=q.rotate(O,Y,180)
    b=q.BoundingBox()
    save=ROOT/"stl"/(key+".stl")
    q.translate((-b.xmin,-b.ymin,-b.zmin)).exportStl(str(save),tolerance=.018,angularTolerance=.08,relative=False)
    t=trimesh.load_mesh(save)
    assert t.is_volume and t.is_watertight and t.is_winding_consistent and len(t.split(only_watertight=False))==1
    assert max(t.extents)<=172 and np.max(np.abs(t.bounds[0]))<.005
    assert abs(t.volume-s.Volume())<max(.1,.001*s.Volume())
    m=mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices,np.float32),tri_verts=np.asarray(t.faces,np.uint32)))
    assert m.status()==mf.Error.NoError
    areas=[m.slice(float(z)).area() for z in np.arange(.10,t.extents[2],.20)]
    assert min(areas)>0
    return dict(print_mm=t.extents.round(3).tolist(),solid_g_PETG=round(s.Volume()*.00127,3),watertight=True,
                triangles=len(t.faces),sections=len(areas),min_area_mm2=round(min(areas),3),empty_layers=0)

def no_collision(obj):
    count=0
    for (i,s),(j,t) in combinations(obj.items(),2):
        volume=overlap(s,t)
        assert volume<1.e-4,(i,j,volume)
        count+=1
    return count

def paint(k):
    if k.startswith("C06"):return "#96c8ca"
    if k.startswith("C0"):return {"C01":"#1f577c","C02":"#ee8b33","C03":"#eb633d","C04":"#187e7c","C05":"#e79139"}[k[:3]]
    if k=="TAL220B":return "#a5b1bb"
    if k=="NAU7802_zone":return "#309474"
    if "chess" in k:return "#333a50"
    if k.startswith("foot"):return "#7098a1"
    if k.startswith("car"):return "#288d92"
    return "#405265"

def export(name,items):
    a=cq.Assembly(name=name)
    for k,s in items.items():
        c=paint(k)
        a.add(s,name=k.replace(".","p"),color=cq.Color(*[int(c[i:i+2],16)/255 for i in (1,3,5)]))
    path=ROOT/(name+".step")
    a.export(str(path))
    restored=read(path)
    assert len(restored)==len(items) and all(s.isValid() for s in restored)
    assert abs(sum(s.Volume() for s in restored)-sum(s.Volume() for s in items.values()))<.05
    bb=cq.Compound.makeCompound(restored).BoundingBox()
    return dict(parts=len(items),x_mm=[round(bb.xmin,3),round(bb.xmax,3)],
                y_mm=[round(bb.ymin,3),round(bb.ymax,3)],z_mm=[round(bb.zmin,3),round(bb.zmax,3)])

def pin(s,q,broad):
    assert overlap(s,q)<1.e-5 and overlap(s,broad)>.05

def shafts(p,cell):
    for x,y in ANCHOR:pin(p["C01_frame"],cyl(x,y,-1,5.2,9),cyl(x,y,-1,7,9))
    for y in STOPS:pin(p["C01_frame"],cyl(19,y,LOW,4.25,28,X),cyl(19,y,LOW,6.,28,X))
    for y in (-36,36):
        pin(p["C04_cradle"],cyl(-28,y,17,5.2,12,X),cyl(-28,y,17,7,12,X))
    for h,key in ((LOW,"C02_plate"),(HIGH,"C01_frame")):
        pin(p[key],cyl(0,0,h,5.2,45,X),cyl(0,0,h,7,45,X))
        pin(cell,cyl(14,0,h,4.98,15,X),cyl(14,0,h,6,15,X))

def main():
    for sub in ("stl","step"): (ROOT/sub).mkdir(exist_ok=True)
    p=parts()
    stats={name:part(name,s) for name,s in p.items()}
    print(stats,flush=True)
    assembly={**horizontal(p),**bolts()}
    shafts(p,assembly["TAL220B"])
    fixed=dict(assembly)
    for j,(x,y) in enumerate(ANCHOR):
        fixed[f"mount_{j}"]=cyl(x,y,0,5,6).fuse(cyl(x,y,6,9,5))
    # A board keep-out, with 15 mm in either wire direction.
    wiring=box(57,127,-15,15,9,25)
    assert all(overlap(wiring,v)<1e-5 for k,v in fixed.items() if k!="NAU7802_zone")
    for y in STOPS:
        a=fixed[f"M4_flat_{y}"]
        assert abs(p["C02_plate"].distance(a)-GAP)<1e-5
        assert overlap(p["C02_plate"].translate((GAP-.02,0,0)),a)<1.e-5
        assert overlap(p["C02_plate"].translate((GAP+.02,0,0)),a)>.1
    standing=vertical(assembly,p)
    assert abs(standing["C03_skin"].distance(standing["C05_tray"]))<1.e-6
    assert overlap(standing["C05_tray"].translate((0,0,-.05)),standing["C03_skin"])>3
    sled={k:turn(v).translate((147,0,.5)) for k,v in assembly.items()}
    # PTFE pads are purchased, not printed. Four pads under flat regions.
    for j,(x,y) in enumerate(product((63,110),(-33,33))):
        sled[f"foot_{j}"]=turn(box(x-4,x+4,y-10,y+10,0,.5)).translate((147,0,0))
    sled["chess"]=cyl(180.5,0,0,67,17)
    assert sled["C03_skin"].distance(sled["chess"])<1.e-5
    pairs={}
    meta={}
    for k,m in (("fixed_stop",fixed),("hand_sled",sled),("calibration",standing)):
        pairs[k]=no_collision(m)
        meta[k]=export(k,m)
        print(k,meta[k],pairs[k],flush=True)
    posts={f"C06_ID{i}":p["C06_marker"].translate((x,y,0)) for i,(x,y) in MARKERS.items()}
    # Field Y is camera-down in this external drawing. The fixture is symmetric.
    for x in (60,140,220):
        layout={**posts,**{k:v.translate((x-180.5,100,0)) for k,v in sled.items()}}
        pairs[f"marker_trial_{x}"]=no_collision(layout)
        if x==60:meta["marker_trial"]=export("marker_trial",layout)
    assert min(abs(y-100)-17-47 for x,y in MARKERS.values())==36
    # Use original assembled D54 car. Also test each physical light flank.
    original=ROOT.parent/"near"/"D54_mounted.step"
    car=read(original)
    assert len(car)==41 and max(s.BoundingBox().xmax for s in car)<147.001
    face=[s for s in car if s.BoundingBox().xmax>146.999]
    assert len(face)==2
    fixture={k:s.translate((214,0,0)) for k,s in fixed.items()}
    chess=cyl(180.5,0,0,67,17)
    assert chess.distance(fixture["C03_skin"])<1.e-5
    for s in face: assert s.distance(chess)<.001
    # Cross-check all interface candidates on and off centre. Do not recheck
    # pre-existing overlaps internal to the vehicle's simplified stock boxes.
    offsets=(0,-70,70,-113,113,-145,145)
    bb=[s.BoundingBox() for s in car]
    n=0
    for y in offsets:
        line={k:s.translate((0,y,0)) for k,s in fixture.items()}
        line["chess"]=chess.translate((0,y,0))
        for k,t in line.items():
            assert k=="chess" or overlap(t,line["chess"])<1.e-5
            x=t.BoundingBox().xmin
            for b,s in zip(bb,car):
                n+=1
                if b.xmax<x-1.e-5:continue
                assert overlap(s,t)<1.e-5,(k,y)
        assert min(s.distance(line["chess"]) for s in face)<.001
    # With no intermediate piece slide the tool in to touch the face itself.
    direct=fixture["C03_skin"].translate((-67,0,0))
    assert all(s.distance(direct)<1.e-5 and overlap(s,direct)<1.e-5 for s in face)
    meta["D54_contact"]=export("D54_contact",{**fixture,"chess":chess,**{f"car_{i}":s for i,s in enumerate(car)}})
    pad=standing["C05_tray"].Volume()*.00127
    report=dict(source=str(original.relative_to(ROOT.parents[1])),sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
        stl=stats,assemblies=meta,assembly_collision_pairs=pairs,contact_candidates=n,offsets_mm=offsets,
        male_and_clearance_axis_checks=12,stops_mm=GAP,force_plate_mm=[94,16],frame_holes_xy_mm=ANCHOR,
        beam=dict(length_mm=LENGTH,width_mm=WIDTH,pitch_mm=PITCH,load_z=LOW,fixed_z=HIGH),
        fixed_markers_xy_mm=MARKERS,marker_run_clearance_y_mm=36,
        travel_probe_mm=[round(GAP-.02,3),round(GAP+.02,3)],adc_keepout_mm=[40,30,16],wire_room_x_each_mm=15,
        full_scale_N=5*9.80665,calibrated_until_N=.4*9.80665,manual_stop_N=5.,
        vertical_400g_plus_solid_tray_N=round((400+pad)*.00980665,4),on_car_added_g=0)
    (ROOT/"inspection.json").write_text(json.dumps(report,indent=2),"utf8")
    print("Contact",n,"all tests passed",flush=True)
if __name__=="__main__":main()
