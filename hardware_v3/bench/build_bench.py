"""Static calibration fixture. Positive x forward, positive y left, z up, mm."""
from pathlib import Path
import csv, json, math, hashlib, shutil
import cadquery as cq
import trimesh
import numpy as np
from itertools import combinations, product
import ezdxf

ROOT=Path(__file__).resolve().parent
MECH=ROOT.parent/"mechanical"/"light"
S=ROOT/"stl"
C=ROOT/"step"
for p in (S,C,ROOT/"targets"): p.mkdir(exist_ok=True)
Z=(0,0,1)
X=(1,0,0)
Y=(0,1,0)
O=(0,0,0)

def box(x,y,z,L,W,H):
    return cq.Solid.makeBox(L,W,H,(x,y,z))

def cyl(x,y,z,d,h,axis=Z):
    return cq.Solid.makeCylinder(d/2,h,(x,y,z),axis)

def load(path):
    return [s for v in cq.importers.importStep(str(path)).vals() for s in v.Solids()]

def turn(s,i):
    return s.rotate(O,Z,90*i)

def extrude(yz,x,w):
    return cq.Workplane("YZ",origin=(x,0,0)).polyline(yz).close().extrude(w).val()

def pitch(s):
    return s.rotate(O,Y,31).translate((116,0,240))

def valid(s):
    return s.isValid() and len(s.Solids())==1

def probe(s,other):
    a,b=s.BoundingBox(),other.BoundingBox()
    if any(min(getattr(a,q+"max"),getattr(b,q+"max"))-max(getattr(a,q+"min"),getattr(b,q+"min"))<1e-4 for q in "xyz"):return 0
    return s.intersect(other).Volume()

def meshcheck(path):
    m=trimesh.load_mesh(path)
    assert m.is_volume and m.is_watertight and m.is_winding_consistent
    assert len(m.split(only_watertight=False))==1 and abs(m.bounds[0]).max()<.01
    # Leave 4 mm margin on a 180^3 build volume.
    assert all(m.extents<172),m.extents
    return dict(bounds_mm=m.extents.round(2).tolist(),solid_cm3=round(m.volume*.001,2),
                watertight=True,triangles=len(m.faces))

def build():
    files={}
    def part(name,s,count):
        assert valid(s),name
        s.exportStep(str(C/(name+".step")))
        bb=s.BoundingBox()
        stl=S/(name+".stl")
        s.translate((-bb.xmin,-bb.ymin,-bb.zmin)).exportStl(str(stl),tolerance=.025,angularTolerance=.09,relative=False)
        m=meshcheck(stl)
        assert abs(m["solid_cm3"]-s.Volume()*.001)<.025
        files[name]=dict(count=count,**m)
    # Load serialized production parts unchanged.
    components={}
    for p in sorted((MECH/"step").glob("*.step")):
        i=p.stem[:2]
        if i=='00':continue
        components[i]=load(p)[0]
        if i!="06":
            files[p.stem]=dict(count=2 if i=="05" else 4,**meshcheck(MECH/"stl"/(p.stem+".stl")))
    z=components['06'].BoundingBox().zmin
    assert abs(z-138.5)<.001
    # Four interchangeable load-bearing legs share the eight existing camera
    # bolts. Twin 6 mm webs take compression and stabilize the table footprint.
    top=box(76,6,z-6,44,42,6)
    base=box(76,25,0,44,96,6).cut(box(83,49,-1,30,43,8))
    for x in [84,112]:
        top=top.cut(cyl(x,16,z-7,3.5,9))
    for y in [37,108]:
        base=base.cut(cyl(98,y,-1,4.5,9))
    leg=base
    for x in (76,114):
        web=extrude([(26,133),(47,133),(120,5),(28,5)],x,6)
        slot=extrude([(35,13),(107,13),(41,120),(34,120)],x-1,8)
        web=web.cut(slot)
        leg=leg.fuse(web)
    leg=leg.fuse(top,box(81,29,60,34,4,8)).clean()
    part("B01_foot",leg,4)

    # Height transfer gauge in two printable pieces, with keyed joining pin.
    lower=box(-35,-32,0,70,64,5).fuse(box(-11,-10,0,22,20,120),
                                         box(-7,-6,120,14,12,15)).clean()
    upper=box(-11,-10,120,22,20,136).cut(box(-7.25,-6.25,119,14.5,12.5,16.6))
    for h in [140,210,230,235,240,245,250]:
        w=22 if h in (240,140) else 8
        upper=upper.cut(box(-11.1,-10.1,h-.25,w+.2,1.1,.5))
    assert probe(lower,upper)<1e-5
    part("B02_height_base",lower,1)
    part("B03_height_tip",upper,1)
    wedge=cq.Workplane("XY").polyline([(0,0),(100,0),(100,100*math.tan(math.radians(31)))]).close().extrude(4).val()
    part("B04_31deg",wedge,1)

    # The laboratory alignment marker has a flat matte top with a recessed
    # cross. The cross is filled flush. Do not stack a printed target on top.
    disc=cyl(0,0,0,67,17)
    for a,b in [(17,1),(1,17)]:
        disc=disc.cut(box(-a,-b,16.6,a*2,b*2,1.))
    part("B05_17mm_target",disc,1)
    # Removable front-edge reference for a cardboard opponent. Near face x=0.
    marker=box(0,-31,0,88,62,4).fuse(box(0,-20,0,3,40,112))
    for y in (-19,15):
        marker=marker.fuse(cq.Workplane("XZ",origin=(0,y+4,0)).polyline([(2,3),(60,3),(2,67)]).close().extrude(4).val())
    marker=marker.cut(box(-1,-.7,0,1.5,1.4,107),box(-1,-15,93.3,1.5,30,1.4))
    for yy in (-23,23):
        marker=marker.cut(cyl(73,yy,-1,4.5,8))
    part("B06_rival_edge",marker.clean(),1)

    # Exact matching of the camera board and the production bridge. The PCB
    # position and lens pupil are nominal, independent of the gauge check.
    pcb=box(-9.5,-12.5,-14.5,1.2,25,24)
    bridge=components["05"]
    for y,h in product((-10.5,10.5),(-12.5,0)):
        pcb=pcb.cut(cyl(-10,y,h,2.2,3,X))
        assert probe(bridge,pitch(cyl(-20,y,h,2.08,15,X)))<1.e-6
    mod=pitch(pcb.fuse(cyl(-8.3,0,0,13.4,11.2,X)))
    palette={"01":"#008481","02":"#008481","03":"#364963","04":"#364963","05":"#e47b27","06":"#94b3c7",
             "camera":"#27374b","foot":"#3354a8","sensor":"#9368b5"}
    parts={"06_deck":components["06"]}
    for i in range(4):
        for k in ("01","02","03","04"):
            parts[f"{k}_{i}"]=turn(components[k],i)
    for i in (0,2):
        parts[f"05_{i}"]=turn(bridge,i)
        parts[f"camera_{i}"]=turn(mod,i)
        for j,l in enumerate((leg,leg.mirror("XZ"))):
            parts[f"foot_{i}_{j}"]=turn(l,i)
    # The physical printed sensor holders are shown to reproduce occlusion.
    fixture=ROOT.parent/"electronics"/"parts"/"in_vehicle.step"
    for i,v in enumerate(load(fixture)):
        parts[f"sensor_{i}"]=v
    assembly=cq.Assembly(name="Calibration_bench")
    for k,v in parts.items():
        c=palette[k.split("_")[0]]
        assembly.add(v,name=k,color=cq.Color(*[int(c[j:j+2],16)/255 for j in (1,3,5)]))
    for (k,s),(l,t) in combinations(parts.items(),2):
        vol=probe(s,t)
        assert vol<1.e-4,(k,l,vol)
    for x,y in product((-112,-84,84,112),(-16,16)):
        bolt=cyl(x,y,128,3.15,17)
        nut=cyl(x,y,127,7,5.4)
        assert all(probe(s,bolt)<1.e-5 and probe(s,nut)<1.e-5 for s in parts.values()), (x,y)
        for key in ("05_","foot_","06_"):
            assert any(k.startswith(key) and probe(s,cyl(x,y,128,6,17))>1 for k,s in parts.items())
    assembly.export(str(ROOT/"bench.step"))
    restored=load(ROOT/"bench.step")
    assert len(restored)==len(parts) and all(s.isValid() for s in restored)
    # Estimate stability for two limiting density models. Electronics, clamps,
    # wiring and external pulls are excluded. Place the fixture on a level desk.
    def stability(fill):
        cg=np.zeros(3)
        mass=0.
        for k,s in parts.items():
            density=1.85 if k.startswith("06") else 1.27*fill
            if k.startswith("camera"):continue
            kg=s.Volume()*density*1.e-6
            cg+=kg*np.array(s.Center().toTuple())
            mass+=kg
        cg/=mass
        arm=min(120-abs(cg[0]),121-abs(cg[1]))
        return dict(fdm_solid_fraction=fill,estimate_kg=round(mass,3),
                    nominal_cog_mm=cg.round(2).tolist(),inside_base_margin_mm=round(arm,2),
                    rigid_static_tilt_deg=round(math.degrees(math.atan2(arm,cg[2])),2))
    checks=dict(parts=files,part_instances=len(parts),collision_pairs=len(parts)*(len(parts)-1)//2,
                 ground_z_mm=0.,deck_bottom_mm=z,deck_top_mm=140.,foot_hole_axes=8,pcb_hole_axes=8,
                 camera_nominal_xz_mm=[116,240],pitch_deg=31,
                 checksums={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
                            sorted((MECH/"step").glob("*.step")) if f.name[:2]!="00"},
                 stability_estimates=[stability(f) for f in (.5,1.)])
    (ROOT/"inspection.json").write_text(json.dumps(checks,indent=2),"utf8")
    print(checks["stability_estimates"],flush=True)
    return parts
if __name__=="__main__":
    build()
