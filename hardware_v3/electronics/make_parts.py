"""Generate mm CAD and verify printed parts. Local X points away from vehicle.
Install cadquery==2.6.1, trimesh and numpy in a CAD-only environment.
These are test-fit blanks. Ream the emergency operator cutout to its drawing.
"""
from pathlib import Path
from itertools import combinations,product
import json, math
import cadquery as cq
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
OUT = HERE/"parts"
CFG = HERE.parent/"mechanical"/"geometry.json"
dc = json.loads(CFG.read_text(encoding="utf8")) if CFG.exists() else {}
DECK = float(dc.get("deck_z_mm",140))
PITCH = float(dc.get("emergency_mount_pitch_mm",35))
# Measure the particular PCB and probe protrusion before fitting. X=0 is the
# mounting hole center. The body facing +X has hole center X=129, Y=80.
PCB_W = 47.
PCB_H = 22.
PCB_T = 1.60
PCB_FRONT_X = 3.0
PROBE_PROJECTION = 13.0  # fit assumption, not a vendor guarantee
FIT = .45
MAX_EDGE = float(dc.get("outer_mm",294.))/2

def box(x,y,z,dx,dy,dz):
    return cq.Workplane("XY").box(dx,dy,dz,centered=(True,True,False)).translate((x,y,z))

def hole(x,y,d):
    return cq.Workplane("XY").circle(d/2).extrude(80).translate((x,y,-5))

def axis(x0,x1,r):
    return cq.Workplane("YZ").center(0,11).circle(r).extrude(x1-x0).translate((x0,0,0))

def sonar():
    # Front and back lips grasp only the outer 1.7 mm board margin.
    # Axial slots provide +/-2 mm of radial adjustment. The fasteners install
    # before the sensor slides in, well away from the lower PCB edge.
    sw=PCB_W+FIT
    sg=PCB_T+FIT
    assert sw<=48 and PROBE_PROJECTION+129+PCB_FRONT_X<=MAX_EDGE-1
    center=PCB_FRONT_X-PCB_T/2
    base=box(0,0,0,20,52,2.8)
    for y in (-18.,18.):
        slot=cq.Workplane("XY").slot2D(7.5,3.5).extrude(6).translate((0,y,-1))
        base=base.cut(slot)
    for s in (-1,1):
        # Sensor seat clears the mounting screws. No powered hardware required.
        land=box(center,s*24.05,2.8,8,3.9,3.6)
        rail=box(center,s*24.05,2.8,8,3.9,PCB_H+3.6)
        # Preserve a 2 mm outer solid web with front/back retaining lips.
        cut=box(center,0,6.4,sg,sw,PCB_H+1)
        base=base.union(land).union(rail.cut(cut))
    return base

def emergency():
    # Print top-down. Factory panel has a keyed finished cutout and gasket.
    h=32.
    part=box(0,0,h,45,34,3).cut(hole(0,0,16.0))
    for s in (-1,1):
        x=s*PITCH/2
        part=part.union(box(x,0,0,9,34,h)).cut(hole(x,0,3.5))
    return part

def optics():
    # Body exterior x +/-36, y +/-13, z 0..21, emission axis z=11,y=0.
    # Rear cable trench takes a dogleg, exits perpendicular to the optical axis.
    base=box(0,0,0,72,26,21).cut(box(0,0,2.5,67,21,24))
    lid=box(0,0,21,72,26,3)
    for x,y in product((-29.,29.),(-8.,8.)):
        boss=box(x,y,0,9,10,21)
        base=base.union(boss).cut(hole(x,y,3.5))
        lid=lid.cut(hole(x,y,3.5))
    for x in (-18.,-4.):
        seat=box(x,0,2.5,3,13,9.5).cut(axis(x-3,x+3,4.25)).cut(box(x,0,11,4,8.5,4))
        clip=box(x,0,14.1,3,10,6.9).cut(axis(x-3,x+3,4.25))
        base=base.union(seat)
        lid=lid.union(clip)
    # BPW34 mounts on the underside of the removable lid, facing the emitter.
    # Recess is open at the top for lead access when printed lid face down.
    plate=box(17.5,0,7.5,3,10,13.5)
    lid=lid.union(plate)
    # Raised U-wall with 90-degree offset. Fill trench with an opaque strain
    # relief after wiring. This housing is not a certified safety enclosure.
    base=base.union(box(3,-8,2.5,12,5,18.5))
    base=base.cut(box(5,-10,17.3,3.8,8,5))
    base=base.cut(box(1,-8,17.3,10,3.8,5))
    return base,lid

def pose(p,xyz,degrees=0):
    return p.rotate((0,0,0),(0,0,1),degrees).translate(xyz)

def main():
    OUT.mkdir(exist_ok=True)
    base,lid=optics()
    parts=dict(sonar=sonar(),emergency=emergency(),optics_tray=base,optics_lid=lid)
    manifests={}
    for name,p in parts.items():
        assert p.val().isValid() and len(p.solids().vals())==1
        cq.exporters.export(p,str(OUT/(name+".step")))
        solid=p.val()
        printed=p.rotate((0,0,0),(1,0,0),180) if name in ("emergency","optics_lid") else p
        printed=printed.translate((0,0,-printed.val().BoundingBox().zmin))
        path=OUT/(name+".stl")
        cq.exporters.export(printed,str(path),tolerance=.03,angularTolerance=.08)
        mesh=trimesh.load_mesh(str(path))
        assert mesh.is_volume and mesh.is_watertight and len(mesh.split())==1
        assert abs(mesh.volume-solid.Volume())<solid.Volume()*.01
        count=4 if name=="sonar" else 1
        manifests[name]=dict(count=count,volume_cm3=round(solid.Volume()/1000,3),
            extent_mm=np.round(mesh.extents,2).tolist(),watertight=True)
    stack={}
    for k in range(4):
        xy=129+80j
        u=xy*(1j)**k
        stack["sonar_"+str(k)]=pose(parts["sonar"],(u.real,u.imag,DECK),90*k)
    stack["emergency"]=pose(parts["emergency"],(-80,-116,DECK))
    for name in ("optics_tray","optics_lid"):
        stack[name]=pose(parts[name],(0,-73,DECK))
    for a,b in combinations(stack,2):
        assert stack[a].val().intersect(stack[b].val()).Volume()<.001,(a,b)
    for name,p in stack.items():
        bb=p.val().BoundingBox()
        assert max(abs(bb.xmin),abs(bb.ymin),bb.xmax,bb.ymax)<MAX_EDGE
        assert bb.zmin>=DECK-.01 and bb.zmax<=300.
    sub=cq.Assembly(name="sensor_mounts")
    for name,p in stack.items():
        sub.add(p,name=name)
    sub.export(str(OUT/"in_vehicle.step"))
    # Keep the mid-air source seated on the two arcs with the lid installed.
    source=axis(-21,0,4.0)
    for p in (base,lid):
        assert source.val().intersect(p.val()).Volume()<1e-6
    notes=dict(mm=True,DECK=DECK,parts=manifests,assembled_prints=len(stack),
        sonar_assumed_face_x=129+PCB_FRONT_X+PROBE_PROJECTION,sonar_center_z=DECK+6.4+PCB_H/2,
        total_solid_mass_g_at_1p27=round(sum(v["count"]*v["volume_cm3"] for v in manifests.values())*1.27,2),
        checks="BRep valid, STL watertight, mesh volume agreement, nominal prints disjoint, optical barrel clearance. No tolerance, cables, or fastener fit proof.")
    (OUT/"checks.json").write_text(json.dumps(notes,indent=2),encoding="utf8")
    print(notes)
if __name__=="__main__":
    main()
